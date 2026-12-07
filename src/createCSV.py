from __future__ import annotations

import argparse
import difflib
import json
import logging
import math
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics.pairwise import linear_kernel, polynomial_kernel, rbf_kernel
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, matthews_corrcoef
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import (KFold, StratifiedGroupKFold, StratifiedKFold, cross_val_predict,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler

# The Gemini SDK and dotenv are imported lazily inside the functions that need them,
# so the rest of the module (and main.py) keeps working even if they are not installed.

logger = logging.getLogger("createCSV")

# Override with the GEMINI_MODEL environment variable if this model name is not available to you.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
LAMBDA_REG = 1e-3
MAX_QUBITS_SIM = 10          # the statevector simulator grows as 2^n
MAX_SAMPLES = 200            # max N per dataset (computations are O(N^3))
SEED = 42
# Quality classifier thresholds (heuristic, based on Huang et al. 2021; calibrate them with your data)
THRESHOLD_DELTA_LIN = 0.05   # below this, a linear model already matches the Random Forest
THRESHOLD_G_REL = 0.5        # g_CQ* / sqrt(N)
THRESHOLD_S_RATIO = 1.0      # s_C_min / s_Q
THRESHOLD_DEFF_MIN = 0.02    # minimum d_eff / N
THRESHOLD_DEFF_MAX = 0.90    # maximum d_eff / N
THRESHOLD_ALIGNMENT = 0.10   # A_c_Q (informative criterion)

# ML classifier (section 7b): predicts whether an experiment achieves quantum advantage
CLASSIFIER_TARGET = "quantum_advantage_reported"
CLASSIFIER_FEATURES: List[str] = [
    "delta_linearity", "g_CQ_rel", "s_ratio", "d_eff_rel", "A_c_Q", "psi_huang", "eta_pca_k",
    "n_samples", "n_features_original", "n_qubits", "circuit_depth",
]

# ==============================================================================
# 0. FINAL CSV SCHEMA (every row has ALL of these columns)
# ==============================================================================

FINAL_COLUMNS: List[str] = [
    # --- identification / hierarchy paper -> dataset -> experiment
    "experiment_id", "source_file", "paper_title",
    "dataset_name", "dataset_local_key", "domain_type", "task_type",
    "experiment_label", "quantum_model", "classical_baseline",
    # --- experiment configuration (extracted from the paper)
    "encoding_type", "n_qubits", "circuit_depth", "is_real_hardware", "metric_name",
    # --- empirical results (extracted from the paper)
    "score_classical", "score_quantum", "score_gap",
    "quantum_advantage_reported", "kernel_concentration_observed",
    # --- DATASET-level metrics (computed, shared by its experiments)
    "n_samples", "n_features_original", "n_classes", "delta_linearity", "s_C_min",
    # --- EXPERIMENT-level metrics (computed with its K_Q)
    "k_latent", "eta_pca_k", "g_CQ_star", "s_Q", "psi_huang", "A_c_Q", "d_eff_Q",
    "n_qubits_simulated", "kernel_source",
    # --- traceability of imputed/derived values
    "circuit_depth_imputed", "advantage_derived",
    # --- dataset quality classification for quantum advantage (computed)
    "dataset_quality", "quality_score", "quality_failed",
]


# ==============================================================================
# 1. PYDANTIC SCHEMAS FOR GEMINI  (Paper -> Datasets -> Experiments)
# ==============================================================================

class PaperExperiment(BaseModel):
    """One experiment = one model/configuration evaluated on ONE specific dataset."""
    experiment_label: str = Field(
        description="Short label that distinguishes this experiment from the others on the same dataset "
                    "(e.g. 'QSVM ZZ reps=2 8q', 'PQK 12q', 'IBM hardware run').")
    quantum_model: str = Field(
        description="Quantum model evaluated (QSVM, PQK, VQC, QNN, quantum kernel ridge...). "
                    "'unspecified' if not stated.")
    classical_baseline: str = Field(
        description="Best classical comparison model (SVM-RBF, RandomForest, MLP...). "
                    "'unspecified' if not stated.")
    encoding_type: str = Field(
        description="Feature map / encoding (ZZFeatureMap, Angle, IQP, Covariant, PQK...). "
                    "'unspecified' if not stated.")
    n_qubits: Optional[int] = Field(default=None, description="Number of qubits used in THIS experiment.")
    circuit_depth: Optional[int] = Field(
        default=None, description="Circuit depth or number of repetitions (reps) in THIS experiment.")
    is_real_hardware: Optional[bool] = Field(
        default=None, description="True if a real QPU was used; False if simulator or not mentioned.")
    metric_name: str = Field(
        description="Metric of the scores (accuracy, F1, AUC, R2, RMSE...). 'unspecified' if not stated.")
    score_classical: Optional[float] = Field(
        default=None, description="Score of the classical model in THIS experiment. If it is a percentage, "
                                  "return it exactly as it appears (it will be normalised later).")
    score_quantum: Optional[float] = Field(
        default=None, description="Score of the quantum model in THIS experiment.")
    quantum_advantage_reported: Optional[bool] = Field(
        default=None, description="True if the authors conclude quantum advantage in this experiment; "
                                  "None if they state nothing explicit.")
    kernel_concentration_observed: Optional[bool] = Field(
        default=None, description="True if they mention kernel concentration / barren plateaus in this "
                                  "experiment; False if they do not mention it.")


class PaperDataset(BaseModel):
    dataset_name: str = Field(description="Name of the dataset as the paper calls it.")
    local_dataset_key: Optional[str] = Field(
        default=None, description="If the dataset matches one of the 'available local datasets' listed in "
                                  "the prompt, copy that EXACT key here; otherwise null.")
    domain_type: str = Field(description="Domain (medical_image, tabular_health, physics, credit, synthetic...).")
    task_type: str = Field(description="'classification', 'regression' or 'clustering'.")
    experiments: List[PaperExperiment] = Field(
        description="ALL experiments/models/configurations reported on THIS dataset.")


class PaperReport(BaseModel):
    paper_title: Optional[str] = Field(default=None, description="Title of the article.")
    datasets: List[PaperDataset] = Field(description="All datasets used in the paper.")


# ==============================================================================
# 2. GEMINI EXTRACTION (hierarchical), JSON CACHE AND FLATTENING INTO ROWS
# ==============================================================================

def _build_prompt(available_datasets: Optional[List[str]]) -> str:
    keys = ", ".join(available_datasets) if available_datasets else "(none)"
    return f"""
Analyse this research article on quantum machine learning and extract its complete
structure: PAPER -> DATASETS -> EXPERIMENTS.

Rules:
1. Create one entry in 'datasets' for EACH distinct dataset used (real or synthetic).
2. Inside each dataset, create an independent experiment for EACH combination of
   model / encoding / number of qubits / depth / simulator-vs-hardware that has its own results.
   A single dataset usually produces several experiments with different scores.
3. Scores (score_classical, score_quantum) must belong to THAT specific experiment
   (tables, figures or text). Do not mix results from different datasets or configurations.
4. DO NOT invent values: if a number does not appear in the paper, leave it as null.
5. Local datasets available to compute metrics: [{keys}].
   If a dataset in the paper corresponds to one of them, fill 'local_dataset_key' with the exact key.
"""


def _get_gemini_client():
    """Creates the Gemini client from GEMINI_API_KEY (environment variable or .env file)."""
    try:
        from dotenv import load_dotenv
        from google import genai
    except ImportError as e:
        raise RuntimeError(
            "Missing dependencies for the Gemini API. Install them with: "
            "pip install google-genai python-dotenv") from e
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing (environment variable or .env file).")
    return genai.Client(api_key=api_key)


def extract_report_from_pdf(
    pdf_path: str,
    api_client: Any = None,
    available_datasets: Optional[List[str]] = None,
    model: str = GEMINI_MODEL,
    retries: int = 3,
) -> Optional[PaperReport]:
    """Calls Gemini with the PDF and returns the validated hierarchical report."""
    from google.genai import types

    path = Path(pdf_path)
    if api_client is None:
        api_client = _get_gemini_client()

    pdf_bytes = path.read_bytes()
    prompt = _build_prompt(available_datasets)

    for attempt in range(1, retries + 1):
        try:
            response = api_client.models.generate_content(
                model=model,
                contents=[types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"), prompt],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=PaperReport,
                    temperature=0.1,
                ),
            )
            if not response.text:
                raise ValueError("Empty response from Gemini.")
            return PaperReport.model_validate_json(response.text)
        except Exception as e:  # network, quota, truncated JSON, invalid schema...
            logger.warning("Attempt %d/%d failed for '%s': %s", attempt, retries, path.name, e)
            if attempt < retries:
                time.sleep(2 ** attempt)
    logger.error("Could not extract information from '%s'.", path.name)
    return None


def load_or_extract_report(
    pdf_path: Path,
    cache_dir: Path,
    api_client: Any = None,
    available_datasets: Optional[List[str]] = None,
    force: bool = False,
) -> Optional[PaperReport]:
    """
    Returns the report for a PDF. If <cache_dir>/<pdf name>.json already exists and is valid,
    it is reused (saves API calls); otherwise Gemini is called and the result is cached.
    """
    cache_file = cache_dir / f"{pdf_path.stem}.json"
    if cache_file.exists() and not force:
        try:
            logger.info("'%s': using cached extraction (%s).", pdf_path.name, cache_file.name)
            return PaperReport.model_validate_json(cache_file.read_text(encoding="utf-8"))
        except (OSError, ValidationError, ValueError) as e:
            logger.warning("Invalid cache '%s' (%s). Re-extracting.", cache_file.name, e)

    report = extract_report_from_pdf(str(pdf_path), api_client, available_datasets)
    if report is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report


def load_reports_from_pdf_dir(
    papers_dir: str,
    dataset_registry: "DatasetRegistry",
    cache_dir: Optional[str] = None,
    force: bool = False,
) -> List[Tuple[str, Optional[PaperReport]]]:
    """Runs Gemini over every PDF in papers_dir. Returns [(source_file, report | None)]."""
    pdfs = sorted(Path(papers_dir).glob("*.pdf"))
    if not pdfs:
        logger.error("No PDFs found in '%s'.", papers_dir)
        return []

    cache = Path(cache_dir) if cache_dir else Path(papers_dir) / "extracted"
    client = _get_gemini_client()
    return [
        (pdf.name, load_or_extract_report(pdf, cache, client, dataset_registry.keys(), force))
        for pdf in pdfs
    ]


def load_reports_from_json(json_path: str) -> List[Tuple[str, Optional[PaperReport]]]:
    """
    Offline alternative (no API): reads ONE JSON with all papers (papers/papers.json).
    Format: list of objects; each one = PaperReport fields + 'source_file' (e.g. "2011.01938v2.pdf").
    Also accepts {"papers": [ ... ]}. Returns [(source_file, report | None)]; None = invalid entry.
    """
    path = Path(json_path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:                      # unreadable file or malformed JSON
        logger.error("Could not read JSON '%s': %s", path.name, e)
        return []
    if isinstance(data, dict):
        data = data.get("papers", [])
    if not isinstance(data, list):
        logger.error("'%s' must contain a list of papers.", path.name)
        return []

    output: List[Tuple[str, Optional[PaperReport]]] = []
    for i, item in enumerate(data):
        name = str(item.get("source_file") or f"paper_{i}") if isinstance(item, dict) else f"paper_{i}"
        try:
            output.append((name, PaperReport.model_validate(item)))   # extra fields (source_file) are ignored
        except ValidationError as e:
            logger.error("Entry %d ('%s') is invalid in the JSON: %s", i, name, e)
            output.append((name, None))
    return output


def _is_error_metric(metric_name: Optional[str]) -> bool:
    return bool(metric_name) and any(t in metric_name.lower() for t in ("error", "mse", "rmse", "mae", "loss"))


def _normalize_score(value: Optional[float], metric_name: Optional[str]) -> Optional[float]:
    """Converts percentages (0-100) to fractions (0-1) for accuracy/F1/AUC-like metrics."""
    if value is None or not math.isfinite(value):
        return None
    if not _is_error_metric(metric_name) and 1.0 < value <= 100.0:
        return value / 100.0
    return float(value)


def flatten_report(report: PaperReport, source_file: str) -> List[Dict[str, Any]]:
    """Paper -> datasets -> experiments  ==>  flat list (1 dict per experiment)."""
    records: List[Dict[str, Any]] = []
    for i, ds in enumerate(report.datasets):
        for j, exp in enumerate(ds.experiments):
            rec = {
                "source_file": source_file,
                "paper_title": report.paper_title,
                "dataset_idx": i,
                "experiment_idx": j,
                "dataset_name": ds.dataset_name,
                "suggested_local_dataset_key": ds.local_dataset_key,
                "domain_type": ds.domain_type,
                "task_type_paper": ds.task_type,
            }
            rec.update(exp.model_dump())
            records.append(rec)
    return records


# ==============================================================================
# 3. LOCAL DATASET REGISTRY (bridge between the paper and the computations)
# ==============================================================================

def _normalize_name(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


@dataclass
class LocalDataset:
    key: str
    X: np.ndarray                      # (N, d) raw, already subsampled
    y: np.ndarray                      # (N,) encoded labels (integers) or floats
    task_type: str                     # 'classification' | 'regression'
    # caches (filled on demand)
    X_std: Optional[np.ndarray] = None
    K_C_list: Optional[List[np.ndarray]] = None
    base: Optional[Dict[str, float]] = field(default=None)

    @property
    def n_classes(self) -> int:
        return int(len(np.unique(self.y))) if self.task_type == "classification" else 0


class DatasetRegistry:
    """
    Associates the name of a dataset in the paper with its local data (X, y).

        reg = DatasetRegistry()
        reg.register("breast_cancer", (X, y), aliases=["Wisconsin Breast Cancer"])
        reg.register("my_dataset", lambda: load(), aliases=[...])      # lazy loading
        reg.register_csv("german_credit", "data/german.csv", target_col="class")
    """

    def __init__(self, max_samples: int = MAX_SAMPLES, seed: int = SEED):
        self.max_samples = max_samples
        self.seed = seed
        self._sources: Dict[str, Union[Tuple[np.ndarray, np.ndarray], Callable]] = {}
        self._aliases: Dict[str, str] = {}          # normalised name -> key
        self._cache: Dict[str, LocalDataset] = {}

    def keys(self) -> List[str]:
        return list(self._sources)

    def register(self, key: str, data, aliases: Iterable[str] = ()):
        self._sources[key] = data
        for name in (key, *aliases):
            self._aliases[_normalize_name(name)] = key
        self._cache.pop(key, None)

    def register_csv(self, key: str, path: str, target_col: str, aliases: Iterable[str] = ()):
        def _loader():
            df = pd.read_csv(path).dropna()
            return df.drop(columns=[target_col]).select_dtypes("number").to_numpy(float), df[target_col].to_numpy()
        self.register(key, _loader, aliases)

    def resolve(self, *candidates: Optional[str]) -> Optional[str]:
        """Returns the local key matching any of the given names (or None)."""
        normalized = [_normalize_name(c) for c in candidates if c]
        for n in normalized:                                     # 1) exact / alias
            if n in self._aliases:
                return self._aliases[n]
        for n in normalized:                                     # 2) containment ("breastcancer" in "breastcancerwisconsin")
            for alias_n, key in self._aliases.items():
                if len(alias_n) >= 4 and (alias_n in n or n in alias_n) and len(n) >= 4:
                    return key
        for n in normalized:                                     # 3) fuzzy
            m = difflib.get_close_matches(n, list(self._aliases), n=1, cutoff=0.85)
            if m:
                return self._aliases[m[0]]
        return None

    def get(self, key: str) -> LocalDataset:
        if key in self._cache:
            return self._cache[key]
        source = self._sources[key]
        X, y = source() if callable(source) else source
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError(f"Dataset '{key}': X must be (N,d) and y of length N.")
        mask = np.isfinite(X).all(axis=1)
        X, y = X[mask], y[mask]

        is_classif = (not np.issubdtype(y.dtype, np.floating)) or (
            np.all(np.mod(y, 1) == 0) and len(np.unique(y)) <= 10)
        task = "classification" if is_classif else "regression"
        y = LabelEncoder().fit_transform(y) if task == "classification" else y.astype(float)
        y = np.asarray(y)

        if len(y) > self.max_samples:                            # reproducible subsampling
            strat = y if task == "classification" and np.bincount(y).min() >= 2 else None
            try:
                X, _, y, _ = train_test_split(X, y, train_size=self.max_samples,
                                              stratify=strat, random_state=self.seed)
            except ValueError:
                idx = np.random.default_rng(self.seed).choice(len(y), self.max_samples, replace=False)
                X = np.array(X)[idx]
                y = np.array(y)[idx]

        ds = LocalDataset(key=key, X=X, y=y, task_type=task)
        self._cache[key] = ds
        return ds


def default_registry() -> DatasetRegistry:
    """Demo registry with scikit-learn datasets."""
    from sklearn.datasets import load_breast_cancer, load_iris, load_wine
    reg = DatasetRegistry()
    reg.register("breast_cancer", lambda: load_breast_cancer(return_X_y=True),
                 aliases=["Breast Cancer Wisconsin", "Wisconsin Breast Cancer"])
    reg.register("iris", lambda: load_iris(return_X_y=True), aliases=["Iris flowers"])
    reg.register("wine", lambda: load_wine(return_X_y=True), aliases=["Wine recognition"])
    return reg


# ==============================================================================
# 4. MATHEMATICS: GRAM, TARGETS, LINEARITY, PCA, ALIGNMENT, g_CQ, s, d_eff
# ==============================================================================

def normalize_gram_matrix(K: np.ndarray) -> np.ndarray:
    """Symmetrises and normalises K (N x N) so that Tr(K) = N."""
    K = (K + K.T) / 2.0
    trace = np.trace(K)
    if trace <= 0:
        raise ValueError("The trace of the Gram matrix must be strictly positive.")
    return K * (K.shape[0] / trace)


def infer_task_type(y: np.ndarray, task_type: str = "auto") -> str:
    if task_type in ("classification", "regression"):
        return task_type
    is_classif = (not np.issubdtype(y.dtype, np.floating)) or (
        np.all(np.mod(y, 1) == 0) and len(np.unique(y)) <= 10)
    return "classification" if is_classif else "regression"


def prepare_target(y: np.ndarray, task_type: str) -> np.ndarray:
    """
    Returns T (N x m) symmetric around 0 for s_Q and the alignment:
      binary -> +-1 (m=1) | multiclass -> one-vs-rest +-1 (m=#classes) | regression -> standardised y.
    (Using raw {0,1} labels biases s_Q and the alignment.)
    """
    if task_type == "classification":
        classes = np.unique(y)
        if len(classes) == 2:
            return np.where(y == classes[1], 1.0, -1.0)[:, None]
        return (y[:, None] == classes[None, :]).astype(float) * 2.0 - 1.0
    y = y.astype(float)
    sd = y.std()
    return ((y - y.mean()) / (sd if sd > 1e-12 else 1.0))[:, None]


def compute_linearity_delta(X: np.ndarray, y: np.ndarray, task_type: str = "auto",
                            cv: int = 5, seed: int = SEED) -> float:
    """
    delta_lin = 1 - (Linear_Score / RandomForest_Score), evaluated with CROSS-VALIDATION
    (evaluating on train leaves the RF at ~1.0 due to overfitting and distorts delta).
    """
    task = infer_task_type(y, task_type)
    if task == "classification":
        min_class = int(np.bincount(y.astype(int)).min()) if np.issubdtype(y.dtype, np.integer) else cv
        splitter = StratifiedKFold(n_splits=max(2, min(cv, min_class)), shuffle=True, random_state=seed)
        lin = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        rf = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
        scoring = "accuracy"
    else:
        splitter = KFold(n_splits=max(2, min(cv, len(y))), shuffle=True, random_state=seed)
        lin = make_pipeline(StandardScaler(), LinearRegression())
        rf = RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=-1)
        scoring = "r2"

    score_lin = max(0.0, float(np.mean(cross_val_score(lin, X, y, cv=splitter, scoring=scoring))))
    score_rf = max(1e-5, float(np.mean(cross_val_score(rf, X, y, cv=splitter, scoring=scoring))))
    return float(np.clip(1.0 - score_lin / score_rf, 0.0, 1.0))


def compute_pca_variance(X: np.ndarray, k_latent: int) -> float:
    """Cumulative variance explained by classical PCA with k components."""
    n_components = max(1, min(k_latent, X.shape[1], X.shape[0]))
    pca = PCA(n_components=n_components).fit(X)
    return float(np.sum(pca.explained_variance_ratio_))


def compute_kernel_target_alignment(K: np.ndarray, y: np.ndarray, task_type: str = "auto") -> float:
    """Centered alignment between K and T T^T. Returns a value in [-1, 1]."""
    task = infer_task_type(y, task_type)
    T = prepare_target(y, task)
    K_norm = normalize_gram_matrix(K)

    def center(M: np.ndarray) -> np.ndarray:        # H M H without building H
        return M - M.mean(axis=0, keepdims=True) - M.mean(axis=1, keepdims=True) + M.mean()

    K_c = center(K_norm)
    Y_c = center(T @ T.T)
    den = np.linalg.norm(K_c, "fro") * np.linalg.norm(Y_c, "fro")
    if den <= 1e-10:
        return 0.0
    return float(np.clip(np.sum(K_c * Y_c) / den, -1.0, 1.0))


def compute_regularized_gCQ(K_Q: np.ndarray, K_C_list: List[np.ndarray],
                            lambda_reg: float = LAMBDA_REG) -> float:
    """g_CQ* = min_C sqrt( || sqrt(K_Q) (K_C + lambda I)^-1 sqrt(K_Q) ||_inf )."""
    N = K_Q.shape[0]
    K_Q_norm = normalize_gram_matrix(K_Q)
    eigvals, eigvecs = np.linalg.eigh(K_Q_norm)
    sqrt_KQ = (eigvecs * np.sqrt(np.maximum(eigvals, 0.0))) @ eigvecs.T

    I_N = np.eye(N)
    g_values = []
    for K_C in K_C_list:
        K_C_norm = normalize_gram_matrix(K_C)
        inv_times_sqrt = np.linalg.solve(K_C_norm + lambda_reg * I_N, sqrt_KQ)   # more stable than inv()
        M = sqrt_KQ @ inv_times_sqrt
        M = (M + M.T) / 2.0
        g_values.append(np.sqrt(max(0.0, float(np.linalg.eigvalsh(M)[-1]))))
    return float(np.min(g_values))


def compute_quantum_complexity(K: np.ndarray, y: np.ndarray, lambda_reg: float = LAMBDA_REG,
                               task_type: str = "auto") -> float:
    """s = tr( T^T (K + lambda I)^-1 T ) / m  with T the symmetric target (see prepare_target)."""
    task = infer_task_type(y, task_type)
    T = prepare_target(y, task)
    K_norm = normalize_gram_matrix(K)
    sol = np.linalg.solve(K_norm + lambda_reg * np.eye(K_norm.shape[0]), T)
    return max(0.0, float(np.sum(T * sol) / T.shape[1]))


def compute_min_classical_complexity(K_C_list: List[np.ndarray], y: np.ndarray,
                                     lambda_reg: float = LAMBDA_REG, task_type: str = "auto") -> float:
    return float(np.min([compute_quantum_complexity(K, y, lambda_reg, task_type) for K in K_C_list]))


def build_classical_kernel_family(X: np.ndarray) -> List[np.ndarray]:
    """
    K_C_list family: linear, polynomial (d=2,3) and RBF. X is expected to be STANDARDISED; the RBF
    gammas are scaled by 1/d so they do not depend on the dataset dimension.
    """
    d = max(1, X.shape[1])
    K_list = [linear_kernel(X)]
    K_list += [polynomial_kernel(X, degree=deg) for deg in (2, 3)]
    K_list += [rbf_kernel(X, gamma=g / d) for g in (0.01, 0.1, 1.0, 10.0)]
    return [normalize_gram_matrix(K) for K in K_list]


def compute_effective_dimension(K_Q: np.ndarray) -> float:
    eig = np.linalg.eigvalsh(normalize_gram_matrix(K_Q))
    eig = eig[eig > 1e-10]
    if eig.size == 0:
        return 0.0
    return float(np.sum(eig) ** 2 / np.sum(eig ** 2))


# ---- Level-based metrics -----------------------------------------------------

def dataset_level_metrics(ds: LocalDataset, lambda_reg: float = LAMBDA_REG) -> Dict[str, float]:
    """Depend only on (X, y): computed ONCE per dataset and cached."""
    if ds.base is None:
        ds.X_std = StandardScaler().fit_transform(ds.X)
        ds.K_C_list = build_classical_kernel_family(ds.X_std)
        ds.base = {
            "n_samples": int(len(ds.y)),
            "n_features_original": int(ds.X.shape[1]),
            "n_classes": ds.n_classes,
            "delta_linearity": compute_linearity_delta(ds.X, ds.y, ds.task_type),
            "s_C_min": compute_min_classical_complexity(ds.K_C_list, ds.y, lambda_reg, ds.task_type),
        }
    return ds.base


def experiment_level_metrics(ds: LocalDataset, K_Q: np.ndarray, k_latent: int,
                             lambda_reg: float = LAMBDA_REG) -> Dict[str, float]:
    """Depend on the quantum kernel K_Q of THIS experiment."""
    dataset_level_metrics(ds, lambda_reg)               # ensures caches
    N = len(ds.y)
    if ds.K_C_list is None:
        raise ValueError("ds.K_C_list cannot be None.")
    if ds.X_std is None:
        raise ValueError("ds.X_std cannot be None. The previous standardisation failed.")

    g_cq = compute_regularized_gCQ(K_Q, ds.K_C_list, lambda_reg)
    s_q = compute_quantum_complexity(K_Q, ds.y, lambda_reg, ds.task_type)

    return {
        "k_latent": int(k_latent),
        "eta_pca_k": compute_pca_variance(ds.X_std, k_latent),
        "g_CQ_star": g_cq,
        "s_Q": s_q,
        "psi_huang": float(g_cq * np.sqrt(s_q / N)),
        "A_c_Q": compute_kernel_target_alignment(K_Q, ds.y, ds.task_type),
        "d_eff_Q": compute_effective_dimension(K_Q),
    }


def compute_math_metrics(
    X_train: np.ndarray, y_train: np.ndarray, K_Q: np.ndarray, k_latent: int,
    K_C_list: Optional[List[np.ndarray]] = None, task_type: str = "auto",
) -> Dict[str, float]:
    """Integrator (backwards compatibility): dataset + experiment level in one step."""
    task = infer_task_type(np.asarray(y_train), task_type)

    if task == "classification":
        y = np.asarray(LabelEncoder().fit_transform(y_train))
    else:
        y = np.asarray(y_train, dtype=float)

    ds = LocalDataset(key="adhoc", X=np.asarray(X_train, float), y=y, task_type=task)

    if K_C_list is not None:                              # classical kernels provided by the user
        ds.X_std = StandardScaler().fit_transform(ds.X)
        ds.K_C_list = [normalize_gram_matrix(K) for K in K_C_list]
        ds.base = {
            "n_samples": int(y.shape[0]),
            "n_features_original": int(ds.X.shape[1]),
            "n_classes": ds.n_classes,
            "delta_linearity": compute_linearity_delta(ds.X, y, task),
            "s_C_min": compute_min_classical_complexity(ds.K_C_list, y, LAMBDA_REG, task),
        }

    out = dict(dataset_level_metrics(ds))
    out.update(experiment_level_metrics(ds, K_Q, k_latent))
    return out


# ==============================================================================
# 5. QUANTUM KERNEL: statevector simulator (replaceable by your own provider)
# ==============================================================================
# A "kernel_provider" is a callable  (X_std, experiment_record) -> K_Q
# (or (K_Q, source) or (K_Q, source, simulated_n_qubits)). Replace it with the REAL
# kernel from the paper (Qiskit, PennyLane...) if you have it; the simulator is an approximation.

def _hadamard_all(psi: np.ndarray, n: int) -> np.ndarray:
    N = psi.shape[0]
    psi = psi.reshape((N,) + (2,) * n)
    for ax in range(1, n + 1):
        a, b = np.take(psi, 0, axis=ax), np.take(psi, 1, axis=ax)
        psi = np.stack([a + b, a - b], axis=ax) / np.sqrt(2.0)
    return psi.reshape(N, -1)


def _angle_states(Xa: np.ndarray) -> np.ndarray:
    psi = np.ones((Xa.shape[0], 1), dtype=complex)
    for q in range(Xa.shape[1]):
        single = np.stack([np.cos(Xa[:, q] / 2), np.sin(Xa[:, q] / 2)], axis=1)
        psi = (psi[:, :, None] * single[:, None, :]).reshape(Xa.shape[0], -1)
    return psi


def _zz_states(Xa: np.ndarray, reps: int) -> np.ndarray:
    """ZZFeatureMap (full linear entanglement): H^n and diagonal phases, repeated 'reps' times."""
    N, n = Xa.shape
    dim = 2 ** n
    idx = np.arange(dim)
    bits = ((idx[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1).astype(float)   # (dim, n)
    psi = np.zeros((N, dim), dtype=complex)
    psi[:, 0] = 1.0
    for _ in range(max(1, reps)):
        psi = _hadamard_all(psi, n)
        theta = 2.0 * Xa @ bits.T                                                   # P(2 x_i)
        for i in range(n):
            for j in range(i + 1, n):
                coef = 2.0 * (np.pi - Xa[:, i]) * (np.pi - Xa[:, j])
                theta += coef[:, None] * np.logical_xor(bits[:, i], bits[:, j])[None, :]
        psi = psi * np.exp(1j * theta)
    return psi


def simulated_kernel_provider(X_std: np.ndarray, reg: Dict[str, Any]) -> Tuple[np.ndarray, str, int]:
    """Fidelity kernel |<psi_i|psi_j>|^2 simulated according to encoding_type / n_qubits / circuit_depth."""
    n_q = int(min(reg["n_qubits"], MAX_QUBITS_SIM, X_std.shape[1]))
    n_q = max(1, n_q)
    Xr = PCA(n_components=n_q).fit_transform(X_std) if X_std.shape[1] > n_q else X_std
    Xa = MinMaxScaler(feature_range=(0.0, np.pi)).fit_transform(Xr)  # type: ignore

    enc = (reg.get("encoding_type") or "").lower()
    if "angle" in enc or enc in ("ry", "rotation") or "basis" in enc:
        psi, source = _angle_states(Xa), "sim_angle"
    elif "zz" in enc or "iqp" in enc:
        psi, source = _zz_states(Xa, int(reg.get("circuit_depth") or 1)), "sim_zz"
    else:
        psi, source = _zz_states(Xa, int(reg.get("circuit_depth") or 1)), "sim_zz_fallback"
    G = psi @ psi.conj().T
    return np.abs(G) ** 2, source, n_q


def _get_kernel(provider: Callable, X_std: np.ndarray, reg: Dict[str, Any]) -> Tuple[np.ndarray, str, int]:
    output = provider(X_std, reg)
    if isinstance(output, tuple):
        K = output[0]
        source = output[1] if len(output) > 1 else "custom"
        nq = output[2] if len(output) > 2 else reg.get("n_qubits")
    else:
        K, source, nq = output, "custom", reg.get("n_qubits")

    # (nq or 0) so that None becomes 0 before the int conversion
    return np.asarray(K, dtype=float), str(source), int(nq or 0)


# ==============================================================================
# 6. MERGE: paper columns + computed columns  ->  complete row
# ==============================================================================

def _is_valid_value(v: Any) -> bool:
    if v is None:
        return False
    if isinstance(v, (float, np.floating)):
        return bool(np.isfinite(v))
    if isinstance(v, str):
        return v.strip() != ""
    return True


def classify_dataset_quality(row: Dict[str, Any]) -> Dict[str, Any]:
    """
    Classifies whether (dataset + kernel of THIS experiment) is 'good' or 'bad' for finding quantum advantage.
      REQUIRED (all 4 must hold to be 'good'):
        non_linear, large_g, q_simpler, non_degenerate
      INFORMATIVE (adds to the score, does not disqualify):
        aligned
    """
    keys = ("delta_linearity", "g_CQ_star", "s_Q", "s_C_min", "d_eff_Q", "A_c_Q", "n_samples")
    if not all(_is_valid_value(row.get(k)) for k in keys):
        return {"dataset_quality": "undetermined", "quality_score": 0.0, "quality_failed": "metrics_unavailable"}

    N = max(1.0, float(row["n_samples"]))
    criteria = {
        "non_linear": float(row["delta_linearity"]) >= THRESHOLD_DELTA_LIN,
        "large_g": float(row["g_CQ_star"]) / math.sqrt(N) >= THRESHOLD_G_REL,
        "q_simpler": float(row["s_C_min"]) / max(float(row["s_Q"]), 1e-12) >= THRESHOLD_S_RATIO,
        "non_degenerate": THRESHOLD_DEFF_MIN <= float(row["d_eff_Q"]) / N <= THRESHOLD_DEFF_MAX,
        "aligned": float(row["A_c_Q"]) >= THRESHOLD_ALIGNMENT,
    }
    required = ("non_linear", "large_g", "q_simpler", "non_degenerate")
    failed = [k for k, ok in criteria.items() if not ok]
    return {
        "dataset_quality": "good" if all(criteria[k] for k in required) else "bad",
        "quality_score": round(sum(criteria.values()) / len(criteria), 3),
        "quality_failed": ",".join(failed) if failed else "none",
    }


def complete_and_validate_row(row: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Applies traceable defaults, derives fields and checks that NO column is missing."""
    row = dict(row)

    # defaults / derived values with traceability
    row["is_real_hardware"] = bool(row.get("is_real_hardware") or False)
    row["kernel_concentration_observed"] = bool(row.get("kernel_concentration_observed") or False)

    row["circuit_depth_imputed"] = row.get("circuit_depth") is None
    if row["circuit_depth_imputed"]:
        row["circuit_depth"] = 1

    sc, sq = row.get("score_classical"), row.get("score_quantum")
    if sc is not None and sq is not None and _is_valid_value(sc) and _is_valid_value(sq):
        sc_f = float(sc)
        sq_f = float(sq)

        lower_is_better = _is_error_metric(row.get("metric_name"))
        row["score_gap"] = float((sc_f - sq_f) if lower_is_better else (sq_f - sc_f))  # >0 => quantum advantage

        row["advantage_derived"] = row.get("quantum_advantage_reported") is None
        if row["advantage_derived"]:
            row["quantum_advantage_reported"] = bool(row["score_gap"] > 0.01)

    for col in ("experiment_label", "quantum_model", "classical_baseline", "encoding_type", "metric_name"):
        if not _is_valid_value(row.get(col)):
            row[col] = "unspecified"

    row.update(classify_dataset_quality(row))      # dataset_quality / quality_score / quality_failed
    missing = [c for c in FINAL_COLUMNS if not _is_valid_value(row.get(c))]
    if missing:
        return None, f"empty columns: {missing}"

    return {c: row[c] for c in FINAL_COLUMNS}, None


def enrich_record(
    rec: Dict[str, Any],
    dataset_registry: DatasetRegistry,
    kernel_provider: Callable = simulated_kernel_provider,
    lambda_reg: float = LAMBDA_REG,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Converts an API record (1 experiment) into a complete row. Returns (row, failure_reason)."""
    rec = dict(rec)
    rec["score_classical"] = _normalize_score(rec.get("score_classical"), rec.get("metric_name"))
    rec["score_quantum"] = _normalize_score(rec.get("score_quantum"), rec.get("metric_name"))

    for required in ("n_qubits", "score_classical", "score_quantum"):
        if not _is_valid_value(rec.get(required)):
            return None, f"the paper does not report '{required}' for this experiment"
    if int(rec["n_qubits"]) < 1:
        return None, "invalid n_qubits"

    key = dataset_registry.resolve(rec.get("suggested_local_dataset_key"), rec.get("dataset_name"))
    if key is None:
        return None, f"no local data for dataset '{rec.get('dataset_name')}' (register it in DatasetRegistry)"

    try:
        ds = dataset_registry.get(key)
        if rec.get("task_type_paper") and rec["task_type_paper"].lower() != ds.task_type:
            logger.warning("Dataset '%s': the paper says '%s' but the local data looks like '%s'. Using the local one.",
                           key, rec["task_type_paper"], ds.task_type)

        base = dataset_level_metrics(ds, lambda_reg)                        # cached per dataset

        if ds.X_std is None:
            raise ValueError(f"ds.X_std is not initialised for dataset {key}")

        K_Q, source, n_q_sim = _get_kernel(kernel_provider, ds.X_std, rec)
        k_latent = max(1, min(int(rec["n_qubits"]), ds.X.shape[1]))
        exp_m = experiment_level_metrics(ds, K_Q, k_latent, lambda_reg)
    except Exception as e:  # LinAlgError, memory, malformed data...
        return None, f"error computing metrics: {type(e).__name__}: {e}"

    stem = Path(rec["source_file"]).stem
    row: Dict[str, Any] = {
        "experiment_id": f"{stem}|{key}|d{rec['dataset_idx']}e{rec['experiment_idx']}",
        "source_file": rec["source_file"],
        "paper_title": rec.get("paper_title") or stem,
        "dataset_name": rec["dataset_name"],
        "dataset_local_key": key,
        "domain_type": rec.get("domain_type"),
        "task_type": ds.task_type,
        "n_qubits_simulated": n_q_sim,
        "kernel_source": source,
    }
    for c in ("experiment_label", "quantum_model", "classical_baseline", "encoding_type", "n_qubits",
              "circuit_depth", "is_real_hardware", "metric_name", "score_classical", "score_quantum",
              "quantum_advantage_reported", "kernel_concentration_observed"):
        row[c] = rec.get(c)
    row.update(base)
    row.update(exp_m)
    return complete_and_validate_row(row)


# ==============================================================================
# 7. SAFE CSV WRITING
# ==============================================================================

def save_rows_to_csv(
    rows: List[Dict[str, Any]],
    output_csv_path: str,
    columns: Optional[List[str]] = FINAL_COLUMNS,
    replace_files: Iterable[str] = (),
):
    """
    Appends rows while ALWAYS keeping the same column schema. Rules:
      - Reindexes to the fixed schema (or to the union of columns if columns=None).
      - Re-processing a paper replaces its previous rows (replace_files).
      - Deduplicates by experiment_id if present.
      - Atomic write (temporary file + os.replace).
    """
    if not rows:
        logger.info("No rows to save in '%s'.", output_csv_path)
        return

    target = Path(output_csv_path)
    df_new = pd.DataFrame(rows)
    df = df_new
    if target.exists() and target.stat().st_size > 0:
        df_old = pd.read_csv(target)
        replace = set(replace_files)
        if replace and "source_file" in df_old.columns:
            df_old = df_old[~df_old["source_file"].isin(replace)]
        df = pd.concat([df_old, df_new], ignore_index=True)

    if "experiment_id" in df.columns:
        df = df.drop_duplicates(subset="experiment_id", keep="last")

    if columns is not None:
        extras = [c for c in df.columns if c not in columns]
        df = df.reindex(columns=columns + extras)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8")
    os.replace(tmp, target)
    logger.info("Saved %d new rows in '%s' (total: %d).", len(df_new), output_csv_path, len(df))


def dataset_quality_summary(csv_path: str) -> pd.DataFrame:
    """Aggregates CSV rows per dataset: % of 'good' experiments and overall verdict (>= 50% -> 'good')."""
    df = pd.read_csv(csv_path)
    if df.empty or "dataset_quality" not in df.columns:
        return pd.DataFrame()
    df = df[df["dataset_quality"].isin(["good", "bad"])]
    if df.empty:
        return pd.DataFrame()
    res = (df.groupby("dataset_local_key")
             .agg(n_experiments=("dataset_quality", "size"),
                  frac_good=("dataset_quality", lambda s: float((s == "good").mean())),
                  mean_quality_score=("quality_score", "mean"))
             .reset_index())
    res["dataset_verdict"] = np.where(res["frac_good"] >= 0.5, "good", "bad")
    return res


# ==============================================================================
# 7b. MACHINE-LEARNING CLASSIFIER: good vs bad experiments for quantum advantage
# ==============================================================================

def build_classifier_features(df: pd.DataFrame) -> pd.DataFrame:
    """Builds the feature matrix from the CSV columns (same quantities as the heuristic rules, but as numbers)."""
    f = pd.DataFrame(index=df.index)
    n = df["n_samples"].clip(lower=1).astype(float)
    f["delta_linearity"] = df["delta_linearity"].astype(float)
    f["g_CQ_rel"] = df["g_CQ_star"].astype(float) / np.sqrt(n)                       # g_CQ* / sqrt(N)
    f["s_ratio"] = df["s_C_min"].astype(float) / df["s_Q"].astype(float).clip(lower=1e-12)   # s_C_min / s_Q
    f["d_eff_rel"] = df["d_eff_Q"].astype(float) / n                                  # d_eff / N
    for c in ("A_c_Q", "psi_huang", "eta_pca_k", "n_samples", "n_features_original", "n_qubits", "circuit_depth"):
        f[c] = df[c].astype(float)
    return f[CLASSIFIER_FEATURES].replace([np.inf, -np.inf], np.nan)


def train_quality_classifier(
    csv_path: str,
    target: str = CLASSIFIER_TARGET,
    cv: int = 10,
    seed: int = SEED,
    save_predictions: bool = True,
) -> Optional[Dict[str, Any]]:
    """
    CLASSIFICATION (supervised, binary): predicts from the computed metrics whether an experiment
    shows quantum advantage (target = quantum_advantage_reported: 1 = good, 0 = bad).

    Models compared (all from the course): Decision Tree (CART, Gini, pre-pruned), Random Forest
    (bagging + feature randomness), Gaussian Naive Bayes and SVM with RBF kernel.
    Validation: stratified k-fold cross-validation (course recommends 10 folds) GROUPED BY PAPER
    (source_file), so experiments of the same paper never appear in both train and test. Falls back to plain
    stratified CV if there are fewer than 3 papers.
    Metrics: accuracy, F1 and Matthews Correlation Coefficient (MCC, the course's metric for imbalanced classes);
    the best model is the one with the highest MCC. Also reports the confusion matrix, Random Forest feature
    importances and out-of-fold predictions (written to <csv>_classifier_predictions.csv).
    """
    df = pd.read_csv(csv_path)
    needed = [c for c in ("n_samples", "delta_linearity", "g_CQ_star", "s_Q", "s_C_min", "d_eff_Q", "A_c_Q",
                          "psi_huang", "eta_pca_k", "n_features_original", "n_qubits", "circuit_depth", target)
              if c not in df.columns]
    if needed:
        logger.error("Classifier skipped: missing columns %s.", needed)
        return None

    df = df.dropna(subset=[target]).reset_index(drop=True)
    X = build_classifier_features(df)
    y = df[target].astype(str).str.lower().isin(["true", "1", "1.0"]).astype(int).to_numpy()

    counts = np.bincount(y, minlength=2)
    if len(df) < 10 or counts.min() < 2:
        logger.warning("Classifier skipped: needs >= 10 rows and >= 2 per class (rows=%d, class counts=%s).",
                       len(df), counts.tolist())
        return None

    groups = df["source_file"].astype(str).to_numpy() if "source_file" in df.columns else None
    n_groups = len(set(groups)) if groups is not None else 0
    if groups is not None and n_groups >= 3:
        splitter = StratifiedGroupKFold(n_splits=min(cv, n_groups), shuffle=True, random_state=seed)
        cv_kind = f"StratifiedGroupKFold({splitter.n_splits}) by paper"
    else:
        splitter = StratifiedKFold(n_splits=min(cv, int(counts.min())), shuffle=True, random_state=seed)
        groups = None
        cv_kind = f"StratifiedKFold({splitter.n_splits})"

    models = {
        "decision_tree_CART": make_pipeline(
            SimpleImputer(strategy="median"),
            DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=3,   # pre-pruning
                                   class_weight="balanced", random_state=seed)),
        "random_forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=-1)),
        "gaussian_naive_bayes": make_pipeline(SimpleImputer(strategy="median"), GaussianNB()),
        "svm_rbf": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced")),
    }

    majority = int(np.argmax(counts))
    maj_pred = np.full_like(y, majority)
    results: Dict[str, Dict[str, float]] = {
        "majority_baseline": {
            "accuracy": float(accuracy_score(y, maj_pred)),
            "f1": float(f1_score(y, maj_pred, zero_division=0)),
            "mcc": float(matthews_corrcoef(y, maj_pred)),
        }
    }
    oof: Dict[str, np.ndarray] = {}
    for name, model in models.items():
        pred = cross_val_predict(model, X, y, cv=splitter, groups=groups)
        oof[name] = pred
        results[name] = {
            "accuracy": float(accuracy_score(y, pred)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "mcc": float(matthews_corrcoef(y, pred)),
        }

    best = max(models, key=lambda m: results[m]["mcc"])
    final = models["random_forest"].fit(X, y)
    importances = pd.Series(final[-1].feature_importances_, index=CLASSIFIER_FEATURES).sort_values(ascending=False)

    print(f"\n--- QUALITY CLASSIFIER (target={target}, n={len(df)}, +class={int(counts[1])}, "
          f"-class={int(counts[0])}, {cv_kind}) ---")
    print(pd.DataFrame(results).T.round(3).to_string())
    print(f"Best model (MCC): {best}")
    print("Confusion matrix [rows=true 0/1, cols=pred 0/1]:\n", confusion_matrix(y, oof[best]))
    print("Random Forest feature importances:\n", importances.round(3).to_string())

    if save_predictions:
        out = df[[c for c in ("experiment_id", "source_file", "dataset_local_key") if c in df.columns]].copy()
        out["true_label"] = y
        out["predicted_label"] = oof[best]
        out["predicted_quality"] = np.where(oof[best] == 1, "good", "bad")
        pred_path = Path(csv_path).with_name(Path(csv_path).stem + "_classifier_predictions.csv")
        out.to_csv(pred_path, index=False, encoding="utf-8")
        logger.info("Classifier predictions saved in '%s'.", pred_path)

    return {"metrics": results, "best_model": best, "feature_importances": importances.to_dict(), "cv": cv_kind}


def _pending_path(output_csv_path: str) -> str:
    p = Path(output_csv_path)
    return str(p.with_name(p.stem + "_pending" + p.suffix))


# ==============================================================================
# 8. PUBLIC FLOWS
# ==============================================================================

def process_paper(
    name: str,
    report: Optional[PaperReport],
    dataset_registry: DatasetRegistry,
    kernel_provider: Callable = simulated_kernel_provider,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Report -> (complete_rows, pending_rows). One row per experiment of each dataset in the paper."""
    if report is None:
        return [], [{"source_file": name, "reason": "extraction failed or invalid schema"}]

    records = flatten_report(report, name)
    logger.info("'%s': %d datasets, %d experiments extracted.", name, len(report.datasets), len(records))

    complete, pending = [], []
    for rec in records:
        row, reason = enrich_record(rec, dataset_registry, kernel_provider)
        if row is not None:
            complete.append(row)
        else:
            pending.append({**rec, "reason": reason})
            logger.warning("Pending [%s | %s]: %s", rec["dataset_name"], rec.get("experiment_label"), reason)
    return complete, pending


def register_paper_in_csv(
    name: str,
    report: Optional[PaperReport],
    output_csv_path: str,
    dataset_registry: Optional[DatasetRegistry] = None,
    kernel_provider: Callable = simulated_kernel_provider,
):
    """MODE 1: paper -> N datasets x M experiments -> COMPLETE rows in the CSV."""
    dataset_registry = dataset_registry or default_registry()
    complete, pending = process_paper(name, report, dataset_registry, kernel_provider=kernel_provider)
    save_rows_to_csv(complete, output_csv_path, replace_files=[name])
    if pending:
        save_rows_to_csv(pending, _pending_path(output_csv_path), columns=None, replace_files=[name])
    logger.info("'%s': %d complete rows, %d pending.", name, len(complete), len(pending))


def register_local_experiment_in_csv(
    output_csv_path: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    K_Q: np.ndarray,
    k_latent: int = 2,
    experiment_metadata: Optional[Dict[str, Any]] = None,
):
    """MODE 2: own experiment (X, y, K_Q) + metadata -> complete row in the same schema."""
    meta = dict(experiment_metadata or {})
    metrics = compute_math_metrics(X_train, y_train, K_Q, k_latent)

    row: Dict[str, Any] = {**meta, **metrics}
    row.setdefault("source_file", "local_experiment")
    row.setdefault("paper_title", "local")
    row.setdefault("dataset_local_key", meta.get("dataset_name", "local"))
    row.setdefault("task_type", infer_task_type(np.asarray(y_train)))
    row.setdefault("n_qubits_simulated", meta.get("n_qubits"))
    row.setdefault("kernel_source", "custom")
    row.setdefault("experiment_label", f"{meta.get('encoding_type', 'local')} local")
    row.setdefault("experiment_id", f"local|{meta.get('dataset_name', 'ds')}|{meta.get('encoding_type', '')}|"
                                    f"{meta.get('n_qubits', '')}|{meta.get('circuit_depth', '')}")

    valid_row, reason = complete_and_validate_row(row)
    if valid_row is None:
        logger.error("Local experiment NOT saved: %s", reason)
        save_rows_to_csv([{**row, "reason": reason}], _pending_path(output_csv_path), columns=None)
        return
    save_rows_to_csv([valid_row], output_csv_path)


def run_pipeline(
    papers_dir: str = "papers",
    output_csv: str = "meta_dataset_quantum_advantage.csv",
    dataset_registry: Optional[DatasetRegistry] = None,
    use_gemini: bool = True,
    json_fallback: str = "papers/papers.json",
    force_reextract: bool = False,
    kernel_provider: Callable = simulated_kernel_provider,
) -> Optional[pd.DataFrame]:
    """
    End-to-end entry point (this is what main.py calls):
      PDFs in papers_dir --Gemini--> structured report --> math metrics --> CSV.

    - use_gemini=True : calls the Gemini API for every PDF (results are cached in <papers_dir>/extracted/,
                        so already-processed papers do not cost API calls again; force_reextract=True ignores the cache).
    - use_gemini=False: skips the API and reads the hand-written JSON at json_fallback.

    Returns the quality-by-dataset summary DataFrame (or None if nothing could be summarised).
    """
    dataset_registry = dataset_registry or default_registry()

    if use_gemini:
        reports = load_reports_from_pdf_dir(papers_dir, dataset_registry, force=force_reextract)
    else:
        reports = load_reports_from_json(json_fallback)

    if not reports:
        logger.error("No papers to process.")
        return None

    for name, report in reports:
        print(f"\n--- PROCESSING PAPER: {name} ---")
        register_paper_in_csv(name, report, output_csv, dataset_registry, kernel_provider)

    if not Path(output_csv).exists():
        logger.warning("No rows were written to '%s'. Check '%s'.", output_csv, _pending_path(output_csv))
        return None

    summary = dataset_quality_summary(output_csv)
    if not summary.empty:
        print("\n--- QUALITY BY DATASET (rule-based) ---")
        print(summary.to_string(index=False))

    try:                                           # supervised ML classification good/bad
        train_quality_classifier(output_csv)
    except Exception as e:                         # never break the pipeline because of the classifier
        logger.error("Quality classifier failed: %s: %s", type(e).__name__, e)

    return summary if not summary.empty else None


def run_local_experiment_demo(output_csv: str) -> None:
    """Demo of MODE 2 with synthetic data (no paper involved)."""
    print("\n--- PROCESSING LOCAL EXPERIMENT ---")
    rng = np.random.default_rng(SEED)
    N = 50
    X_dummy = rng.standard_normal((N, 6))
    y_dummy = rng.choice([0, 1], size=N)
    dist = np.linalg.norm(X_dummy[:, None] - X_dummy[None, :], axis=-1) ** 2
    K_Q_dummy = np.exp(-0.15 * dist)

    register_local_experiment_in_csv(
        output_csv_path=output_csv,
        X_train=X_dummy, y_train=y_dummy, K_Q=K_Q_dummy, k_latent=3,
        experiment_metadata={
            "dataset_name": "Synthetic_Bloch_Data", "domain_type": "synthetic",
            "quantum_model": "QSVM", "classical_baseline": "SVM-RBF", "metric_name": "accuracy",
            "encoding_type": "ZZFeatureMap", "n_qubits": 6, "circuit_depth": 2,
            "is_real_hardware": False, "kernel_concentration_observed": False,
            "score_classical": 0.74, "score_quantum": 0.91, "quantum_advantage_reported": True,
        },
    )


# ==============================================================================
# 9. STANDALONE EXECUTION (python createCSV.py)
# ==============================================================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Builds the quantum-advantage meta-dataset CSV from papers.")
    parser.add_argument("--papers-dir", default="papers")
    parser.add_argument("--output", default="meta_dataset_quantum_advantage.csv")
    parser.add_argument("--no-gemini", action="store_true", help="Read papers/papers.json instead of calling the API.")
    parser.add_argument("--force", action="store_true", help="Ignore the extraction cache and call Gemini again.")
    parser.add_argument("--demo", action="store_true", help="Also register the synthetic local experiment.")
    args = parser.parse_args()

    run_pipeline(args.papers_dir, args.output, use_gemini=not args.no_gemini, force_reextract=args.force)
    if args.demo:
        run_local_experiment_demo(args.output)