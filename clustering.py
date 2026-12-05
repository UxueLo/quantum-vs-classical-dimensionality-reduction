import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")   # save the figures as files without opening windows
import matplotlib.pyplot as plt
import optuna
from sklearn.cluster import KMeans, Birch, DBSCAN
from sklearn.metrics import (silhouette_score, calinski_harabasz_score, davies_bouldin_score,
                             adjusted_rand_score, adjusted_mutual_info_score,
                             homogeneity_score, completeness_score)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from config import (N_TRIALS, CLUSTERING_OBJECTIVE, MAX_CLUSTERS, MAX_NOISE_FRACTION,
                    SEARCH_COMPONENTS, N_COMPONENTS_LIST, N_COMPONENTS)
from utils import run_optuna_search, save_csv, print_table, best_components_summary
from reduction import reduce_all


def hopkins_statistic(X, n_repeats=10, random_state=42):
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    m = max(2, min(int(0.1 * n), n - 1))
    rng = np.random.default_rng(random_state)
    neighbors = NearestNeighbors(n_neighbors=2).fit(X)
    low, high = X.min(axis=0), X.max(axis=0)

    values = []
    for _ in range(n_repeats):
        real = X[rng.choice(n, size=m, replace=False)]
        synthetic = rng.uniform(low, high, size=(m, d))
        w = neighbors.kneighbors(real, n_neighbors=2)[0][:, 1]  # the first neighbor is the point
        u = neighbors.kneighbors(synthetic, n_neighbors=1)[0][:, 0]
        # Both sums are divided by the same scale
        scale = np.median(np.concatenate([u, w]))
        scale = scale if scale > 0 else 1.0
        sum_u, sum_w = np.sum((u / scale) ** d), np.sum((w / scale) ** d)
        if sum_u + sum_w > 0:
            values.append(sum_u / (sum_u + sum_w))
    return float(np.mean(values)) if values else np.nan


class DBSCANWithPredict(DBSCAN):
    def fit(self, X, y=None, sample_weight=None):
        X = np.asarray(X, dtype=float)
        super().fit(X, sample_weight=sample_weight)
        self.core_points_ = X[self.core_sample_indices_]
        self.core_labels_ = self.labels_[self.core_sample_indices_]
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if len(self.core_points_) == 0:
            return np.full(len(X), -1)
        distance, index = NearestNeighbors(n_neighbors=1).fit(self.core_points_).kneighbors(X)
        labels = self.core_labels_[index[:, 0]].copy()
        labels[distance[:, 0] > self.eps] = -1
        return labels


# Function that computes all the clustering metrics seen in class
def evaluation_clustering(X, labels, y_true):
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    y_true = np.asarray(y_true)
    is_clustered = labels != -1
    n_clusters = len(np.unique(labels[is_clustered]))

    metrics = {"n_clusters": n_clusters, "noise_fraction": float(1 - is_clustered.mean()),
               "silhouette": np.nan, "calinski_harabasz": np.nan, "davies_bouldin": np.nan}
    # The internal metrics need at least 2 clusters and less clusters than examples
    if n_clusters >= 2 and is_clustered.sum() > n_clusters:
        metrics["silhouette"] = silhouette_score(X[is_clustered], labels[is_clustered])
        metrics["calinski_harabasz"] = calinski_harabasz_score(X[is_clustered], labels[is_clustered])
        metrics["davies_bouldin"] = davies_bouldin_score(X[is_clustered], labels[is_clustered])

    # Mutual Information (not adjusted for chance, grows with the number of clusters) and V-measure
    # (only combines homogeneity and completeness) are not used
    metrics["ari"] = adjusted_rand_score(y_true, labels)
    metrics["ami"] = adjusted_mutual_info_score(y_true, labels)
    metrics["homogeneity"] = homogeneity_score(y_true, labels)
    metrics["completeness"] = completeness_score(y_true, labels)
    return metrics


# Function that draws the first 2 dimensions of the reduced train set coloured by the real classes
def plot_clusters(title, results, X, y_true, folder="results"):
    if not results or X.shape[1] < 2:
        return
    os.makedirs(folder, exist_ok=True)
    panels = [("Real classes", np.unique(np.asarray(y_true), return_inverse=True)[1])]
    panels += [(f"{r['model']} ({r['train_metrics']['n_clusters']} clusters)", r["labels_train"]) for r in results]

    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4))
    for ax, (panel_title, labels) in zip(np.atleast_1d(axes), panels):
        labels = np.asarray(labels)
        noise = labels == -1
        ax.scatter(X[~noise, 0], X[~noise, 1], c=labels[~noise], cmap="tab10", s=12)
        if noise.any():
            ax.scatter(X[noise, 0], X[noise, 1], c="lightgray", marker="x", s=12)
        ax.set_title(panel_title, fontsize=9)
    fig.suptitle(f"Clusters in the first 2 dimensions (train set) - {title}")
    fig.tight_layout()
    fig.savefig(os.path.join(folder, f"clusters_{title}.png"), dpi=120)
    plt.close(fig)


def clustering(X_train, y_train, X_test, y_test, title="dataset"):
    n_train = len(X_train)
    max_clusters = max(2, min(MAX_CLUSTERS, n_train - 1))

    # Clustering is unsupervised, the real labels are NEVER used to choose the hyperparameters
    # Optuna optimizes an internal metric of the train set (CLUSTERING_OBJECTIVE)
    # The labels are only used in the external evaluation
    direction = "minimize" if CLUSTERING_OBJECTIVE == "davies_bouldin" else "maximize"

    # Distance scale of the data (distance to the 5th nearest neighbor)
    # The DBSCAN eps and the BIRCH threshold are distances, so their search ranges are built from it to adapt to any dataset and any reduction method
    k = max(1, min(5, n_train - 1))
    kth_distance = NearestNeighbors(n_neighbors=k + 1).fit(X_train).kneighbors(X_train)[0][:, -1]
    dist_low = max(float(np.percentile(kth_distance, 5)), 1e-6)
    dist_high = max(float(kth_distance.max()) * 3, dist_low * 10)

    def space_kmeans(trial):
        n_clusters = trial.suggest_int("n_clusters", 2, max_clusters)
        init = trial.suggest_categorical("init", ["k-means++", "random"])
        n_init = trial.suggest_int("n_init", 1, 20)
        max_iter = trial.suggest_int("max_iter", 100, 500, step=100)
        model = KMeans(n_clusters=n_clusters, init=init, n_init=n_init, max_iter=max_iter, random_state=42)
        return model, {"n_clusters": n_clusters, "init": init, "n_init": n_init, "max_iter": max_iter}

    def space_birch(trial):
        n_clusters = trial.suggest_int("n_clusters", 2, max_clusters)
        threshold = trial.suggest_float("threshold", dist_low, dist_high, log=True)
        branching_factor = trial.suggest_int("branching_factor", 10, 100, step=10)
        model = Birch(n_clusters=n_clusters, threshold=threshold, branching_factor=branching_factor)
        return model, {"n_clusters": n_clusters, "threshold": round(threshold, 5),
                       "branching_factor": branching_factor}

    # DBSCAN (density based: the number of clusters is not chosen, it is found)
    def space_dbscan(trial):
        eps = trial.suggest_float("eps", dist_low, dist_high, log=True)
        min_samples = trial.suggest_int("min_samples", 3, 20)
        return DBSCANWithPredict(eps=eps, min_samples=min_samples), {"eps": round(eps, 5), "min_samples": min_samples}

    def space_gaussian_mixture(trial):
        n_components = trial.suggest_int("n_components", 2, max_clusters)
        covariance_type = trial.suggest_categorical("covariance_type", ["full", "tied", "diag", "spherical"])
        reg_covar = trial.suggest_float("reg_covar", 1e-6, 1e-1, log=True)
        init_params = trial.suggest_categorical("init_params", ["kmeans", "random"])
        n_init = trial.suggest_int("n_init", 1, 5)
        model = GaussianMixture(n_components=n_components, covariance_type=covariance_type, reg_covar=reg_covar,
                                init_params=init_params, n_init=n_init, max_iter=200, random_state=42)
        return model, {"n_components": n_components, "covariance_type": covariance_type,
                       "reg_covar": round(reg_covar, 6), "init_params": init_params, "n_init": n_init}

    spaces = [("K-Means", space_kmeans),
              ("BIRCH", space_birch),
              ("DBSCAN", space_dbscan),
              ("Gaussian Mixture", space_gaussian_mixture)]

    # Optuna optimizes the internal metric of the clusters found in the train set without using the real labels
    # The fitted model then labels the test set and all the metrics are computed on both sets
    def evaluate_trial(model, hyperparameters):
        start = time.perf_counter()
        try:
            labels_train = np.asarray(model.fit_predict(X_train))
        except ValueError:
            raise optuna.TrialPruned()
        train_time = time.perf_counter() - start

        train_metrics = evaluation_clustering(X_train, labels_train, y_train)
        # Discard the trivial solutions, less than 2 clusters, or DBSCAN labelling almost everything as noise
        if np.isnan(train_metrics[CLUSTERING_OBJECTIVE]) or train_metrics["noise_fraction"] > MAX_NOISE_FRACTION:
            raise optuna.TrialPruned()

        labels_test = np.asarray(model.predict(X_test))
        test_metrics = evaluation_clustering(X_test, labels_test, y_test)

        def rounded(metrics):
            return {k: (int(v) if k == "n_clusters" else round(float(v), 3)) for k, v in metrics.items()}

        score = float(train_metrics[CLUSTERING_OBJECTIVE])
        result = {"hyperparameters": hyperparameters, "objective_score": score,
                  "train_time_s": round(train_time, 4),
                  "train_metrics": rounded(train_metrics), "test_metrics": rounded(test_metrics),
                  "labels_train": labels_train}
        return score, result

    results = []
    for name, space in spaces:
        results += run_optuna_search(name, space, evaluate_trial, direction=direction,
                                     n_trials=N_TRIALS, study_name=f"clustering_{title}_{name}")

    # Table with every configuration tried, one row per Optuna trial, saved as a CSV in the "results" folder
    metric_columns = ["n_clusters", "noise_fraction", "silhouette", "calinski_harabasz", "davies_bouldin",
                      "ari", "ami", "homogeneity", "completeness"]
        save_csv([{"model": r["model"], "hyperparameters": r["hyperparameters"], "train_time_s": r["train_time_s"],
               **{f"train_{k}": v for k, v in r["train_metrics"].items()},
               **{f"test_{k}": v for k, v in r["test_metrics"].items()}} for r in results],
             ["model", "hyperparameters", "train_time_s"]
             + [f"train_{m}" for m in metric_columns] + [f"test_{m}" for m in metric_columns],
             f"clustering_all_configs_{title}.csv")

    # Best configuration of each algorithm according to the optimized internal metric
    best = {}
    for r in results:
        if r["model"] not in best:
            best[r["model"]] = r
        elif (r["objective_score"] > best[r["model"]]["objective_score"] if direction == "maximize"
              else r["objective_score"] < best[r["model"]]["objective_score"]):
            best[r["model"]] = r

    plot_clusters(title, list(best.values()), X_train, y_train)

    return list(best.values())


def data_clust(df):
    print("\n" + "=" * 40 + " CLUSTERING " + "=" * 40)
    # For every dataset the clustering target feature (the real classes) will be index = 2.
    # NOT used to cluster, only used to split the data and for the external evaluation
    y = df[:, 2]
    X = np.delete(df, 2, axis=1).astype(float)  # every column except column 2

    _, counts = np.unique(y, return_counts=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if counts.min() >= 2 else None
    )

    # The clustering algorithms and the Hopkins statistic are based on distances, so the features are
    # standardized before the reduction
    scaler = StandardScaler().fit(X_train)
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

    # Search: every number of components of N_COMPONENTS_LIST. Final run: the fixed number of config.py
    n_values = N_COMPONENTS_LIST if SEARCH_COMPONENTS else [N_COMPONENTS["clustering"]]
    reduced = reduce_all(X_train, y_train, X_test, y_test, n_values)

    internal_names = ["silhouette", "calinski_harabasz", "davies_bouldin"]
    external_names = ["ari", "ami", "homogeneity", "completeness"]

    summary = []
    for name, (Xtr, ytr, Xte, yte) in reduced.items():
        print(f"\n########## {name} ##########")

        # Cluster tendency, is there any cluster structure in this reduced dataset before clustering it
        hopkins = hopkins_statistic(Xtr)
        tendency = ("strong cluster tendency" if hopkins > 0.75
                    else "no cluster tendency (uniform data)" if hopkins <= 0.5 else "weak cluster tendency")
        print(f"Hopkins statistic (train set): {round(hopkins, 3)} -> {tendency}")

        results = clustering(Xtr, ytr, Xte, yte, title=name)
        if not results:
            print("No valid clustering configuration was found")
            continue

        # Best algorithm of this reduction and number of components (optimized internal metric), for the final summary
        higher_is_better = CLUSTERING_OBJECTIVE != "davies_bouldin"
        scores = [r["train_metrics"][CLUSTERING_OBJECTIVE] for r in results]
        best = results[int(np.argmax(scores) if higher_is_better else np.argmin(scores))]
        method, n = name.rsplit("_n", 1)
        summary.append({"method": method, "n": int(n), "model": best["model"],
                        "score": best["train_metrics"][CLUSTERING_OBJECTIVE]})

        # Internal evaluation
        # Silhouette and Calinski-Harabasz: higher is better.
        # Davies-Bouldin: lower is better
        # The test metrics use the clusters predicted for the test set
        print(f"\nInternal evaluation (the optimized metric is {CLUSTERING_OBJECTIVE}):")
        rows = []
        for r in results:
            row = {"model": r["model"], "n_clusters": r["train_metrics"]["n_clusters"],
                   "noise_fraction": r["train_metrics"]["noise_fraction"]}
            row.update({f"{m}_train": r["train_metrics"][m] for m in internal_names})
            row.update({f"{m}_test": r["test_metrics"][m] for m in internal_names})
            rows.append(row)
        print_table(rows, ["model", "n_clusters", "noise_fraction"] + [f"{m}_train" for m in internal_names]
                    + [f"{m}_test" for m in internal_names])

        # External evaluation
        # compares the clusters with the real labels, clustering is still unsupervised
        for split, key in [("train", "train_metrics"), ("test", "test_metrics")]:
            print(f"\nExternal evaluation ({split} set):")
            rows = []
            for r in results:
                row = {"model": r["model"]}
                row.update({m: r[key][m] for m in external_names})
                rows.append(row)
            print_table(rows, ["model"] + external_names)

        print("\nBest hyperparameters (Optuna):")
        for r in results:
            print(f"   {r['model']}: {r['hyperparameters']}")

    if summary:
        best_components_summary(summary, f"{CLUSTERING_OBJECTIVE}_train", CLUSTERING_OBJECTIVE != "davies_bouldin",
                                "clustering")