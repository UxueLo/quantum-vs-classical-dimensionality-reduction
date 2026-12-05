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