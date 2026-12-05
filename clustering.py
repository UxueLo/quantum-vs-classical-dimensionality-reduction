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