"""K-means (Lloyd's algorithm).

objective (distortion, sklearn calls it inertia): sum_i ||x_i - c_{label_i}||^2

init: None -> k distinct data points chosen at random (default_rng(seed)),
      or an array (k, d) with the starting centers (the tests use this to compare
      with sklearn from exactly the same start).
Empty clusters: a center that gets no points is moved to the point that is farthest
from its current center, so there are always k clusters.
Stopping rule: stop when the assignments don't change anymore, or after max_iter.
"""
import numpy as np


def squared_distances(X, C):
    # (n, 1, d) - (1, k, d) -> (n, k, d), then sum over d
    return ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)


def distortion(X, C, labels):
    return float(np.sum((X - C[labels]) ** 2))


class KMeans:
    def __init__(self, n_clusters=3, max_iter=300, init=None, seed=None):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.init = init
        self.seed = seed

    def _init_centers(self, X):
        if self.init is not None:
            C = np.array(self.init, dtype=float)
            if C.shape != (self.n_clusters, X.shape[1]):
                raise ValueError(f"init should have shape {(self.n_clusters, X.shape[1])}")
            return C
        rng = np.random.default_rng(self.seed)
        idx = rng.choice(X.shape[0], self.n_clusters, replace=False)
        return X[idx].copy()

    def _update_centers(self, X, labels):
        k = self.n_clusters
        C = np.zeros((k, X.shape[1]))
        counts = np.bincount(labels, minlength=k)
        for j in range(k):
            if counts[j] > 0:
                C[j] = X[labels == j].mean(axis=0)
        empty = np.flatnonzero(counts == 0)
        if len(empty) > 0:
            # distance of every point to its own (non empty) center
            d = np.sum((X - C[labels]) ** 2, axis=1)
            farthest = np.argsort(d)[::-1]
            for j, i in zip(empty, farthest):
                C[j] = X[i]
        return C

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if X.shape[0] < self.n_clusters:
            raise ValueError("need at least n_clusters points")
        C = self._init_centers(X)
        labels = None
        for it in range(self.max_iter):
            new_labels = np.argmin(squared_distances(X, C), axis=1)
            if labels is not None and np.array_equal(new_labels, labels):
                break
            labels = new_labels
            C = self._update_centers(X, labels)
        # final assignment so labels_ always belong to cluster_centers_
        # (before, hitting max_iter could leave labels from the previous step)
        labels = np.argmin(squared_distances(X, C), axis=1)
        self.cluster_centers_ = C
        self.labels_ = labels
        self.inertia_ = distortion(X, C, labels)
        self.n_iter_ = it + 1
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return np.argmin(squared_distances(X, self.cluster_centers_), axis=1)
