import numpy as np


def squared_distances(X, C):
    # (n, 1, d) - (1, k, d) -> (n, k, d), then sum over d
    return ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)


class KMeans:
    def __init__(self, n_clusters=3, max_iter=300, init=None, seed=None):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.init = init
        self.seed = seed

    def _update_centers(self, X, labels):
        k = self.n_clusters
        C = np.zeros((k, X.shape[1]))
        counts = np.bincount(labels, minlength=k)
        for j in range(k):
            if counts[j] > 0:
                C[j] = X[labels == j].mean(axis=0)
        # a center with no points used to become nan (mean of nothing).
        # move it to the point that is farthest from its own center instead
        empty = np.flatnonzero(counts == 0)
        if len(empty) > 0:
            d = np.sum((X - C[labels]) ** 2, axis=1)
            farthest = np.argsort(d)[::-1]
            for j, i in zip(empty, farthest):
                C[j] = X[i]
        return C

    def fit(self, X):
        if self.init is not None:
            centers = np.array(self.init, dtype=float)
        else:
            rng = np.random.default_rng(self.seed)
            idx = rng.choice(len(X), self.n_clusters, replace=False)
            centers = X[idx]
        labels = None
        for it in range(self.max_iter):
            new_labels = np.argmin(squared_distances(X, centers), axis=1)
            # stop when nothing changes (exact, unlike allclose on the centers)
            if labels is not None and np.array_equal(new_labels, labels):
                break
            labels = new_labels
            centers = self._update_centers(X, labels)
        # old loop version (way too slow for 1000+ points)
        # for i in range(len(X)):
        #     dists = [np.linalg.norm(X[i] - c) for c in centers]
        #     labels[i] = np.argmin(dists)
        self.cluster_centers_ = centers
        self.labels_ = labels
        self.inertia_ = np.sum((X - centers[labels]) ** 2)
        self.n_iter_ = it + 1
        return self

    def predict(self, X):
        return np.argmin(squared_distances(X, self.cluster_centers_), axis=1)
