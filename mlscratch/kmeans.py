import numpy as np


def squared_distances(X, C):
    # (n, 1, d) - (1, k, d) -> (n, k, d), then sum over d
    return ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)


class KMeans:
    def __init__(self, n_clusters=3, max_iter=300, seed=None):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.seed = seed

    def fit(self, X):
        rng = np.random.default_rng(self.seed)
        idx = rng.choice(len(X), self.n_clusters, replace=False)
        centers = X[idx]
        for it in range(self.max_iter):
            labels = np.argmin(squared_distances(X, centers), axis=1)
            new_centers = np.array([X[labels == j].mean(axis=0) for j in range(self.n_clusters)])
            if np.allclose(new_centers, centers):
                break
            centers = new_centers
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
