import numpy as np


class KMeans:
    def __init__(self, n_clusters=3, max_iter=100, seed=None):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.seed = seed

    def fit(self, X):
        rng = np.random.default_rng(self.seed)
        # pick k random points as the starting centers
        idx = rng.choice(len(X), self.n_clusters, replace=False)
        centers = X[idx]
        for it in range(self.max_iter):
            # assign each point to the closest center
            labels = np.zeros(len(X), dtype=int)
            for i in range(len(X)):
                dists = [np.linalg.norm(X[i] - c) for c in centers]
                labels[i] = np.argmin(dists)
            # move the centers to the mean of their points
            centers = np.array([X[labels == j].mean(axis=0) for j in range(self.n_clusters)])
            # print(it, centers)
        self.cluster_centers_ = centers
        self.labels_ = labels
        return self

    def predict(self, X):
        dists = np.array([[np.linalg.norm(x - c) for c in self.cluster_centers_] for x in X])
        return np.argmin(dists, axis=1)
