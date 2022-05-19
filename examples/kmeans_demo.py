import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mlscratch.kmeans import KMeans  # noqa: E402

rng = np.random.default_rng(0)
X = np.vstack([
    rng.normal([0, 0], 1, size=(100, 2)),
    rng.normal([5, 5], 1, size=(100, 2)),
    rng.normal([0, 6], 1, size=(100, 2)),
])

km = KMeans(n_clusters=3, seed=1).fit(X)
print("centers:\n", km.cluster_centers_)
print("inertia:", km.inertia_, "iterations:", km.n_iter_)

plt.scatter(X[:, 0], X[:, 1], c=km.labels_, s=10)
plt.scatter(km.cluster_centers_[:, 0], km.cluster_centers_[:, 1], c="red", marker="x", s=100)
plt.show()
