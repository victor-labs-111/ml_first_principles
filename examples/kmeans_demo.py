"""K-means on 3 gaussian blobs, compared with sklearn started from the same centers."""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans as SkKMeans

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mlscratch.kmeans import KMeans  # noqa: E402

SEED = 0

rng = np.random.default_rng(SEED)
X = np.vstack([
    rng.normal([0, 0], 1, size=(100, 2)),
    rng.normal([5, 5], 1, size=(100, 2)),
    rng.normal([0, 6], 1, size=(100, 2)),
])

km = KMeans(n_clusters=3, seed=1).fit(X)
# same starting centers as ours (KMeans picks them with default_rng(seed).choice)
init = X[np.random.default_rng(1).choice(len(X), 3, replace=False)]
sk = SkKMeans(n_clusters=3, init=init, n_init=1, algorithm="full").fit(X)

print("our distortion:    ", round(km.inertia_, 6), f"({km.n_iter_} iterations)")
print("sklearn distortion:", round(sk.inertia_, 6))

plt.scatter(X[:, 0], X[:, 1], c=km.labels_, s=10)
plt.scatter(km.cluster_centers_[:, 0], km.cluster_centers_[:, 1], c="red", marker="x", s=100)
os.makedirs("figures", exist_ok=True)
plt.savefig("figures/kmeans_blobs.png", dpi=120)
