import numpy as np
from sklearn.cluster import KMeans as SkKMeans

from mlscratch.kmeans import KMeans


def make_blobs(seed=0, n=50):
    rng = np.random.RandomState(seed)
    centers = np.array([[0.0, 0.0], [5.0, 5.0], [0.0, 6.0]])
    return np.vstack([c + rng.randn(n, 2) for c in centers])


def same_partition(a, b):
    """True if two labelings are the same up to renaming the clusters"""
    mapping = {}
    for i, j in zip(a, b):
        if mapping.setdefault(i, j) != j:
            return False
    return len(set(mapping.values())) == len(mapping)


def test_matches_sklearn_same_init():
    X = make_blobs()
    init = X[[0, 1, 2]]  # all three start in the same blob on purpose
    ours = KMeans(n_clusters=3, init=init).fit(X)
    sk = SkKMeans(n_clusters=3, init=init, n_init=1, algorithm="full", tol=0.0).fit(X)
    assert np.isclose(ours.inertia_, sk.inertia_)
    assert same_partition(ours.labels_, sk.labels_)


def test_empty_cluster():
    X = make_blobs(seed=3)
    # third center is miles away from everything so it gets no points at first
    init = np.array([[0.0, 0.0], [5.0, 5.0], [100.0, 100.0]])
    km = KMeans(n_clusters=3, init=init).fit(X)
    assert np.all(np.isfinite(km.cluster_centers_))
    assert len(np.unique(km.labels_)) == 3
