import numpy as np
import pytest
from sklearn.cluster import KMeans as SkKMeans

from mlscratch.kmeans import KMeans, distortion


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


def test_distortion_independent():
    X = make_blobs(seed=1)
    km = KMeans(n_clusters=3, seed=0).fit(X)
    # brute force: for every point the squared distance to the closest center
    total = 0.0
    for x in X:
        total += min(np.sum((x - c) ** 2) for c in km.cluster_centers_)
    assert np.isclose(km.inertia_, total)
    assert np.isclose(distortion(X, km.cluster_centers_, km.labels_), total)


def test_label_numbering_doesnt_matter():
    X = make_blobs(seed=2)
    init = X[[0, 60, 120]]
    a = KMeans(n_clusters=3, init=init).fit(X)
    b = KMeans(n_clusters=3, init=init[::-1]).fit(X)
    assert np.isclose(a.inertia_, b.inertia_)
    assert same_partition(a.labels_, b.labels_)


def test_empty_cluster():
    X = make_blobs(seed=3)
    # third center is miles away from everything so it gets no points at first
    init = np.array([[0.0, 0.0], [5.0, 5.0], [100.0, 100.0]])
    km = KMeans(n_clusters=3, init=init).fit(X)
    assert np.all(np.isfinite(km.cluster_centers_))
    assert len(np.unique(km.labels_)) == 3


def test_all_points_identical():
    km = KMeans(n_clusters=2, seed=0).fit(np.ones((10, 2)))
    assert np.all(np.isfinite(km.cluster_centers_))
    assert km.inertia_ == 0.0


def test_too_few_points():
    with pytest.raises(ValueError):
        KMeans(n_clusters=5).fit(np.zeros((3, 2)))
