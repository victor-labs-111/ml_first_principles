import numpy as np

from mlscratch.kmeans import KMeans


def make_blobs(seed=0, n=50):
    rng = np.random.RandomState(seed)
    centers = np.array([[0.0, 0.0], [5.0, 5.0], [0.0, 6.0]])
    return np.vstack([c + rng.randn(n, 2) for c in centers])


def test_empty_cluster():
    X = make_blobs(seed=3)
    # third center is miles away from everything so it gets no points at first
    init = np.array([[0.0, 0.0], [5.0, 5.0], [100.0, 100.0]])
    km = KMeans(n_clusters=3, init=init).fit(X)
    assert np.all(np.isfinite(km.cluster_centers_))
    assert len(np.unique(km.labels_)) == 3
