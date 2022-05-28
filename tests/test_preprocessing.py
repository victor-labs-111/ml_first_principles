import numpy as np

from mlscratch.preprocessing import StandardScaler


def test_standardize():
    rng = np.random.RandomState(0)
    X = rng.randn(100, 3) * [1.0, 10.0, 0.1] + [5.0, -2.0, 0.0]
    Z = StandardScaler().fit_transform(X)
    assert np.allclose(Z.mean(axis=0), 0.0)
    assert np.allclose(Z.std(axis=0), 1.0)


def test_constant_column():
    # a column of 0.1s: the mean isnt exactly 0.1, so std comes out ~1e-17 instead of 0
    X = np.c_[np.arange(10.0), np.full(10, 0.1)]
    Z = StandardScaler().fit_transform(X)
    assert np.all(np.isfinite(Z))
    assert np.allclose(Z[:, 1], 0.0)
