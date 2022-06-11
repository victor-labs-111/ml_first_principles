import numpy as np
import pytest
from sklearn.decomposition import PCA as SkPCA

from mlscratch.pca import PCA


def make_data(seed=0, n=60, d=4):
    rng = np.random.RandomState(seed)
    return rng.randn(n, d) @ rng.randn(d, d) + rng.randn(d)


def align_signs(A, B):
    """flip the rows of A so they point the same way as the rows of B
    (singular vectors are only defined up to sign)"""
    signs = np.sign(np.sum(A * B, axis=1))
    return A * signs[:, None], signs


def test_matches_sklearn_up_to_sign():
    X = make_data()
    ours = PCA(n_components=3).fit(X)
    sk = SkPCA(n_components=3, svd_solver="full").fit(X)
    comps, signs = align_signs(ours.components_, sk.components_)
    assert np.allclose(comps, sk.components_, atol=1e-10)
    assert np.allclose(ours.explained_variance_, sk.explained_variance_)
    assert np.allclose(ours.explained_variance_ratio_, sk.explained_variance_ratio_)
    # the projections agree after the same sign flips
    assert np.allclose(ours.transform(X) * signs, sk.transform(X), atol=1e-10)


def test_same_subspace():
    # sign free check: the projection matrices V_k^T V_k have to be equal
    X = make_data(seed=1)
    ours = PCA(n_components=2).fit(X)
    sk = SkPCA(n_components=2, svd_solver="full").fit(X)
    P1 = ours.components_.T @ ours.components_
    P2 = sk.components_.T @ sk.components_
    assert np.allclose(P1, P2, atol=1e-10)


def test_full_reconstruction():
    X = make_data(seed=2)
    pca = PCA().fit(X)
    assert np.allclose(pca.inverse_transform(pca.transform(X)), X)


def test_reconstruction_error_matches_eigenvalues():
    # independent calculation: the error of a rank k reconstruction should be
    # (n - 1) * (sum of the covariance eigenvalues that were dropped)
    X = make_data(seed=3, n=80, d=5)
    k = 2
    pca = PCA(n_components=k).fit(X)
    err = np.sum((X - pca.inverse_transform(pca.transform(X))) ** 2)
    eigvals = np.linalg.eigh(np.cov(X, rowvar=False))[0]  # ascending order
    expected = (X.shape[0] - 1) * np.sum(eigvals[:X.shape[1] - k])
    assert np.isclose(err, expected)


def test_constant_column():
    rng = np.random.RandomState(4)
    X = np.c_[rng.randn(30, 2), np.full(30, 7.0)]
    pca = PCA().fit(X)
    assert np.all(np.isfinite(pca.components_))
    assert pca.explained_variance_[-1] < 1e-12


def test_constant_data():
    pca = PCA(n_components=2).fit(np.ones((10, 3)))
    assert np.allclose(pca.explained_variance_ratio_, 0.0)


def test_bad_n_components():
    with pytest.raises(ValueError):
        PCA(n_components=5).fit(np.zeros((10, 3)))
