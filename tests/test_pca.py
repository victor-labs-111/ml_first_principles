import numpy as np
from sklearn.decomposition import PCA as SkPCA

from mlscratch.pca import PCA


def test_pca_matches_sklearn():
    rng = np.random.RandomState(0)
    X = rng.randn(50, 4) @ rng.randn(4, 4)
    ours = PCA(n_components=3).fit(X)
    theirs = SkPCA(n_components=3).fit(X)
    assert np.allclose(ours.explained_variance, theirs.explained_variance_)
    # components are only unique up to sign so flip ours to match sklearn
    signs = np.sign(np.sum(ours.components * theirs.components_, axis=1))
    assert np.allclose(ours.components * signs[:, None], theirs.components_)
    assert np.allclose(ours.transform(X) * signs, theirs.transform(X))


def test_pca_same_subspace():
    # doesnt care about signs at all: the projection matrices have to be equal
    rng = np.random.RandomState(1)
    X = rng.randn(50, 4) @ rng.randn(4, 4)
    ours = PCA(n_components=2).fit(X)
    theirs = SkPCA(n_components=2).fit(X)
    P1 = ours.components.T @ ours.components
    P2 = theirs.components_.T @ theirs.components_
    assert np.allclose(P1, P2)
