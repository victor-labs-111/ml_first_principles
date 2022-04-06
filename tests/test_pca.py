import numpy as np
from sklearn.decomposition import PCA as SkPCA

from mlscratch.pca import PCA


def test_pca_matches_sklearn():
    rng = np.random.RandomState(0)
    X = rng.randn(50, 4) @ rng.randn(4, 4)
    ours = PCA(n_components=3).fit(X)
    theirs = SkPCA(n_components=3).fit(X)
    assert np.allclose(ours.explained_variance, theirs.explained_variance_)
    assert np.allclose(ours.components, theirs.components_)
