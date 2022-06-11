"""PCA with the SVD of the centred data.

Xc = U S V^T  ->  cov = V (S^2 / (n - 1)) V^T, so the rows of V^T are the principal
directions and S_i^2 / (n - 1) is the variance along direction i (already sorted).
Directions are only defined up to sign, see notes/pca.md.
"""
import numpy as np


class PCA:
    def __init__(self, n_components=None):
        self.n_components = n_components

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        n, d = X.shape
        if n < 2:
            raise ValueError("need at least 2 samples")
        k = self.n_components if self.n_components is not None else min(n, d)
        if not 1 <= k <= min(n, d):
            raise ValueError(f"n_components has to be between 1 and {min(n, d)}")
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        self.components_ = Vt[:k]
        self.singular_values_ = S[:k]
        self.explained_variance_ = S[:k] ** 2 / (n - 1)
        total = np.sum(S ** 2)
        if total > 0:
            self.explained_variance_ratio_ = S[:k] ** 2 / total
        else:
            # all points identical, nothing to explain (avoid 0/0)
            self.explained_variance_ratio_ = np.zeros(k)
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mean_) @ self.components_.T

    def inverse_transform(self, Z):
        return np.asarray(Z, dtype=float) @ self.components_ + self.mean_

    def fit_transform(self, X):
        return self.fit(X).transform(X)
