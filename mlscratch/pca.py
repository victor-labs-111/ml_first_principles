import numpy as np


class PCA:
    def __init__(self, n_components):
        self.n_components = n_components

    def fit(self, X):
        self.mean = X.mean(axis=0)
        Xc = X - self.mean
        # svd of the centered data instead of eig of the covariance:
        # Xc = U S Vt, cov = Vt.T S^2 Vt / (n-1), so rows of Vt are the
        # eigenvectors and S^2/(n-1) are the eigenvalues. more stable, no complex
        # numbers and already sorted
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        self.components = Vt[:self.n_components]
        self.explained_variance = S[:self.n_components] ** 2 / (len(X) - 1)
        # old eig version
        # cov = Xc.T @ Xc / (len(X) - 1)
        # eigvals, eigvecs = np.linalg.eig(cov)
        # order = np.argsort(eigvals.real)[::-1]
        # self.components = eigvecs[:, order[:self.n_components]].real.T
        return self

    def transform(self, X):
        return (X - self.mean) @ self.components.T

    def inverse_transform(self, Z):
        return Z @ self.components + self.mean
