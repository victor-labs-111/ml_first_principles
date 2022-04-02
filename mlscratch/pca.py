import numpy as np


class PCA:
    def __init__(self, n_components):
        self.n_components = n_components

    def fit(self, X):
        self.mean = X.mean(axis=0)
        Xc = X - self.mean
        cov = Xc.T @ Xc / (len(X) - 1)
        # cov = np.cov(X.T)  same thing
        eigvals, eigvecs = np.linalg.eig(cov)
        # eig sometimes returns complex numbers with 0 imaginary part??
        eigvals = eigvals.real
        eigvecs = eigvecs.real
        order = np.argsort(eigvals)[::-1]
        eigvals = eigvals[order]
        eigvecs = eigvecs[:, order]
        self.components = eigvecs[:, :self.n_components].T
        self.explained_variance = eigvals[:self.n_components]
        return self

    def transform(self, X):
        return (X - self.mean) @ self.components.T
