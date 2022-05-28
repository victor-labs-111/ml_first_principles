import numpy as np


class StandardScaler:
    """(X - mean) / std per column.

    Constant columns have std 0 (or ~1e-17 because of rounding, e.g. a column of 0.1s),
    dividing by that gives inf / huge numbers. Those columns are only centred instead.
    """

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        tiny = std <= 1e-12 * np.maximum(np.abs(self.mean_), 1.0)
        std[tiny] = 1.0
        self.scale_ = std
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)
