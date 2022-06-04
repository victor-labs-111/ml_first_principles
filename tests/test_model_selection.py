import numpy as np

from mlscratch import model_selection
from mlscratch.linear_model import LogisticRegression
from mlscratch.model_selection import cross_val_accuracy, kfold_indices


def test_kfold_partitions():
    n, k = 23, 5
    seen = []
    for train, test in kfold_indices(n, k, seed=0):
        assert len(np.intersect1d(train, test)) == 0
        assert len(train) + len(test) == n
        seen.extend(test)
    assert sorted(seen) == list(range(n))


def test_scaler_only_sees_training_fold(monkeypatch):
    fitted_sizes = []

    class SpyScaler(model_selection.StandardScaler):
        def fit(self, X):
            fitted_sizes.append(len(X))
            return super().fit(X)

    monkeypatch.setattr(model_selection, "StandardScaler", SpyScaler)
    rng = np.random.RandomState(0)
    X = rng.randn(50, 2)
    y = (X[:, 0] > 0).astype(float)

    def make_model():
        return LogisticRegression(l2=0.1, max_iter=500)

    cross_val_accuracy(make_model, X, y, k=5, seed=0)
    assert fitted_sizes == [40] * 5  # 50 points, 5 folds -> always 40 training rows
