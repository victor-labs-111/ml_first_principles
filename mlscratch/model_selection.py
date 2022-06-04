"""k-fold cross validation.

Anything that gets fitted on the data (here the StandardScaler) has to be fitted on the
training fold only, otherwise the test fold leaks into the mean / std.
"""
import numpy as np

from mlscratch.preprocessing import StandardScaler


def kfold_indices(n, k=5, seed=None):
    if not 2 <= k <= n:
        raise ValueError("k has to be between 2 and n")
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(n), k)
    for i in range(k):
        train = np.concatenate([folds[j] for j in range(k) if j != i])
        yield train, folds[i]


def cross_val_accuracy(make_model, X, y, k=5, seed=None):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    scores = []
    for train, test in kfold_indices(len(y), k, seed):
        scaler = StandardScaler().fit(X[train])
        model = make_model().fit(scaler.transform(X[train]), y[train])
        pred = model.predict(scaler.transform(X[test]))
        scores.append(np.mean(pred == y[test]))
    return np.array(scores)
