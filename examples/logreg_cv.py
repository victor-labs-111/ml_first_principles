"""5-fold CV for logistic regression with different l2 penalties.

The features are on very different scales and one column is constant, so they get
standardized, but the scaler is fit inside each training fold (see model_selection.py).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mlscratch.linear_model import LogisticRegression  # noqa: E402
from mlscratch.model_selection import cross_val_accuracy  # noqa: E402

SEED = 2

rng = np.random.RandomState(SEED)
n = 300
X = np.c_[100 * rng.randn(n), rng.randn(n), np.full(n, 4.2)]
logits = 0.03 * X[:, 0] - 1.5 * X[:, 1]
y = (rng.rand(n) < 1 / (1 + np.exp(-logits))).astype(float)

for l2 in [0.0, 0.01, 0.1, 1.0]:
    def make_model():
        return LogisticRegression(lr=0.5, max_iter=5000, l2=l2)

    scores = cross_val_accuracy(make_model, X, y, k=5, seed=SEED)
    print(f"l2={l2:<5} accuracy {scores.mean():.3f} +/- {scores.std():.3f}")
