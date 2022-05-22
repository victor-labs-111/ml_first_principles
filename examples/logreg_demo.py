"""Logistic regression on two overlapping gaussian blobs, compared with sklearn."""
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression as SkLogReg

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mlscratch.linear_model import LogisticRegression  # noqa: E402

SEED = 1

rng = np.random.RandomState(SEED)
n = 100
X = np.r_[rng.randn(n, 2) + [-1, -1], rng.randn(n, 2) + [1, 1]]
y = np.r_[np.zeros(n), np.ones(n)]

model = LogisticRegression(lr=1.0, max_iter=20000, tol=1e-9).fit(X, y)
sk = SkLogReg(penalty="none", solver="newton-cg", tol=1e-8).fit(X, y)  # lbfgs stops too early
sk_theta = np.r_[sk.intercept_, sk.coef_.ravel()]

print("ours:   ", model.theta_)
print("sklearn:", sk_theta)
print(f"max abs diff: {np.max(np.abs(model.theta_ - sk_theta)):.2e}")
print("iterations:", model.n_iter_, "converged:", model.converged_)
print("train accuracy:", np.mean(model.predict(X) == y))
