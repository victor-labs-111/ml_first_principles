"""Linear regression on synthetic data: gradient descent vs least squares."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mlscratch.linear_model import LinearRegression, add_intercept, lstsq_solution  # noqa: E402

SEED = 0

rng = np.random.RandomState(SEED)
X = 2 * rng.rand(100, 1)
y = 4 + 3 * X.ravel() + rng.randn(100)

model = LinearRegression(lr=0.1, tol=1e-8).fit(X, y)
ref = lstsq_solution(add_intercept(X), y)

print("gradient descent:", model.theta_)
print("iterations:", model.n_iter_, "converged:", model.converged_)
print("lstsq:           ", ref)
print(f"max abs diff: {np.max(np.abs(model.theta_ - ref)):.2e}")
