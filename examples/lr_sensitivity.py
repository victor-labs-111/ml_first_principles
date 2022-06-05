"""How the learning rate changes gradient descent for linear regression.

Prediction before running it: with L = 1/(2n) ||X theta - y||^2 the hessian is
H = X^T X / n (X with the intercept column). GD converges iff lr < 2 / lambda_max(H),
and the slowest direction only shrinks by |1 - lr * lambda_min| per step.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mlscratch.linear_model import LinearRegression, add_intercept  # noqa: E402

SEED = 0

rng = np.random.RandomState(SEED)
X = rng.randn(200, 2) * [1.0, 3.0]
y = X @ np.array([2.0, -1.0]) + 0.5 + 0.1 * rng.randn(200)

Xb = add_intercept(X)
eig = np.linalg.eigvalsh(Xb.T @ Xb / len(y))
lr_max = 2 / eig[-1]
print("eigenvalues of H:", np.round(eig, 3))
print(f"predicted: converges for lr < {lr_max:.4f}")
print()
print(f"{'lr':>8} {'predicted':>10} {'iters':>6} {'converged':>10} {'final loss':>12}")
for lr in [0.01, 0.05, 0.1, 0.2, 0.9 * lr_max, 1.1 * lr_max]:
    with np.errstate(over="ignore", invalid="ignore"):
        m = LinearRegression(lr=lr, max_iter=5000, tol=1e-8).fit(X, y)
    pred = "diverge" if lr > lr_max else "converge"
    print(f"{lr:8.4f} {pred:>10} {m.n_iter_:6d} {str(m.converged_):>10} {m.losses_[-1]:12.4g}")
