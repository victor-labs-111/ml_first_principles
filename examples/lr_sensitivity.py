import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mlscratch.linear_model import LinearRegression  # noqa: E402

# how does the learning rate change convergence?
np.random.seed(0)
X = np.random.randn(200, 2)
y = X @ np.array([2.0, -1.0]) + 0.5 + 0.1 * np.random.randn(200)

for lr in [0.001, 0.01, 0.1, 0.5, 1.0, 1.5]:
    model = LinearRegression(lr=lr, n_iters=500).fit(X, y)
    print(lr, model.losses[-1])

# TODO: predict which ones diverge from the eigenvalues, plot the curves
