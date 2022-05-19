import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mlscratch.linear_model import LinearRegression  # noqa: E402

np.random.seed(0)
X = 2 * np.random.rand(100, 1)
y = 4 + 3 * X + np.random.randn(100, 1)

model = LinearRegression(lr=0.1, n_iters=1000)
model.fit(X, y)
print("theta:", model.theta)  # should be close to [4, 3]

# normal equation to compare
Xb = np.c_[np.ones(len(X)), X]
print("normal eq:", np.linalg.inv(Xb.T @ Xb) @ Xb.T @ y.ravel())
