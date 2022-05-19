import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mlscratch.linear_model import LogisticRegression  # noqa: E402

np.random.seed(1)
n = 100
X = np.vstack([np.random.randn(n, 2) + [-2, -2], np.random.randn(n, 2) + [2, 2]])
y = np.array([0] * n + [1] * n)

model = LogisticRegression(lr=0.1, n_iters=2000)
model.fit(X, y)
print("theta:", model.theta)
print("accuracy:", np.mean(model.predict(X) == y))
