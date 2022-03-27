import numpy as np
import pytest

from mlscratch.gradcheck import numerical_grad, rel_error
from mlscratch.linear_model import logistic_loss_grad, mse_loss_grad


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_mse_grad(seed):
    rng = np.random.RandomState(seed)
    X = np.c_[np.ones(20), rng.randn(20, 3)]
    y = rng.randn(20)
    theta = rng.randn(4)

    def f(t):
        return mse_loss_grad(t, X, y)[0]

    _, g = mse_loss_grad(theta, X, y)
    assert rel_error(g, numerical_grad(f, theta)) < 1e-6


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_logistic_grad(seed):
    rng = np.random.RandomState(seed)
    X = np.c_[np.ones(20), rng.randn(20, 3)]
    y = (rng.rand(20) > 0.5).astype(float)
    theta = rng.randn(4)

    def f(t):
        return logistic_loss_grad(t, X, y)[0]

    _, g = logistic_loss_grad(theta, X, y)
    assert rel_error(g, numerical_grad(f, theta)) < 1e-6
