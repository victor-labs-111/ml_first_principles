import numpy as np
import pytest

from mlscratch.gradcheck import numerical_grad, rel_error
from mlscratch.linear_model import logistic_loss_grad, mse_loss_grad

# tiny fixed problem (first column = intercept), checked before trusting any fit
X_TINY = np.array([
    [1.0, 0.5, -1.0],
    [1.0, -2.0, 0.3],
    [1.0, 1.5, 2.0],
    [1.0, 0.0, -0.7],
])
Y_REG = np.array([1.0, -0.5, 2.0, 0.3])
Y_CLS = np.array([1.0, 0.0, 1.0, 0.0])
THETA_TINY = np.array([0.1, -0.2, 0.3])

# both losses are smooth everywhere (no kinks), so centred differences are ok at any theta.
# with h = 1e-6 the truncation error is ~1e-12 and the rounding error ~1e-10
TOL = 1e-6


def test_mse_grad_tiny():
    def f(t):
        return mse_loss_grad(t, X_TINY, Y_REG)[0]

    _, g = mse_loss_grad(THETA_TINY, X_TINY, Y_REG)
    assert rel_error(g, numerical_grad(f, THETA_TINY)) < TOL


def test_logistic_grad_tiny():
    def f(t):
        return logistic_loss_grad(t, X_TINY, Y_CLS)[0]

    _, g = logistic_loss_grad(THETA_TINY, X_TINY, Y_CLS)
    assert rel_error(g, numerical_grad(f, THETA_TINY)) < TOL


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_mse_grad(seed):
    rng = np.random.RandomState(seed)
    X = np.c_[np.ones(20), rng.randn(20, 3)]
    y = rng.randn(20)
    theta = rng.randn(4)

    def f(t):
        return mse_loss_grad(t, X, y)[0]

    _, g = mse_loss_grad(theta, X, y)
    assert rel_error(g, numerical_grad(f, theta)) < TOL


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("l2", [0.0, 0.1])
def test_logistic_grad(seed, l2):
    rng = np.random.RandomState(seed)
    X = np.c_[np.ones(20), rng.randn(20, 3)]
    y = (rng.rand(20) > 0.5).astype(float)
    theta = rng.randn(4)

    def f(t):
        return logistic_loss_grad(t, X, y, l2)[0]

    _, g = logistic_loss_grad(theta, X, y, l2)
    assert rel_error(g, numerical_grad(f, theta)) < TOL
