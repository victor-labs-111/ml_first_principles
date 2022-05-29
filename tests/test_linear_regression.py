import numpy as np
import pytest

from mlscratch.linear_model import LinearRegression, add_intercept, lstsq_solution


def test_y_equals_2x_plus_1():
    # x = 0, 1, 2 and y = 2x + 1 exactly -> intercept 1, slope 2
    X = np.array([[0.0], [1.0], [2.0]])
    y = 2 * X.ravel() + 1
    model = LinearRegression(lr=0.1, max_iter=10000, tol=1e-10).fit(X, y)
    assert model.converged_
    assert np.allclose(model.theta_, [1.0, 2.0], atol=1e-6)
    assert np.allclose(lstsq_solution(add_intercept(X), y), [1.0, 2.0])


def test_matches_lstsq_random():
    rng = np.random.RandomState(0)
    X = rng.randn(200, 3)
    y = X @ np.array([1.5, -2.0, 0.5]) + 3.0 + 0.1 * rng.randn(200)
    model = LinearRegression(lr=0.1, tol=1e-10).fit(X, y)
    ref = lstsq_solution(add_intercept(X), y)
    assert model.converged_
    assert np.allclose(model.theta_, ref, atol=1e-6)


def test_constant_column():
    # a constant column is collinear with the intercept so theta isnt unique,
    # but the predictions should still match least squares
    rng = np.random.RandomState(1)
    X = np.c_[rng.randn(50, 2), np.full(50, 3.0)]
    y = X[:, 0] - X[:, 1] + 0.5 + 0.1 * rng.randn(50)
    model = LinearRegression(lr=0.05, tol=1e-10, max_iter=50000).fit(X, y)
    ref = lstsq_solution(add_intercept(X), y)
    assert model.converged_
    assert np.allclose(model.predict(X), add_intercept(X) @ ref, atol=1e-6)


def test_diverges_with_huge_lr():
    rng = np.random.RandomState(2)
    X = 10 * rng.randn(30, 2)
    y = rng.randn(30)
    with np.errstate(over="ignore", invalid="ignore"):
        model = LinearRegression(lr=1.0, max_iter=1000).fit(X, y)
    assert not model.converged_
    assert model.n_iter_ < 1000  # stopped early instead of running on nan


def test_shape_mismatch():
    with pytest.raises(ValueError):
        LinearRegression().fit(np.zeros((5, 2)), np.zeros(4))
