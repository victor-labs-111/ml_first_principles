import numpy as np

from mlscratch.linear_model import LinearRegression, add_intercept, lstsq_solution


def test_matches_lstsq_random():
    rng = np.random.RandomState(0)
    X = rng.randn(200, 3)
    y = X @ np.array([1.5, -2.0, 0.5]) + 3.0 + 0.1 * rng.randn(200)
    model = LinearRegression(lr=0.1, tol=1e-10).fit(X, y)
    ref = lstsq_solution(add_intercept(X), y)
    assert model.converged_
    assert np.allclose(model.theta_, ref, atol=1e-6)
