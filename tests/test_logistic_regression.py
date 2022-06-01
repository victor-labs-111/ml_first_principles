import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression as SkLogReg

from mlscratch.gradcheck import numerical_grad, rel_error
from mlscratch.linear_model import LogisticRegression, add_intercept, logistic_loss_grad, sigmoid


def make_overlapping_blobs(seed=0, n=100):
    rng = np.random.RandomState(seed)
    X = np.r_[rng.randn(n, 2) + [-1, -1], rng.randn(n, 2) + [1, 1]]
    y = np.r_[np.zeros(n), np.ones(n)]
    return X, y


def test_sigmoid_extreme():
    z = np.array([-1000.0, -50.0, 0.0, 50.0, 1000.0])
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        s = sigmoid(z)  # would raise if anything overflowed
    assert np.all(np.isfinite(s))
    assert s[0] == 0.0 and s[2] == 0.5 and s[-1] == 1.0


def test_loss_extreme_logits():
    X = np.array([[1.0, 1.0], [1.0, -1.0]])
    y = np.array([1.0, 1.0])
    theta = np.array([0.0, 1000.0])  # z = +1000 (right) and -1000 (very wrong)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        loss, grad = logistic_loss_grad(theta, X, y)
    # first point costs ~0, second ~1000, so the mean is ~500 (not inf / nan)
    assert np.isclose(loss, 500.0)
    assert np.all(np.isfinite(grad))


def test_grad_at_large_logits():
    X, y = make_overlapping_blobs(seed=1, n=20)
    Xb = add_intercept(X)
    theta = np.array([0.5, 150.0, -120.0])  # |z| in the hundreds

    def f(t):
        return logistic_loss_grad(t, Xb, y)[0]

    _, g = logistic_loss_grad(theta, Xb, y)
    assert rel_error(g, numerical_grad(f, theta)) < 1e-6


def test_matches_sklearn_no_penalty():
    X, y = make_overlapping_blobs()
    ours = LogisticRegression(lr=1.0, max_iter=20000, tol=1e-9).fit(X, y)
    # default lbfgs stopped after 9 iterations and was off in the 4th decimal,
    # newton-cg gets the actual optimum
    sk = SkLogReg(penalty="none", solver="newton-cg", tol=1e-8).fit(X, y)
    assert ours.converged_
    assert np.allclose(ours.theta_, np.r_[sk.intercept_, sk.coef_.ravel()], atol=1e-5)


def test_matches_sklearn_l2():
    X, y = make_overlapping_blobs(seed=3)
    l2 = 0.1
    ours = LogisticRegression(lr=1.0, max_iter=20000, tol=1e-9, l2=l2).fit(X, y)
    # sklearn minimizes 1/2 ||w||^2 + C sum(loss), mine is 1/n sum(loss) + l2/2 ||w||^2
    # -> same minimizer when C = 1 / (n * l2)
    sk = SkLogReg(C=1 / (len(y) * l2), solver="newton-cg", tol=1e-8).fit(X, y)
    assert ours.converged_
    assert np.allclose(ours.theta_, np.r_[sk.intercept_, sk.coef_.ravel()], atol=1e-5)


def test_separable_needs_l2():
    # perfectly separable -> without a penalty the weights just keep growing
    X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array([0.0, 0.0, 1.0, 1.0])
    plain = LogisticRegression(lr=1.0, max_iter=2000).fit(X, y)
    reg = LogisticRegression(lr=1.0, max_iter=2000, l2=0.1).fit(X, y)
    assert not plain.converged_
    assert reg.converged_
    assert abs(reg.theta_[1]) < abs(plain.theta_[1])


def test_bad_labels():
    with pytest.raises(ValueError):
        LogisticRegression().fit(np.zeros((3, 1)), np.array([0, 1, 2]))
