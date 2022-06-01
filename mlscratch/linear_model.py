"""Linear and logistic regression trained with full batch gradient descent.

Loss scaling (written down here because I kept mixing it up):
  squared error:  L(theta) = 1/(2n) ||X theta - y||^2
                  grad     = 1/n X^T (X theta - y)
  logistic:       L(theta) = 1/n sum_i [log(1 + e^z_i) - y_i z_i] + l2/2 ||w||^2
                  grad     = 1/n X^T (sigmoid(z) - y) + l2 w
                  with z = X theta and w = theta without the intercept (not penalized)

X inside the loss functions always includes the column of ones (see add_intercept).

Stopping rule: stop as soon as max_j |grad_j| < tol, otherwise after max_iter steps.
LinearRegression also stops if the loss becomes inf/nan (lr too big), converged_ is
False in that case.
"""
import numpy as np


def add_intercept(X):
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    return np.c_[np.ones(X.shape[0]), X]


def sigmoid(z):
    """sigmoid that can't overflow: for z < 0 it uses e^z / (1 + e^z) instead,
    so exp only ever gets a negative argument."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def mse_loss_grad(theta, X, y):
    n = X.shape[0]
    r = X @ theta - y
    loss = 0.5 * np.mean(r ** 2)
    grad = X.T @ r / n
    return loss, grad


def logistic_loss_grad(theta, X, y, l2=0.0):
    n = X.shape[0]
    z = X @ theta
    # log(1 + e^z) - y z is the cross entropy rewritten (see notes), and
    # logaddexp(0, z) computes log(1 + e^z) without overflowing for big z
    loss = np.mean(np.logaddexp(0.0, z) - y * z)
    grad = X.T @ (sigmoid(z) - y) / n
    if l2 > 0:
        w = theta.copy()
        w[0] = 0.0  # dont penalize the intercept
        loss = loss + 0.5 * l2 * (w @ w)
        grad = grad + l2 * w
    return loss, grad


def lstsq_solution(X, y):
    """Reference least squares solution to compare gradient descent against.

    np.linalg.lstsq is SVD based so it also works when X is rank deficient. Better than
    inv(X^T X) X^T y which squares the condition number (what I did in february).
    """
    theta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return theta


class LinearRegression:
    def __init__(self, lr=0.1, max_iter=10000, tol=1e-8):
        self.lr = lr
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y):
        Xb = add_intercept(X)
        y = np.asarray(y, dtype=float).ravel()
        if Xb.shape[0] != y.shape[0]:
            raise ValueError(f"X has {Xb.shape[0]} rows but y has {y.shape[0]}")
        theta = np.zeros(Xb.shape[1])
        self.losses_ = []
        self.converged_ = False
        for i in range(self.max_iter):
            loss, grad = mse_loss_grad(theta, Xb, y)
            self.losses_.append(loss)
            if not np.isfinite(loss):
                break  # diverged
            if np.max(np.abs(grad)) < self.tol:
                self.converged_ = True
                break
            theta = theta - self.lr * grad
        self.n_iter_ = i + 1
        self.theta_ = theta
        return self

    def predict(self, X):
        return add_intercept(X) @ self.theta_


class LogisticRegression:
    def __init__(self, lr=0.5, max_iter=10000, tol=1e-8, l2=0.0):
        self.lr = lr
        self.max_iter = max_iter
        self.tol = tol
        self.l2 = l2

    def fit(self, X, y):
        Xb = add_intercept(X)
        y = np.asarray(y, dtype=float).ravel()
        if Xb.shape[0] != y.shape[0]:
            raise ValueError(f"X has {Xb.shape[0]} rows but y has {y.shape[0]}")
        if not np.all((y == 0) | (y == 1)):
            raise ValueError("y should only contain 0 and 1")
        theta = np.zeros(Xb.shape[1])
        self.losses_ = []
        self.converged_ = False
        for i in range(self.max_iter):
            loss, grad = logistic_loss_grad(theta, Xb, y, self.l2)
            self.losses_.append(loss)
            if np.max(np.abs(grad)) < self.tol:
                self.converged_ = True
                break
            theta = theta - self.lr * grad
        self.n_iter_ = i + 1
        self.theta_ = theta
        return self

    def predict_proba(self, X):
        return sigmoid(add_intercept(X) @ self.theta_)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)
