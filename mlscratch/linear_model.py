import numpy as np


def sigmoid(z):
    # z = np.clip(z, -500, 500)
    # return 1 / (1 + np.exp(-z))
    # ^ clipping still gave overflow warnings + log(0) problems, this version only ever
    # calls exp on negative numbers so it can't overflow
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1 / (1 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1 + ez)
    return out


def mse_loss_grad(theta, X, y):
    # X already has the column of ones
    n = len(y)
    err = X @ theta - y
    loss = np.mean(err ** 2)
    grad = (2 / n) * X.T @ err
    return loss, grad


def logistic_loss_grad(theta, X, y):
    z = X @ theta
    # log(1 + e^z) - y*z is the cross entropy rewritten, logaddexp doesnt overflow
    loss = np.mean(np.logaddexp(0, z) - y * z)
    grad = X.T @ (sigmoid(z) - y) / len(y)
    return loss, grad


class LinearRegression:
    def __init__(self, lr=0.05, n_iters=1000):
        self.lr = lr
        self.n_iters = n_iters

    def fit(self, X, y):
        X = np.c_[np.ones(len(X)), X]
        y = np.asarray(y).ravel()
        self.theta = np.zeros(X.shape[1])
        self.losses = []
        for i in range(self.n_iters):
            loss, grad = mse_loss_grad(self.theta, X, y)
            self.losses.append(loss)
            self.theta = self.theta - self.lr * grad
        return self

    def predict(self, X):
        X = np.c_[np.ones(len(X)), X]
        return X @ self.theta


class LogisticRegression:
    def __init__(self, lr=0.1, n_iters=2000):
        self.lr = lr
        self.n_iters = n_iters

    def fit(self, X, y):
        X = np.c_[np.ones(len(X)), X]
        y = np.asarray(y).ravel()
        self.theta = np.zeros(X.shape[1])
        self.losses = []
        for i in range(self.n_iters):
            loss, grad = logistic_loss_grad(self.theta, X, y)
            self.losses.append(loss)
            self.theta = self.theta - self.lr * grad
        return self

    def predict_proba(self, X):
        X = np.c_[np.ones(len(X)), X]
        return sigmoid(X @ self.theta)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)

    # def score(self, X, y):
    #     return np.mean(self.predict(X) == y)
