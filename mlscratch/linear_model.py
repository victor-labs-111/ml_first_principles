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


class LinearRegression:
    def __init__(self, lr=0.05, n_iters=1000):
        self.lr = lr
        self.n_iters = n_iters

    def fit(self, X, y):
        X = np.c_[np.ones(len(X)), X]
        y = np.asarray(y).ravel()
        self.theta = np.zeros(X.shape[1])
        self.losses = []
        n = len(y)
        for i in range(self.n_iters):
            err = X @ self.theta - y
            self.losses.append(np.mean(err ** 2))
            grad = (2 / n) * X.T @ err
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
            z = X @ self.theta
            # p = np.clip(sigmoid(z), 1e-15, 1 - 1e-15)
            # loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
            # same thing but stable: log(1 + e^z) - y*z
            loss = np.mean(np.logaddexp(0, z) - y * z)
            self.losses.append(loss)
            grad = X.T @ (sigmoid(z) - y) / len(y)
            self.theta = self.theta - self.lr * grad
        return self

    def predict_proba(self, X):
        X = np.c_[np.ones(len(X)), X]
        return sigmoid(X @ self.theta)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)

    # def score(self, X, y):
    #     return np.mean(self.predict(X) == y)
