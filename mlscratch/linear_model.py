import numpy as np


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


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
        eps = 1e-15
        for i in range(self.n_iters):
            p = sigmoid(X @ self.theta)
            p = np.clip(p, eps, 1 - eps)
            loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
            self.losses.append(loss)
            grad = X.T @ (p - y) / len(y)
            self.theta = self.theta - self.lr * grad
        return self

    def predict_proba(self, X):
        X = np.c_[np.ones(len(X)), X]
        return sigmoid(X @ self.theta)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)

    # def score(self, X, y):
    #     return np.mean(self.predict(X) == y)
