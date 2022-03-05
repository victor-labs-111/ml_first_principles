import numpy as np

# check my gradient formula for linear regression against finite differences


def loss(theta, X, y):
    return np.mean((X @ theta - y) ** 2)


def grad(theta, X, y):
    n = len(y)
    return (2 / n) * X.T @ (X @ theta - y)


np.random.seed(42)
X = np.c_[np.ones(10), np.random.randn(10, 2)]
y = np.random.randn(10)
theta = np.random.randn(3)

h = 1e-5
num_grad = np.zeros(3)
for i in range(3):
    t = theta.copy()
    t[i] += h
    num_grad[i] = (loss(t, X, y) - loss(theta, X, y)) / h

print("analytic:", grad(theta, X, y))
print("numeric: ", num_grad)
print("max diff:", np.max(np.abs(grad(theta, X, y) - num_grad)))
# diff is around 1e-5, is that ok??
