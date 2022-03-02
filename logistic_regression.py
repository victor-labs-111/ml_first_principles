import numpy as np


def sigmoid(z):
    # return 1 / (1 + np.exp(-z))
    z = np.clip(z, -500, 500)  # exp overflows for very negative z
    return 1 / (1 + np.exp(-z))


# two blobs, class 0 around (-2, -2) and class 1 around (2, 2)
np.random.seed(1)
n = 100
X0 = np.random.randn(n, 2) + np.array([-2, -2])
X1 = np.random.randn(n, 2) + np.array([2, 2])
X = np.vstack([X0, X1])
# X = X * 50  # this is what gave the overflow warning
y = np.array([0] * n + [1] * n)

Xb = np.c_[np.ones(len(X)), X]
theta = np.zeros(3)
lr = 0.1

for i in range(2000):
    p = sigmoid(Xb @ theta)
    # print(p[:5])
    eps = 1e-15
    p_clip = np.clip(p, eps, 1 - eps)  # log(0) = -inf otherwise
    loss = -np.mean(y * np.log(p_clip) + (1 - y) * np.log(1 - p_clip))
    grad = Xb.T @ (p - y) / len(y)
    theta -= lr * grad
    if i % 200 == 0:
        print(i, loss)

print(theta)


def predict(X, theta):
    return (sigmoid(X @ theta) >= 0.5).astype(int)


acc = np.mean(predict(Xb, theta) == y)
print("accuracy:", acc)
