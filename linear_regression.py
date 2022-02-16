import numpy as np
import matplotlib.pyplot as plt

# linear regression with gradient descent, vectorized
# theta = [b, w1, w2] and X gets a column of ones for the bias

np.random.seed(0)
n = 100
X = 2 * np.random.rand(n, 2)
X[:, 1] = X[:, 1] * 10  # second feature on a bigger scale
true_theta = np.array([[4], [3], [-0.5]])

Xb = np.c_[np.ones((n, 1)), X]
y = Xb @ true_theta + np.random.randn(n, 1)

theta = np.zeros((3, 1))
losses = []
lr = 0.005  # 0.1 and 0.01 both diverge, feature 2 is ~10x bigger than feature 1
epochs = 5000

# old loop version
# w = 0
# b = 0
# for i in range(epochs):
#     y_pred = w * X + b
#     dw = (-2 / n) * np.sum(X * (y - y_pred))
#     db = (-2 / n) * np.sum(y - y_pred)
#     w = w - lr * dw
#     b = b - lr * db

for i in range(epochs):
    y_pred = Xb @ theta
    loss = np.mean((y_pred - y) ** 2)
    losses.append(loss)
    grad = (2 / n) * Xb.T @ (y_pred - y)
    theta = theta - lr * grad
    if i % 100 == 0:
        print("epoch", i, "loss", loss)

print(theta.ravel())

# normal equation
theta_best = np.linalg.inv(Xb.T @ Xb) @ Xb.T @ y
print("normal eq:", theta_best.ravel())
print("diff:", np.abs(theta - theta_best).max())

plt.plot(losses)
plt.yscale("log")
plt.xlabel("epoch")
plt.ylabel("mse")
plt.title("loss")
plt.savefig("loss.png")
plt.show()
