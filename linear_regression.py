import numpy as np
import matplotlib.pyplot as plt

# simple linear regression y = w*x + b trained with gradient descent
# following the andrew ng lectures

np.random.seed(0)
X = 2 * np.random.rand(100, 1)
y = 4 + 3 * X + np.random.randn(100, 1)

# plt.scatter(X, y)
# plt.show()

w = 0
b = 0
lr = 0.1
epochs = 1000
n = len(X)

for i in range(epochs):
    y_pred = w * X + b
    loss = np.mean((y - y_pred) ** 2)
    # gradiant of the loss wrt w and b
    dw = (-2 / n) * np.sum(X * (y - y_pred))
    db = (-2 / n) * np.sum(y - y_pred)
    # print(dw, db)
    w = w - lr * dw
    b = b - lr * db
    if i % 100 == 0:
        print("epoch", i, "loss", loss)

print("w =", w, "b =", b)
# should be close to 3 and 4
