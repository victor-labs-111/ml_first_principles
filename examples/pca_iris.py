import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mlscratch.pca import PCA

X, y = load_iris(return_X_y=True)

pca = PCA(n_components=2).fit(X)
Z = pca.transform(X)
print("explained variance:", pca.explained_variance)

plt.scatter(Z[:, 0], Z[:, 1], c=y)
plt.xlabel("pc1")
plt.ylabel("pc2")
plt.show()
# plt.savefig("pca_iris.png")
