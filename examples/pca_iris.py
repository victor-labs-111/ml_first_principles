"""PCA on iris (the copy of the UCI data that ships with scikit-learn 1.0.1)."""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mlscratch.pca import PCA  # noqa: E402

iris = load_iris()
X, y = iris.data, iris.target

pca = PCA(n_components=2).fit(X)
Z = pca.transform(X)
print("explained variance:      ", np.round(pca.explained_variance_, 4))
print("explained variance ratio:", np.round(pca.explained_variance_ratio_, 4))

for k, name in enumerate(iris.target_names):
    plt.scatter(Z[y == k, 0], Z[y == k, 1], label=name, s=15)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.legend()
plt.title("iris, first 2 principal components")
os.makedirs("figures", exist_ok=True)
plt.savefig("figures/pca_iris.png", dpi=120)
