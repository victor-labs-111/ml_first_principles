# PCA notes

goal: find the directions with the most variance. center the data first ($X_c = X - \bar x$).

## eig version (first try)
covariance $C = X_c^T X_c / (n - 1)$, eigenvectors of C = principal directions,
eigenvalues = variance along them.
problem: `np.linalg.eig` is for general matrices, sometimes gave complex output (imag part 0)
and the eigenvalues arent sorted. (`np.linalg.eigh` is the one for symmetric matrices, found
that out later)

## svd version
$X_c = U S V^T$, then $C = V \frac{S^2}{n-1} V^T$, so
- rows of $V^T$ are the principal directions
- $S_i^2 / (n - 1)$ is the variance along direction i (already sorted, all >= 0)
- projection: $Z = X_c V_k$ (= $U_k S_k$)

no need to form $X^TX$ at all, which is better numerically.

## sign problem
singular vectors are only defined up to sign ($v$ and $-v$ both work), so comparing with
sklearn directly failed. sklearn flips signs with `svd_flip`. in the tests i either flip
the signs to match or compare the projection matrix $V_k^T V_k$, which doesnt care about signs.

## reconstruction
$\hat X = Z V_k + \bar x$. error $\|X - \hat X\|_F^2 = \sum_{i > k} S_i^2 = (n-1)\sum_{i>k}\lambda_i$
(sum of the eigenvalues that got dropped). checked against `np.linalg.eigh` of `np.cov(X)`.
