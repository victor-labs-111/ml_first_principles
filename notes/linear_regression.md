# linear regression notes

model: $\hat y = X\theta$ where X has a column of ones for the bias (so theta[0] is the intercept)

## loss
since may i use the 1/(2n) scaling (the 1/2 cancels the 2 from the derivative):

$L(\theta) = \frac{1}{2n}\|X\theta - y\|^2$

(before it was $\frac{1}{n}\|X\theta - y\|^2$, same minimum, but the gradient was 2x bigger,
so the "same" lr was effectively 2x bigger before)

## gradient
let $r = X\theta - y$, then $L = \frac{1}{2n} r^T r$

$dL = \frac{1}{n} r^T dr$ and $dr = X\,d\theta$, so $dL = \frac{1}{n} r^T X\,d\theta$ and

$$\nabla L = \frac{1}{n} X^T (X\theta - y)$$

checked numerically with centred differences in `tests/test_gradients.py`.

setting the gradient to 0 gives the normal equation $X^TX\theta = X^Ty$. for the reference
solution i use `np.linalg.lstsq` now instead of `inv(X.T @ X) @ X.T @ y`: inverting
$X^TX$ squares the condition number and breaks when columns are collinear.

## learning rate
the hessian is $H = \frac{1}{n}X^TX$ (constant). on a quadratic gd converges iff
lr < 2 / lambda_max(H), and the error along eigenvector i shrinks by $|1 - lr \cdot \lambda_i|$
every step. so:
- one feature on a much bigger scale -> huge lambda_max -> need a tiny lr
- tiny lr -> directions with small lambda barely move (why gd was still off from the normal
  equation in february)
- fix: standardize the features

`examples/lr_sensitivity.py` predicts the threshold from the eigenvalues before running gd,
and it matches (just below converges, just above blows up).

## stopping rule
stop when $\max_j |\partial L / \partial \theta_j| <$ tol (default 1e-8) or after max_iter steps.
