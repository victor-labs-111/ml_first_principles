# linear regression notes

model: $\hat y = X\theta$ where X has a column of ones for the bias (so theta[0] is the intercept)

## loss
MSE: $L(\theta) = \frac{1}{n}\sum_i (x_i^T\theta - y_i)^2 = \frac{1}{n}\|X\theta - y\|^2$

## gradient
let $r = X\theta - y$, then $L = \frac{1}{n} r^T r$

$dL = \frac{2}{n} r^T dr$ and $dr = X\,d\theta$

so $dL = \frac{2}{n} r^T X\,d\theta$ which means

$$\nabla L = \frac{2}{n} X^T (X\theta - y)$$

(matches what i had in the loop version: dw = -2/n sum(x (y - y_pred)))

setting the gradient to 0 gives the normal equation $X^TX\theta = X^Ty$

## why gd blew up with the second feature
the hessian is $H = \frac{2}{n}X^TX$ (constant). gd converges only if
lr < 2 / (largest eigenvalue of H). feature 2 was ~10x bigger so the largest
eigenvalue is ~100x bigger -> needed a much smaller lr.

but with a small lr the directions with small eigenvalues barely move, thats why
gd was still a bit off from the normal equation after 5000 epochs.
-> should standardize the features (mean 0 std 1) first

TODO: check this properly, i only half understand the eigenvalue argument
