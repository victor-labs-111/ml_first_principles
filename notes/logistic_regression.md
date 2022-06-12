# logistic regression notes

$p = \sigma(z)$, $z = x^T\theta$, $\sigma(z) = 1 / (1 + e^{-z})$

## loss
negative log likelihood (cross entropy), averaged:

$L = -\frac{1}{n}\sum_i [y_i \log p_i + (1 - y_i)\log(1 - p_i)]$

using $\log \sigma(z) = -\log(1 + e^{-z})$ and $\log(1 - \sigma(z)) = -z - \log(1 + e^{-z})$
this simplifies to

$$L = \frac{1}{n}\sum_i [\log(1 + e^{z_i}) - y_i z_i]$$

which is nicer because `np.logaddexp(0, z)` computes $\log(1 + e^z)$ without overflow,
and there is no log(0) when p is exactly 0 or 1 (that was the -inf / nan problem in march)

## gradient
$\sigma'(z) = \sigma(z)(1 - \sigma(z))$ so $\frac{d}{dz}\log(1 + e^z) = \sigma(z)$ and

$$\nabla L = \frac{1}{n} X^T(\sigma(X\theta) - y)$$

same form as linear regression, just sigmoid(z) instead of z.

## stable sigmoid
for very negative z `np.exp(-z)` overflows. for z < 0 use $e^z / (1 + e^z)$ instead
(same value, but exp only ever gets a negative argument). clipping z to [-500, 500] also
"works" but its a hack.

## seperable data
if the classes can be seperated perfectly the loss keeps going down as $\|\theta\| \to \infty$,
so there is no minimum and gd never converges. adding $\frac{\lambda}{2}\|w\|^2$ (not on the
intercept) fixes that, the gradient gets $+\lambda w$.

sklearn uses $\frac{1}{2}\|w\|^2 + C\sum_i \ell_i$, so to compare: $C = 1/(n\lambda)$

## learning rate
the hessian is $\frac{1}{n}X^T S X$ with $S = diag(p(1-p))$ and $p(1-p) \le 1/4$, so
lr < 8 / lambda_max(X^T X / n) is always safe (= 2 / (lambda_max / 4)).
