---
myst:
  html_meta:
    "description lang=en": "Convert normix parameters to scipy.stats: GIG, inverse Gaussian, Gamma, inverse Gamma, generalized hyperbolic (genhyperbolic), and NIG (norminvgauss), with tested formulas."
---

# Parameter conversion to SciPy

The table gives the [SciPy](https://docs.scipy.org/doc/scipy/) call for each
normix distribution in the {doc}`gallery <index>`, using classical parameters.
For the R package `ghyp`, see {doc}`ghyp_comparison`.
In the calls below, `stats` stands for `scipy.stats` and `sqrt` is the square root.
For Gamma and Inverse Gamma, `beta` is the rate of the underlying Gamma law.

For a univariate mixture with mixing variable $Y$, `sigma` is the scalar
$\Sigma>0$ in $\operatorname{Var}(X\mid Y)=Y\Sigma$. For the generalized
hyperbolic (GH) rows, set `A = a + gamma**2 / sigma`, where `a` and `b` are
the positive GIG parameters. SciPy's GH and NIG classes cover only $d=1$.
For a multivariate normix mixture, `model.project(w)` gives the univariate
law of $w^\top X$ for a nonzero vector $w$, with classical parameters
$w^\top\mu$, $w^\top\gamma$, $w^\top\Sigma w$, and the same subordinator parameters.
The conversions and limits below apply to those projected parameters.

| normix distribution and classical parameters | Equivalent `scipy.stats` call |
|---|---|
| `GIG(p, a, b)` | `stats.geninvgauss(p=p, b=sqrt(a*b), scale=sqrt(b/a))` |
| `InverseGaussian(mu, lam)` | `stats.invgauss(mu=mu/lam, scale=lam)` |
| `Gamma(alpha, beta)` | `stats.gamma(a=alpha, scale=1/beta)` |
| `InverseGamma(alpha, beta)` | `stats.invgamma(a=alpha, scale=beta)` |
| `MultivariateNormal.from_classical(mu=[m], sigma=[[s2]])` | `stats.norm(loc=m, scale=sqrt(s2))` |
| `UnivariateGeneralizedHyperbolic` with `mu, gamma, sigma, p, a, b` | `stats.genhyperbolic(p=p, a=sqrt(A*b), b=gamma*sqrt(b/sigma), loc=mu, scale=sqrt(sigma*b))` |
| `UnivariateNormalInverseGaussian` with `mu, gamma, sigma, mu_ig, lam` | Set `a = lam/mu_ig**2` and `b = lam` in the GH conversion. Use `stats.norminvgauss(a=sqrt(A*b), b=gamma*sqrt(b/sigma), loc=mu, scale=sqrt(sigma*b))`. |
| `UnivariateNormalInverseGamma` with `mu, gamma, sigma, alpha, beta` | For $\gamma=0$, use the Student-t distribution `stats.t(df=2*alpha, loc=mu, scale=sqrt(beta * sigma / alpha))`. For $\gamma\ne0$, see the boundary below. |
| `StudentT` with `mu, sigma, nu` | `stats.multivariate_t(loc=mu, shape=sigma, df=nu)` |
| `UnivariateStudentT` with `mu, sigma, nu` | `stats.t(df=nu, loc=mu, scale=sqrt(sigma))` |
| `UnivariateVarianceGamma` with `mu, gamma, sigma, alpha, beta` | SciPy has no variance-gamma class. |

Since SciPy 1.15, `scipy.stats.normal_inverse_gamma` is the conjugate prior for a
normal mean and variance, a joint law of $(x,\sigma^2)$. It is a pure variance
mixture.
The normix `UnivariateNormalInverseGamma` row above is instead the marginal law of
$X$ in a GH variance-mean mixture. [SciPy normal-inverse-gamma reference](https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.stats.normal_inverse_gamma.html)

Use `genhyperbolic` for general $p$. Normal inverse Gaussian (NIG) is the
$p=-1/2$ case, and `norminvgauss` is its specialized SciPy name.

## Limits of the GH conversion

For {doc}`Normal Inverse Gamma <normal_inverse_gamma>` with $\gamma\ne0$, the GIG limit
$a\to0$ with $p=-\alpha$ and $b=2\beta$ gives $a_{\rm SciPy}=\lvert b_{\rm SciPy}\rvert>0$.
SciPy includes this boundary in the domain for $p<0$, but `genhyperbolic` is numerically
unusable there in SciPy 1.17.0. Its `logpdf`, `pdf`, and `mean` return `NaN`,
both `cdf` and `sf` return 1, `ppf(q)` for $q\in(0,1)$ raises `ValueError` or
`RuntimeError`, `ppf(0)` and `ppf(1)` return the support endpoints, and `rvs`
raises `ValueError`.
Use normix's `UnivariateNormalInverseGamma` directly to evaluate the finite, closed-form
limiting density. [SciPy 1.17 GH reference](https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.stats.genhyperbolic.html)

For {doc}`Variance Gamma <variance_gamma>`, the scale $\delta$ in the
{ref}`Barndorff-Nielsen GH parametrization <barndorffnielsen1977>` tends to
zero. SciPy uses $\delta$ as its `scale` and requires a positive value, so
`genhyperbolic` cannot represent this limit.

## Compare GH log-densities

```python
from math import sqrt

import jax
import numpy as np
from scipy import stats

jax.config.update("jax_enable_x64", True)
from normix import UnivariateGeneralizedHyperbolic

mu, gamma, sigma = 0.3, -0.7, 1.5
p, a, b = 0.8, 2.0, 0.9
gh = UnivariateGeneralizedHyperbolic.from_classical(
    mu=mu, gamma=gamma, sigma=sigma, p=p, a=a, b=b,
)
A = a + gamma**2 / sigma
ref = stats.genhyperbolic(
    p=p, a=sqrt(A*b), b=gamma*sqrt(b/sigma), loc=mu, scale=sqrt(sigma*b),
)
x = 1.2
np.testing.assert_allclose(gh.log_prob(x), ref.logpdf(x), rtol=1e-10, atol=1e-10)
```
