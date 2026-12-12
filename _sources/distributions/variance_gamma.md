---
file_format: mystnb
kernelspec:
  display_name: Python 3
  name: python3
mystnb:
  execution_mode: cache
  execution_timeout: 240
myst:
  html_meta:
    "description lang=en": "Variance-gamma (variance gamma) distribution in Python and JAX: density, sampling, moments, and EM fitting with normix."
---

# Variance-gamma distribution in Python / JAX

The **Variance Gamma** (`VarianceGamma`) distribution is the normal
variance-mean mixture

$$
X \mid Y \sim \mathcal{N}(\mu + \gamma Y,\; \Sigma Y), \qquad
Y \sim \mathrm{Gamma}(\alpha, \beta),
$$

with a {doc}`Gamma <gamma>` subordinator — equivalently the
{doc}`GIG <gig>` limit $p = \alpha,\; a = 2\beta,\; b \to 0$. It has lighter
tails than the other mixtures and no continuous component at the origin, making
it a natural first choice for mildly heavy-tailed, possibly skewed data.

## Density gallery

The skewness vector $\gamma$ tilts the density; at $\gamma = 0$ it is symmetric
about $\mu$. Below is the one-dimensional marginal.

```{code-cell} python
:tags: [hide-input]
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt

from normix import UnivariateVarianceGamma
from normix.utils.plotting import set_theme

set_theme()
np.set_printoptions(precision=5, suppress=True)

x = jnp.linspace(-6.0, 6.0, 400)
fig, ax = plt.subplots()
for g in [-1.5, 0.0, 1.5]:
    vg = UnivariateVarianceGamma.from_classical(
        mu=0.0, gamma=g, sigma=1.0, alpha=1.5, beta=1.0)
    ax.plot(np.asarray(x), np.asarray(jax.vmap(vg.pdf)(x)), label=rf"$\gamma$ = {g:g}")
ax.set_xlabel("x"); ax.set_ylabel("density")
ax.set_title(r"VarianceGamma marginals ($\mu$=0, $\sigma$=1, $\alpha$=1.5, $\beta$=1)")
ax.legend()
plt.show()
```

## Parametrizations

Built from the shared location/shape block and the Gamma subordinator:

| Symbol | Attribute | Meaning |
|---|---|---|
| $\mu$ | `mu` | location $(d,)$ |
| $\gamma$ | `gamma` | skewness $(d,)$ |
| $\Sigma = L_\Sigma L_\Sigma^\top$ | `L_Sigma` | dispersion Cholesky $(d, d)$ |
| $\alpha$ | `alpha` | Gamma shape |
| $\beta$ | `beta` | Gamma rate |

The marginal $f(x)$ is not itself an exponential family, but the joint
$(X, Y)$ is. Its natural parameters are stated in {doc}`../theory/gh`.
The EM updates are stated in {doc}`../theory/em_algorithm`.

## Quick usage

`vg.rvs` returns observations $X$. `vg.joint.rvs` returns both $X$ and the mixing variables $Y$.

Raw $(\gamma, \Sigma, \beta)$ are identified only up to the scale gauge
$Y \mapsto cY$ (see {doc}`../theory/em_algorithm`); compare the invariants
$\mu$, $\gamma E[Y]$, and $E[Y]\,\Sigma$ instead.

```{code-cell} python
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from normix import VarianceGamma

vg = VarianceGamma.from_classical(
    mu=jnp.zeros(2), gamma=jnp.array([0.3, -0.4]),
    sigma=jnp.array([[1.0, 0.3], [0.3, 1.0]]), alpha=1.5, beta=1.5)
X = vg.rvs(256, seed=0)
result = VarianceGamma.default_init(X).fit(X)
assert bool(result.converged) and not bool(result.solver_failed) and not bool(result.diverged)

fit = result.model
ey = fit.subordinator().mean()
print("Location and mean shift", fit.mu, ey * fit.gamma)
print("Mean conditional covariance", ey * fit.sigma())
print("Mean and covariance", fit.mean(), fit.cov())
print("Log-density", fit.log_prob(X[0]))
```

The $d = 1$ sibling {py:class}`~normix.distributions.variance_gamma.UnivariateVarianceGamma`
adds a scipy-style `cdf` / `ppf`; the high-dimensional
{doc}`FactorVarianceGamma <factor_variants>` swaps $\Sigma$ for a factor model.

## See also

- API: {py:class}`~normix.distributions.variance_gamma.VarianceGamma`
- Theory: {doc}`../theory/gh`
- Tutorial: {doc}`../tutorials/distributions/04_normal_mixtures`
