---
file_format: mystnb
kernelspec:
  display_name: Python 3
  name: python3
mystnb:
  execution_mode: cache
  execution_timeout: 240
---

# Normal Inverse Gamma distribution in JAX

The **Normal-Inverse Gamma** distribution is the normal variance-mean mixture

$$
X \mid Y \sim \mathcal{N}(\mu + \gamma Y,\; \Sigma Y), \qquad
Y \sim \mathrm{InvGamma}(\alpha, \beta),
$$

with an {doc}`InverseGamma <inverse_gamma>` subordinator — equivalently the
{doc}`GIG <gig>` limit $a \to 0,\; p = -\alpha,\; b = 2\beta$. The polynomial
right tail of the mixing law gives the marginal genuinely heavy (power-law)
tails, heavier than the {doc}`VarianceGamma <variance_gamma>`.

## Density gallery

As with every mixture, $\gamma$ controls skewness about $\mu$.

```{code-cell} python
:tags: [hide-input]
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt

from normix import UnivariateNormalInverseGamma
from normix.utils.plotting import set_theme

set_theme()
np.set_printoptions(precision=5, suppress=True)

x = jnp.linspace(-6.0, 6.0, 400)
fig, ax = plt.subplots()
for g in [-1.5, 0.0, 1.5]:
    ninvg = UnivariateNormalInverseGamma.from_classical(
        mu=0.0, gamma=g, sigma=1.0, alpha=3.0, beta=2.0)
    ax.plot(np.asarray(x), np.asarray(jax.vmap(ninvg.pdf)(x)), label=rf"$\gamma$ = {g:g}")
ax.set_xlabel("x"); ax.set_ylabel("density")
ax.set_title(r"NormalInverseGamma marginals ($\mu$=0, $\sigma$=1, $\alpha$=3, $\beta$=2)")
ax.legend()
plt.show()
```

## Parametrizations

Built from the shared location/shape block and the InverseGamma subordinator:

| Symbol | Attribute | Meaning |
|---|---|---|
| $\mu$ | `mu` | location $(d,)$ |
| $\gamma$ | `gamma` | skewness $(d,)$ |
| $\Sigma = L_\Sigma L_\Sigma^\top$ | `L_Sigma` | dispersion Cholesky $(d, d)$ |
| $\alpha$ | `alpha` | InverseGamma shape |
| $\beta$ | `beta` | InverseGamma rate |

The marginal is not an exponential family, but the joint $(X, Y)$ is.
Its natural parameters are stated in {doc}`../theory/gh`. The EM
updates are stated in {doc}`../theory/em_algorithm`.

## Quick usage

Raw $(\gamma, \Sigma, \beta)$ are identified only up to the scale gauge
$Y \mapsto cY$ (see {doc}`../theory/em_algorithm`); compare the invariants
$\mu$, $\gamma E[Y]$, and $E[Y]\,\Sigma$ instead.

```{code-cell} python
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from normix import NormalInverseGamma

ninvg = NormalInverseGamma.from_classical(
    mu=jnp.zeros(2), gamma=jnp.array([0.3, -0.4]),
    sigma=jnp.array([[1.0, 0.3], [0.3, 1.0]]), alpha=3.0, beta=2.0)
X = ninvg.rvs(256, seed=0)
result = NormalInverseGamma.default_init(X).fit(X)
assert bool(result.converged) and not bool(result.solver_failed) and not bool(result.diverged)

fit = result.model
ey = fit.subordinator().mean()
print("Location and mean shift", fit.mu, ey * fit.gamma)
print("Mean conditional covariance", ey * fit.sigma())
print("Mean and covariance", fit.mean(), fit.cov())
print("Log-density", fit.log_prob(X[0]))
```

The $d = 1$ sibling {py:class}`~normix.distributions.normal_inverse_gamma.UnivariateNormalInverseGamma`
adds `cdf` / `ppf`; the {doc}`FactorNormalInverseGamma <factor_variants>` scales
to high dimensions.

## See also

- API: {py:class}`~normix.distributions.normal_inverse_gamma.NormalInverseGamma`
- Theory: {doc}`../theory/gh`
- Tutorial: {doc}`../tutorials/distributions/04_normal_mixtures`
