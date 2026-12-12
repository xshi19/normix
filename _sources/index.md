---
myst:
  html_meta:
    "description lang=en": "JAX package for generalized hyperbolic, normal-inverse Gaussian, variance-gamma, and GIG distributions, with EM fitting and differentiable CVaR."
---

# normix: Generalized Hyperbolic distributions in JAX

**normix** is a [JAX](https://docs.jax.dev/en/latest/) package for Generalized
Hyperbolic distributions and their relatives, implemented as exponential
families. It is built on [Equinox](https://docs.kidger.site/equinox/) with
float64 precision throughout. Log-densities, moments, and the JAX
log-partition triad are JIT-compiled and differentiable.
`log_prob` takes one observation.
`vmap` applies it to a batch.
The supported surface is the {doc}`capability matrix <user_guide/capabilities>`.

```python
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from normix import GeneralizedHyperbolic

key = jax.random.PRNGKey(0)
X = jax.random.normal(key, (1000, 3))
model = GeneralizedHyperbolic.default_init(X)
result = model.fit(X, max_iter=100)
assert bool(result.converged) and not bool(result.solver_failed) and not bool(result.diverged)

log_p = jax.vmap(result.model.log_prob)(X)
```

The {doc}`Student-t model <distributions/student_t>` fits symmetric data.
Project the fitted distribution onto $w$ to get a `UnivariateStudentT` for $w^\top X$.

```python
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from normix import StudentT

t = StudentT.from_classical(mu=jnp.zeros(2), sigma=jnp.eye(2), nu=5.)
X = t.rvs(256, seed=7)
result = StudentT.default_init(X).fit(X)
assert bool(result.converged) and not bool(result.solver_failed) and not bool(result.diverged)

w = jnp.array([0.75, 0.25])
projected = result.model.project(w)
q = projected.ppf(0.05)
assert jnp.isclose(projected.cdf(q), 0.05)
print(q, projected.log_prob(q))
```

`sigma()` returns the finite, positive definite scatter matrix $\Sigma$.
`cov()` returns the marginal covariance. For Student-t with $\nu$ degrees of freedom,
this is $\nu\Sigma/(\nu-2)$ for $\nu>2$. For $0<\nu\le2$, `cov()` returns $+\infty$.
For {doc}`GH <distributions/generalized_hyperbolic>` with mixing variable $Y$ and skew vector $\gamma$,
the covariance is $E[Y]\Sigma+\mathrm{Var}(Y)\gamma\gamma^\top$ when the moments exist.

## Key features

- **Exponential-family structure** — classical parameters and natural
  $\theta$ convert exactly. `from_expectation` inverts
  $\eta = \nabla\psi(\theta)$ in closed form or to a solver tolerance.
- **The full GH family** — Gamma, Inverse Gamma, Inverse Gaussian, GIG, Variance
  Gamma, Normal-Inverse Gamma, Normal-Inverse Gaussian, and Generalized
  Hyperbolic, plus Student-t, univariate and factor variants.
- **EM fitting** — batch and incremental EM. Bessel values come from
  the `log_kv` kernel in JAX or NumPy.
  [SciPy](https://docs.scipy.org/doc/scipy/) supplies the CPU optimizers.
  CPU Gamma uses `scipy.special` digamma and polygamma.
  `scipy.special.kve` is a test oracle.
- **Closed-form divergences** — squared Hellinger and KL with no Monte Carlo.
- **Finance toolkit** — portfolio projection and differentiable CVaR.
- **Immutable** — all distributions are
  [`equinox.Module`](https://docs.kidger.site/equinox/) pytrees.

## Where to start

````{grid} 1 1 2 3
:gutter: 3

```{grid-item-card} Getting started
:link: getting_started/install
:link-type: doc

Install, a 30-second quickstart, and a guided first fit.
```

```{grid-item-card} Distribution gallery
:link: distributions/index
:link-type: doc

One page per distribution — density picture, parametrizations, ten-line recipe.
```

```{grid-item-card} Tutorials
:link: tutorials/index
:link-type: doc

Executable end-to-end tracks: core, distributions, EM, stats, finance.
```

```{grid-item-card} User guide
:link: user_guide/index
:link-type: doc

Concepts behind the API — exponential families, EM, divergences, finance.
```

```{grid-item-card} Theory
:link: theory/index
:link-type: doc

Formal derivations for the GH family, EM, and portfolio mathematics.
```

```{grid-item-card} API reference
:link: api/index
:link-type: doc

Autodoc for every public module — distributions, mixtures, fitting, finance.
```

```{grid-item-card} Research
:link: research/index
:link-type: doc

Working notes: subordinator-tracking portfolios on the S&P 500.
```

```{grid-item-card} Benchmarks
:link: asv
:link-type: doc

ASV trend dashboard — Bessel, GIG, EM, compile; CPU and CUDA.
```
````

```{toctree}
:maxdepth: 2
:caption: Getting started
:hidden:

getting_started/install
getting_started/quickstart
getting_started/first_model
```

```{toctree}
:maxdepth: 2
:caption: User guide
:hidden:

user_guide/index
```

```{toctree}
:maxdepth: 2
:caption: Distributions
:hidden:

distributions/index
```

```{toctree}
:maxdepth: 2
:caption: Tutorials
:hidden:

tutorials/index
```

```{toctree}
:maxdepth: 2
:caption: Reference
:hidden:

theory/index
design/index
research/index
api/index
asv
references
changelog
```

```{toctree}
:maxdepth: 1
:caption: Development
:hidden:

development/lint-rules
```
