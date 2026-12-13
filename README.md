# normix

[![PyPI](https://img.shields.io/pypi/v/normix.svg)](https://pypi.org/project/normix/)
[![Documentation](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://xshi19.github.io/normix/)
[![Python](https://img.shields.io/pypi/pyversions/normix.svg)](https://pypi.org/project/normix/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

normix is a [JAX](https://docs.jax.dev/en/latest/) package for fitting Generalized
Hyperbolic distributions using their joint exponential-family representation.
Its distributions are immutable [Equinox](https://docs.kidger.site/equinox/) modules.

Documentation and tutorials are at <https://xshi19.github.io/normix/>.

## Installation

Install normix on Python 3.12 or later.

```bash
pip install normix
```

To include the plotting helpers, install the plotting extra.

```bash
pip install "normix[plotting]"
```

Float64 precision is recommended throughout. Enable it in JAX before importing normix.

## Quickstart

Fit a Generalized Hyperbolic (GH) distribution by expectation-maximization (EM).
Check the fit before using `result.model`. A failed step can leave a finite model.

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
print(f"Mean log-likelihood: {jnp.mean(log_p):.3f}")
```

The model's `log_prob` takes one observation. `vmap` applies it to each row of `X`.

For a symmetric Student-t, `project(w)` returns a `UnivariateStudentT` for $w^\top X$.
Here we check its fifth percentile and compute the average loss in the worst
5% of returns. The gradient gives the sensitivity of that loss to each weight.

```python
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from normix import StudentT
from normix.finance import CVaR

t = StudentT.from_classical(mu=jnp.zeros(2), sigma=jnp.eye(2), nu=5.)
X = t.rvs(256, seed=7)
result = StudentT.default_init(X).fit(X)
assert bool(result.converged) and not bool(result.solver_failed) and not bool(result.diverged)

w = jnp.array([0.75, 0.25])
projected = result.model.project(w)
q = projected.ppf(0.05)
assert jnp.isclose(projected.cdf(q), 0.05)
print(q, projected.log_prob(q))

risk = CVaR(0.05)
es = risk.value(projected)
gradient = jax.grad(lambda weights: risk.value(result.model.project(weights)))(w)
assert jnp.allclose(gradient, risk.gradient_w(result.model, w))
print("Expected shortfall", es, "Weight gradient", gradient)
```

`sigma()` returns the finite, positive definite scatter matrix $\Sigma$.
`cov()` returns the marginal covariance. For Student-t with $\nu>2$ degrees of freedom,
it is $\nu\Sigma/(\nu-2)$. For $0<\nu\le2$, `cov()` returns $+\infty$.
For GH with mixing variable $Y$ and skew vector $\gamma$, the covariance is
$E[Y]\Sigma+\mathrm{Var}(Y)\gamma\gamma^\top$ when the moments exist.

## Features

- Model univariate or multivariate data with Generalized Hyperbolic (GH), Normal-Inverse
  Gaussian, Variance-Gamma, Normal-Inverse Gamma, and Student-t distributions. GH
  uses a Generalized Inverse Gaussian (GIG) mixing distribution.
  [Distribution gallery](https://xshi19.github.io/normix/distributions/index.html)
- Convert between classical, natural, and expectation parameters. For the GIG, the
  gradient and Hessian of the log-partition give the expectation parameters and Fisher
  information. [The log-partition triad](https://xshi19.github.io/normix/user_guide/exponential_family.html#the-log-partition-triad)
- Fit a mixture with batch expectation-maximization (EM), or update it as new batches
  arrive with incremental EM. [EM fitting guide](https://xshi19.github.io/normix/user_guide/em_fitting.html)
- Represent the dispersion of a mixture as a low-rank matrix plus a diagonal matrix.
  [Factor models](https://xshi19.github.io/normix/distributions/factor_variants.html)
- Evaluate the logarithm of the modified Bessel function of the second kind with
  `log_kv`. [Bessel function tutorial](https://xshi19.github.io/normix/tutorials/core/03_bessel_and_log_kv.html)
- Use `model.project(w)` to get the return distribution for portfolio weights `w`.
  Differentiate conditional value at risk (CVaR) with respect to those weights.
  [Finance guide](https://xshi19.github.io/normix/user_guide/finance.html)

## Development

For a source checkout and `uv sync`, follow the [installation guide](docs/getting_started/install.md).
Run the default test suite with `uv run pytest tests/`. The [repository guide](AGENTS.md)
and [lint rules](docs/development/lint-rules.md) describe the development checks.

## References

- Barndorff-Nielsen, O. E. (1977). Exponentially decreasing distributions for the logarithm of particle size.
- Eberlein, E., & Keller, U. (1995). Hyperbolic distributions in finance.

The [bibliography](https://xshi19.github.io/normix/references.html) covers the distributions, fitting methods, and portfolio risk measures.

## License

[MIT](LICENSE)
