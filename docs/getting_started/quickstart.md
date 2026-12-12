---
file_format: mystnb
kernelspec:
  display_name: Python 3
  name: python3
mystnb:
  execution_mode: cache
  execution_timeout: 180
---

# Quickstart: fit Generalized Hyperbolic and Student-t models in JAX

## Fit a Generalized Hyperbolic model

`default_init` compares short fits of three subfamilies with a moment estimate.
It selects the starting model with the highest marginal log-likelihood.

```{code-cell} python
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from normix import GeneralizedHyperbolic

key = jax.random.PRNGKey(0)
X = jax.random.normal(key, (1000, 3))
model = GeneralizedHyperbolic.default_init(X)
result = model.fit(X, max_iter=100)
assert bool(result.converged) and not bool(result.solver_failed) and not bool(result.diverged)
fitted = result.model
```

Check the `EMResult` before using the model. A failed step leaves the last finite model in `result.model`.
If the iteration budget runs out, all three flags can be false.

`log_prob` takes one observation. Use `vmap` to evaluate every row of `X`.

```{code-cell} python
log_p = jax.vmap(fitted.log_prob)(X)
print("Mean log-likelihood", log_p.mean())
print("Mean", fitted.mean())
print("Scatter", fitted.sigma())
print("Covariance", fitted.cov())
samples = fitted.rvs(5, seed=1)
```

`sigma()` returns the finite, positive definite scatter matrix $\Sigma$.
In a {doc}`GH mixture <../theory/gh>`, the conditional covariance given the mixing variable $Y$ is $Y\Sigma$.
With skew vector $\gamma$ and finite mixing moments, `cov()` gives the marginal covariance

$$
\mathrm{Cov}(X) = E[Y]\Sigma + \mathrm{Var}(Y)\gamma\gamma^\top.
$$

## Fit and project a Student-t model

For the symmetric {doc}`Student-t <../distributions/student_t>`, $\gamma=0$.
With $\nu>2$ degrees of freedom, the covariance is $\nu\Sigma/(\nu-2)$.
For $0<\nu\le2$, no finite covariance exists and `cov()` returns $+\infty$.

`project(w)` gives the `UnivariateStudentT` distribution of $w^\top X$.
Use `ppf` to find its fifth percentile and `cdf` to check the probability.
The expected shortfall is the average loss in the worst 5% of returns.
Differentiate it with respect to the weights and compare with the analytical gradient.

```{code-cell} python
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

## Where to next

- {doc}`first_model` — the same workflow, explained step by step.
- {doc}`../user_guide/distributions` — choosing the right distribution.
- {doc}`../tutorials/core/01_exponential_family` — the structure underneath it
  all.
