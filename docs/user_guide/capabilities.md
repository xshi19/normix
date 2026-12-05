# Autodiff surface

Log-densities, moments, and the JAX log-partition triad are differentiable.
`log_prob` takes one observation.
`vmap` applies that function to a batch.
`jax.jit` takes a function of arrays.
`equinox.filter_jit` traces a method on the module.
A bound method is not a valid `jax.jit` target: the module arrays are not hashable.

The cells are a probe of Gamma, GIG, and variance-gamma.
A dash means that cell was not run.

| Operation | Eager | JIT | vmap | JVP | VJP |
|---|---|---|---|---|---|
| `log_prob` | yes | yes | yes | yes | yes |
| `mean` | yes | yes | — | yes | — |
| `from_expectation` (Gamma, JAX) | yes | yes | yes | yes | yes |
| `from_expectation` (GIG warm start, JAX) | yes | yes | yes | yes | yes |
| `from_expectation` (GIG cold start, JAX) | yes | yes | yes | yes | yes |
| `from_expectation` (variance-gamma pytree, JAX) | yes | yes | yes | yes | yes |
| `from_expectation` (CPU) | yes | no | — | — | — |
| `cdf` | yes | yes | — | yes | yes |
| `renyi`, order | yes | yes | yes | yes | yes |
| `renyi`, distribution parameter | yes | — | — | yes | yes |
| `entropy`, `varentropy` | yes | yes | — | — | yes |
| `fit` (Gamma) | yes | yes | yes | yes | yes |
| `fit` (GIG) | yes | yes | — | — | — |
| `fit` (variance-gamma) | yes | no | — | — | — |

On the JAX backend, `from_expectation` has a forward derivative and a reverse derivative.
The map is the inverse Fisher matrix at the solved point.
A Hessian of Gamma `from_expectation` is finite.
The CPU backend is eager-only.

A GIG cold start accepts `jit`, `vmap`, JVP, and VJP.
A warm start does the same.
Variance-gamma uses the pytree of subordinator moments.
That path differentiates through the Gamma solve.

`renyi` differentiates in the order and in a distribution parameter.
Variance-gamma uses the joint Rényi entropy.
The marginal class has no `renyi` method.
`entropy` and `varentropy` also differentiate in the parameters.

Gamma `fit` and GIG `fit` are the moment map plus `from_expectation`.
Variance-gamma `fit` runs batch EM.
A traced sample skips the empty and non-finite check.
The fit itself is not traceable.

## Batch EM

{py:class}`~normix.fitting.em.BatchEMFitter` takes `e_step_backend` and `m_step_backend`.
Each value is `'jax'` or `'cpu'`.

`'cpu'` calls host NumPy and SciPy.
That path is eager.
`'jax'` is array code and runs on the device of the input arrays.
The fitter default is an E-step of `'jax'` and an M-step of `'cpu'`.

`VarianceGamma.fit`, `NormalInverseGamma.fit`, and `GeneralizedHyperbolic.fit` set the E-step to `'cpu'`.
`GeneralizedHyperbolic.fit` also sets `regularization='det_sigma_one'`.
`NormalInverseGaussian.fit` keeps the fitter defaults.

Both backends `'jax'` still return through host code.
The scan tail calls `int` on the iteration count and `bool` on the flags.
{py:class}`~normix.fitting.em.EMResult` is a frozen dataclass, so it is not a pytree.
MCECM and any `eta_update` use the Python loop.
{py:meth}`~normix.distributions.generalized_hyperbolic.GeneralizedHyperbolic.default_init` calls that fit on the host.

`param_changes` has length `n_iter` when `fit` returns.
On a failed step the Python loop omits that step's log-likelihood.
The scan stores that attempt's objective, and a NaN attempt stays NaN.
`track_ll=False` and `verbose=1` return the successful steps from the Python loop.
The scan summary is the last accepted objective, or 0 before any acceptance.

With no iterations, `track_ll=True` gives an empty scan array and `None` from the loop.
The scan summary at that budget is the array `[0.0]`.
`verbose >= 2` with `max_iter=0` raises `IndexError` on the Python loop.
A raised `SolverDidNotConverge` leaves the scan and is caught on the loop.

Planned: a jittable `fit`.
`EMResult` becomes one `eqx.Module` with a static `padded` field.
`fit(..., trim=True)` stays the default and returns a trimmed result.
`trim=False` returns NaN-padded `(max_iter,)` buffers and a `mask`.
`trim=False` requires both backends `'jax'`.
`verbose >= 2` with `trim=False` raises.

`differentiable=False` stops with `lax.while_loop`.
`differentiable=True` uses `lax.scan`, so reverse mode sees the whole fit.
A custom eta rule must be traceable when `trim=False`.

Each attempted step will store one change and one log-likelihood.
A failed step will store a NaN log-likelihood.
`log_likelihoods` will be set only by `track_ll`.

Details are in {ref}`Tracing limits <em-fit-tracing>`.

`cdf` and `ppf` accuracy, including the derivative of the approximation, is in {doc}`cdf_ppf`.
