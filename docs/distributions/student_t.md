# Student-t

{py:class}`~normix.distributions.student_t.StudentT` takes a location $\mu$,
a positive definite scatter matrix $\Sigma$ and degrees of freedom $\nu>0$.
Every coordinate of an observation shares one scale $Y$.

$$
Y\sim\mathrm{InvGamma}(\nu/2,\nu/2),\qquad X\mid Y\sim\mathcal N_d(\mu,Y\Sigma).
$$

```python
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from normix import StudentT

model = StudentT.from_classical(
    mu=jnp.zeros(2), sigma=jnp.array([[1., 0.4], [0.4, 2.]]), nu=5.)
samples = model.rvs(256, seed=7)
result = StudentT.default_init(samples).fit(samples, nu_bounds=(1., 200.))
assert bool(result.converged) and not bool(result.solver_failed) and not bool(result.diverged)

fit = result.model
print("Mean and covariance", fit.mean(), fit.cov())
print("Log-density", fit.log_prob(samples[0]))

projected = fit.project(jnp.array([0.75, 0.25]))
q = projected.ppf(0.05)
assert jnp.isclose(projected.cdf(q), 0.05)
print(q, projected.log_prob(q))
```

`sigma()` returns the finite, positive definite scatter matrix $\Sigma$.
The mean is $\mu$ for $\nu>1$. For $\nu>2$, `cov()` returns $\nu\Sigma/(\nu-2)$.
For $0<\nu\le2$, no finite covariance exists and `cov()` returns $+\infty$.
Component skewness is zero for $\nu>3$ and excess kurtosis is $6/(\nu-4)$ for $\nu>4$.
These methods return $+\infty$ when the corresponding moment does not exist.

`to_normal_inverse_gamma()` gives the same law in
{doc}`normal_inverse_gamma` coordinates. Supplying a nonzero `gamma` adds skew.

{py:class}`~normix.distributions.student_t.JointStudentT` describes $(X,Y)$.
Its {doc}`four expectation blocks <../theory/gh>` stay finite even for the
Cauchy law ($\nu=1$). Use `joint_entropy()` for the entropy of $(X,Y)$.
KL and squared Hellinger methods return the joint divergences, which bound
the marginal divergences from above.

## Scalar distribution and projections

`project(w)` returns a {py:class}`~normix.distributions.student_t.UnivariateStudentT`
with location $w^\top\mu$, scatter $w^\top\Sigma w$ and the same $\nu$.
For a scalar law, `sigma` is the scatter. For example, `sigma=4.`
corresponds to `scale=2.` in {doc}`scipy_conversion`.

```python
from normix import UnivariateStudentT

scalar = UnivariateStudentT.from_classical(mu=0., sigma=4., nu=3.)
p = scalar.cdf(-2.)
x = scalar.ppf(1e-12)
draws = scalar.rvs(256, seed=2)
fixed = scalar.fit(draws, fit_nu=False)
assert bool(fixed.converged) and not bool(fixed.solver_failed) and not bool(fixed.diverged)
```

The CDF uses the regularized incomplete beta function
({ref}`DLMF <dlmf>`, [§8.17](https://dlmf.nist.gov/8.17#E23)).
The quantile solver inverts the smaller tail and returns $-\infty$ and
$+\infty$ at probabilities zero and one.

## Fitting

`default_init` starts at the sample mean with $\nu=8$ and a regularized
scatter estimate. To start from specific parameters, call `fit` on a
model built with `from_classical`.

The {ref}`ECM update <student-t-ecm>` fits location and scatter with zero skew,
then estimates $\nu$ in the inclusive interval `nu_bounds`.
If the estimate reaches a bound, `result.nu_bound` reports `"lower"` or `"upper"`.
An estimate at the upper bound can indicate a nearly Gaussian sample.
Use a lower bound above two to require finite covariance.
With `fit_nu=False`, the supplied $\nu>0$ stays fixed even outside the interval.

Pass the same `sample_weight` to `default_init` and `fit` for a weighted analysis.
For direct calls to {py:class}`~normix.fitting.em.BatchEMFitter` or
{py:class}`~normix.fitting.em.IncrementalEMFitter`, put `fit_nu` and `nu_bounds`
in `m_step_kwargs`. Both fitters accept model-based {doc}`shrinkage <../theory/shrinkage>`.

Without a scatter prior, fitting warns when $n\le d$ observations have positive weight.
It also warns if the largest weight fraction $\rho$ at one point exceeds
$\nu/(\nu+d)$ for the fixed $\nu$ or the lower bound.
In that case the likelihood is unbounded as scatter collapses at the point.
Passing these checks does not guarantee a finite maximum.
