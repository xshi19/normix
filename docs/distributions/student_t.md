# Multivariate Student-t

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
samples = model.rvs(100, seed=7)
log_p = jax.vmap(model.log_prob)(samples)
projected = model.project(jnp.array([0.75, 0.25]))
```

`sigma()` returns $\Sigma$. The mean is $\mu$ for $\nu>1$ and the
covariance is $\nu\Sigma/(\nu-2)$ for $\nu>2$. Component skewness is zero
for $\nu>3$ and excess kurtosis is $6/(\nu-4)$ for $\nu>4$.
These methods return $+\infty$ when the corresponding moment does not exist.

`project(w)` returns a one-dimensional `StudentT` with scatter $w^\top\Sigma w$.
`to_normal_inverse_gamma()` gives the same law in
{doc}`normal_inverse_gamma` coordinates. Supplying a nonzero `gamma` adds skew.

{py:class}`~normix.distributions.student_t.JointStudentT` describes $(X,Y)$.
Its {doc}`four expectation blocks <../theory/gh>` stay finite even for the
Cauchy law ($\nu=1$). Use `joint_entropy()` for the entropy of $(X,Y)$.
KL and squared Hellinger methods return the joint divergences, which bound
the marginal divergences from above. Marginal fitting is unavailable.
