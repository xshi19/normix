# Solvers and Bessel Functions

> **Scope.** Why the Bregman solver is decoupled from `ExponentialFamily`,
> why Bessel evaluation is one moment-quadrature kernel with two array
> backends, and why the EM hot path still splits quad forms ([JAX](https://docs.jax.dev/en/latest/)) from
> the GIG solve (CPU).
>
> **Where things live.** The `backend × method` matrix is in
> {doc}`exponential_family` § 3. This file owns the deeper rationale.

---

## 1. Bregman Solver (`fitting/solvers.py`)

The η→θ inversion is

$$
\theta_* = \arg\min_\theta\,[\,\psi(\theta) - \theta\cdot\eta\,].
$$

This problem is convex in $\theta$ for any convex $\psi$. The solver
takes $\psi$ as a generic `f` callable, not a log-partition method:

```python
solve_bregman(f, eta, theta0, *, backend, method, bounds,
              grad_fn, hess_fn, max_steps, tol, verbose) -> BregmanResult
```

| Decision | Choice | Rationale |
|---|---|---|
| Generic `f` (vs `log_partition_fn`) | generic | Bregman works for any convex function; the solver shouldn't know about EFs |
| `grad_fn` + `hess_fn` separate | separate, both θ-space | Solver applies $\theta \leftrightarrow \phi$ chain rule via `jax.jacobian(to_theta)`; distributions never touch reparametrization |
| Result type | `BregmanResult` | Survives `lax.scan` (loose-typed `Any` scalars where needed) |
| Multi-start | orthogonal `solve_bregman_multistart` | Not baked into solver names; `vmap` for JAX, Python `for` for CPU |

### 1.1 Bounds: reparam vs native

| Bound | Transform $\theta \to \phi$ | Inverse $\phi \to \theta$ |
|---|---|---|
| $(-\infty, 0)$ | $\phi = \log(-\theta)$ | $\theta = -\exp(\phi)$ |
| $(0, +\infty)$ | $\phi = \log(\theta)$ | $\theta = \exp(\phi)$ |
| $(\ell, h)$ | $\phi = \mathrm{logit}((\theta-\ell)/(h-\ell))$ | $\theta = \ell + (h-\ell)\sigma(\phi)$ |
| $(-\infty, +\infty)$ | $\phi = \theta$ | $\theta = \phi$ |

CPU L-BFGS-B passes `bounds` directly to
[`scipy.optimize.minimize`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html)
for native box constraints. CPU BFGS and `trust-exact` use the transforms above.
[`jaxopt.LBFGSB`](https://jaxopt.github.io/stable/_autosummary/jaxopt.LBFGSB.html)
also supports bounds natively. Other JAX backends reparameterise.

### 1.2 Newton: hand-rolled, JIT-cached

No JAX library provides a Newton **minimizer** that accepts a user-supplied
Hessian:

| Library | Newton | Custom Hessian | Box constraints |
|---|---|---|---|
| [Optimistix](https://docs.kidger.site/optimistix/) | root-finding only | no | no |
| [JAXopt](https://jaxopt.github.io/stable/) | none | n/a | yes (LBFGSB only) |
| [Optax](https://optax.readthedocs.io/en/latest/) | none | n/a | n/a |

So we ship a hand-rolled Newton via `lax.while_loop`. The loop stops
when the pre-step residual is inside `tol`. For repeated warm-started
solves on the same shape (the GIG EM hot path),
`make_jit_newton_solver(f, grad_fn, hess_fn, bounds)` builds a
`@jax.jit`-decorated specialised solve whose XLA cache survives across
calls — otherwise per-call retracing dominated GH EM time. The Hessian
is damped by a relative Tikhonov ridge $\lambda\,\mathrm{tr}(H_\theta)/n$
(`HESSIAN_DAMPING`) **in θ-space before the bound sandwich**, so
concentrated GIG Fisher matrices (entries $O(1/z)$) are not swamped by
an absolute $10^{-6}$ floor, and the $\phi$-space trace $O(z)$ from
$J=\mathrm{diag}(1,\theta_2,\theta_3)$ does not set the ridge.

The $\phi$-step is Gauss–Newton,

$$
g_\phi = J^\top g_\theta, \qquad
H_\phi = J^\top H_\theta^{\mathrm{damped}} J,
$$

with $J=\partial\theta/\partial\phi$ and $g_\theta=\nabla f(\theta)-\eta$.
The second-fundamental-form term
$\sum_i (g_\theta)_i\nabla^2\theta_i(\phi)$ is omitted. The $\phi$-Hessian
that includes it has an eigenvalue $-4.5\times 10^{-3}$ at the scaled
warm start inverting `GIG(0.5, 1, 1)` from `GIG(0, 10, 10)`, so
$\delta=H_\phi^{-1}g_\phi$ is ascent and Armijo shrinks to the floor.
The term is $O(\lVert g_\theta\rVert)$ and is zero at a root, so the
local rate stays quadratic. When $J$ is square and invertible the step
is Newton on the convex $\theta$-problem, pulled back by $J^{-1}$.

On an exp bound, $J=\mathrm{diag}(\theta)\to 0$ makes
$H_\phi=O(\theta^2)$ and the undamped step $O(1/\theta)$, which overflows
$\exp$. The same long step, taken at a tiny Armijo length, walks that
GIG warm start into the bound.

The current objective $f_0=f(\theta)-\theta\cdot\eta$ can be small even
when both terms are large. For finite current and trial objectives,
Armijo allows $8\varepsilon\max(|f_0|,s,1)$ above the sufficient decrease
threshold, where $\varepsilon$ is machine epsilon and
$s=\sum_i|\theta_i||\eta_i|$. If the sum is nonfinite, the solver uses $s=1$.

If the unit step fails, the solver multiplies $\mu=\lVert
g_\phi\rVert_\infty$ by ten for at most eight full-step trials.
If every full step fails, the solver backtracks only the last
direction. A fixed $\lambda I$ on $H_\phi$, or this shift on every
iteration, swamps the $p$-direction once $|\theta|$ is large — the
concentrated-GIG failure the θ-space ridge was introduced to avoid.
Once the undamped step is valid, $\mu$ is unused and the local rate
is the Gauss–Newton rate. A pre-step residual inside `tol` skips the
step and the line search.

`BregmanResult.grad_norm` is the natural residual
$\lVert g_\theta\rVert_\infty$. Convergence uses that residual after
dropping components a finite bound blocks: within $10^{-8}$ of an upper
bound with $g_i\le 0$, or of a lower bound with $g_i\ge 0$. Those
entries are multipliers. A gamma-limit GIG MLE sits on $b=0$ with
multiplier $\sim 5\times 10^{-3}$ and free residual $\sim 10^{-13}$;
L-BFGS-B already accepts that point. $\lVert g_\phi\rVert_\infty$ is
not the stop. Next to a bound it can lie under `tol` while a free
coordinate of $g_\theta$ is still $O(1)$, which is what froze the
bounded quadratic at $\theta=-10^{-12}$ instead of $\theta=-1$.

### 1.3 `BregmanResult` and `lax.scan`

```python
@dataclass(frozen=True)
class BregmanResult:
    theta: jax.Array
    fun:        Any   # may be JAX scalar (under scan) or Python float
    grad_norm:  Any
    num_steps:  int
    converged:  Any   # bool / 0-d JAX bool
    elapsed_time: float = 0.0
```

Loose `Any` typing is deliberate: forcing Python `float`/`bool` would
raise `ConcretizationTypeError` when the result flows through
`lax.scan`. `verbose` is threaded into the solver for printed
diagnostics.

---

## 2. GIG η→θ

The GIG Fisher information can be ill-conditioned (condition number up
to $10^{30}$) when $a \ll b$ or $a \gg b$. Vanilla L-BFGS-B fails
without rescaling.

### 2.1 η-rescaling

Before optimization:

$$
s = \sqrt{\eta_2/\eta_3},\qquad
\tilde\eta = \bigl(\eta_1 + \tfrac12\log(\eta_2/\eta_3),\,\sqrt{\eta_2\eta_3},\,\sqrt{\eta_2\eta_3}\bigr).
$$

The implementation divides the two square roots to compute $s$.
Forming the ratio first can overflow or underflow even when $s$ is representable.
The rescaling balances the forward and inverse moments. The rates
$\tilde a = a/s$ and $\tilde b = bs$ can still differ.
We recover the original natural parameters from $\tilde\theta$ by

$$
\theta = (\tilde\theta_1,\;\tilde\theta_2/s,\;s\cdot\tilde\theta_3).
$$

### 2.2 Solver choice in EM

`GeneralizedInverseGaussian.from_expectation` defaults to
`backend='jax', method='newton'`. The EM M-step default stays
`m_step_backend='cpu'`: `scipy.optimize.minimize` with the NumPy Bessel
kernel, which avoids GPU kernel dispatch overhead on a 3-D scalar problem.

For the warm-started Newton path (`backend='jax', method='newton'`),
the cached `_gig_jax_newton_jit` keeps a single XLA executable across
all warm-started solves.

The GH M-step uses the iteration budget of `GIG.from_expectation`.
A warm start can still take many steps when a rate approaches zero in log coordinates.
Pass `m_step_kwargs={"maxiter": 100}` to `fit` to set a separate limit for each GIG solve.

JAX Newton stops at `tol` on the free residual with the strict `KKT_ACTIVE_GAP` gap.
On the CPU, SciPy's trust-exact solver tests the gradient in transformed coordinates.
Both backends accept a strict solve or a free residual below `BREGMAN_INVERT_ATOL` ($10^{-5}$).
The latter check drops a coordinate within `KKT_NEAR_GAP` ($10^{-2}$) of a bound if the descent direction points outside the domain.

If `trust-exact` returns status 2 with iterations left, the CPU solver may try one Newton step in natural coordinates.
The candidate must lie more than `KKT_NEAR_GAP` from every bound, with a free residual above `tol` and at most `BREGMAN_INVERT_ATOL`.
The Hessian must be symmetric positive definite.
The solver counts the step only if the trial is finite, respects the bounds, and reduces the natural residual.
The objective may rise by at most the rounding allowance in § 1.2.

`grad_norm` still includes the bound multiplier.
The free residual in natural coordinates determines acceptance even when the optimizer reports a different status.

If the solve fails, eager calls raise `SolverDidNotConverge`.
Inside `jit` the natural parameters are NaN.
Batch EM handles either failure by setting `solver_failed` and keeping the last finite model.

Interior solves without `theta0` use `solve_bregman_multistart` on the rescaled problem.
The initial guesses come from the gamma, inverse-gamma and inverse-Gaussian special cases.

(gig-projection)=
### 2.3 GIG projections and moment matching

{py:meth}`~normix.distributions.generalized_inverse_gaussian.GeneralizedInverseGaussian.from_expectation`
minimizes $\psi(\theta)-\theta^\top\eta$ over the GIG family, including its gamma and inverse-gamma faces.
For a positive variable $Y$, the target $\eta$ specifies the means of $\log Y$, $1/Y$ and $Y$, in that order.
At an interior optimum all three moments match.
On a face, a bound can prevent one moment from reaching its target.

```python
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
from normix import GIG

eta = jnp.array([jax.scipy.special.digamma(3.0), 1.0, 3.0])
model, info = GIG.from_expectation(eta, return_info=True)
```

The optimum is a gamma distribution with shape 3 and rate 1.
Its {ref}`reciprocal moment <gig-boundary-expectations>` is $1/2$.
The bound $\theta_2=-b/2\le 0$ prevents a further increase.
The diagnostics describe this optimum in the original units.

| Field | Meaning | Example, up to roundoff |
|---|---|---|
| `converged` | The constrained solve succeeded. | `True` |
| `moment_matched` | All target moments match within tolerance. | `False` |
| `moment_residual` | Fitted moments minus target moments. | $(0,-1/2,0)$ |
| `active_bounds` | Binding bounds in natural parameter order $(p-1,-b/2,-a/2)$. | `[False, True, False]` |
| `kkt_residual` | Infinity norm of the residual on free coordinates. | $0$ |

The constructor checks the free moments and the sign of the bound multiplier after undoing the rescaling.
For convergence, the tolerance is the larger of `tol` and `BREGMAN_INVERT_ATOL`.
For matching, all three moments must meet `tol`, including the one blocked by a bound.
Both checks allow for roundoff and use absolute error for the log moment and relative error for the two positive moments.
The reported residuals retain their original units.

Use `require_match=True` when the result must reproduce all three moments.
An eager call raises `ValueError` if the projection converges but misses a target.
A failed solve still raises `SolverDidNotConverge`.
Under JAX transformations such as `jit`, `vmap` or `grad`, rejected models have NaN parameters and derivatives.
With `return_info=True`, the diagnostics still describe the projection.
Neither mode emits a projection warning.
Keep these options static when compiling a function.

For a locally fixed active set $A$ with strictly positive multipliers, let $F$ denote the free coordinates.
With $H=\nabla^2\psi(\theta)$, the JAX derivative solves

$$
H_{FF}\,d\theta_F=d\eta_F,\qquad d\theta_A=0.
$$

In the example, changing the reciprocal target slightly leaves the model fixed.
Pass the diagnostics as auxiliary output to keep them out of the derivative.

```python
def fitted_shape(target):
    dist, info = GIG.from_expectation(target, return_info=True)
    return dist.p, info

(shape, info), gradient = jax.jit(jax.value_and_grad(fitted_shape, has_aux=True))(eta)
assert info.converged and not info.moment_matched
assert gradient[1] == 0.0
```

All diagnostic fields have stopped gradients.
At a target of exactly $1/2$, all three moments match but the active set changes.
The derivative is NaN there, as it is for failed solves or a numerically singular free block.
The CPU backend supports eager evaluation only.

---

## 3. Bessel Functions

{py:func}`normix.utils.bessel.log_kv` is the unified entry point.

One centered whole-line Gauss–Legendre kernel implements both `log_kv`
and {py:func}`normix.utils.bessel.log_kv_moments`. Geometry is frozen
under `stop_gradient`; autodiff of `log_kv` yields cumulants of that
discrete measure. No regimes, no `lax.cond`, no `custom_jvp`, no finite
differences.

### 3.1 The kernel

$$
2K_\nu(z)=\int_{\mathbb R}e^{\nu u-z\cosh u}\,du, \qquad z>0
$$

({ref}`DLMF <dlmf>` [10.32.9](https://dlmf.nist.gov/10.32#E9)). Production
`log_kv` is this integral as a **192-point Gauss–Legendre sum** (two
96-node panels). That is the kernel: a weighted sum, not a
library Bessel call and not a finite-difference stencil.

The integrand peaks at $u_0=\operatorname{asinh}(\nu/z)$. The code shifts
$x=u-u_0$ so the mass sits at the origin. Node locations are frozen
(`stop_gradient`); only the weights depend on $(\nu,z)$.

**Autodiff** here means `jax.grad` / `jax.hessian` of that sum.
Because the nodes are constants,

$$
\partial_z\log K_\nu=-E[\cosh u],\qquad
\partial_\nu\log K_\nu=E[u].
$$

`log_kv_moments(v, z).d_arg` is the first identity written out;
`jax.grad(lambda z: log_kv(v, z))(z)` is the same identity by differentiating
the log-sum-exp. They agree to $\sim 10^{-11}$
(`tests/test_bessel_contract.py::test_ad_equals_bundle`). GIG $\eta$ and
$H=D\,\mathrm{cov}\,D$ use the moment bundle so both come from one pass.

`backend='jax'` and `backend='cpu'` are the same sums in JAX and NumPy.
The growing exponential on each side has log coefficient
$\log(z/2)\pm u_0$. Using that logarithm in the window search preserves
the far tail when the coefficient itself underflows. For panels wider than their node count, the map
$t\mapsto t/\sqrt{a+(1-a)t^2}$ concentrates nodes near both ends.
For panel width $L$ and $n$ nodes, $a=(1+\max(L-n,0))^{-1/2}$, so the
usual affine map applies for $L\le n$. The exponent uses $z[\cosh(u_0+x)-\cosh u_0]$. Combining $z$ with
the exponential factors of the two hyperbolic sines below keeps this
difference representable.

For wide windows, the panels approach reflections across $u=0$ as
$\nu u_0$ approaches zero. This resolves the cancellation between the two
tails in $\operatorname{Cov}(x,z[\cosh(u_0+x)-\cosh u_0])$.
Positive subnormal $z$ is clamped to `finfo(float64).tiny`. Below this
floor the value equals the floor value, `jax.grad` in $z$ is zero, and
`log_kv_moments().d_arg` gives the derivative at the floor.

At $\nu=1/2$ on float64 JAX 0.9.1 CPU, the argument Hessian is NaN from
the normal floor through $2.2013224863670844\times10^{-307}$ inclusive.
From the next float through approximately $5.27384330743153\times10^{-155}$,
it returns $+\infty$ for the overflowing curvature $1/(2z^2)$.
The lower transition depends on $\nu$. Autodiff multiplies the retained
nodes' scaled cosh differences by $1/z$ before weighting them. A live
node can overflow there even when its weighted contribution is finite.

`log_kv_moments` returns `BesselMoments` of
$(x, e^{-x}-1, e^{x}-1)$: `log_k`, $u_0$, `mean`, `cov` (centered Gram),
and stored argument jets from
$w=2\sinh(u_0+x/2)\sinh(x/2)$. [`scipy.special.kve`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.kve.html)
({ref}`Amos1986 <amos1986>`) is a test oracle, not a runtime path.

Hankel / Olver / small-$z$ formulae ( {ref}`DLMF <dlmf>`
[10.40.2](https://dlmf.nist.gov/10.40#E2),
[10.41.3–4](https://dlmf.nist.gov/10.41),
[10.30.2](https://dlmf.nist.gov/10.30#E2) ) are identities in the
contract tests, not production branches. The old four-regime `lax.cond`
plus FD $\partial_\nu$ produced $L_{\nu\nu}<0$ at GIG$(25,1,1)$.

[PR #12](https://github.com/xshi19/normix/pull/12) rejected TFP `log_bessel_kve` as the Bessel backend.
It segfaults on extreme $(v,z)$ that GIG optimisation probes.
TFP 0.25.0 is incompatible with JAX ≥ 0.9.1.

### 3.2 Why `backend` is a Python-level string

Resolved before JAX tracing begins. `backend='jax'` keeps the code
traceable; `backend='cpu'` runs eagerly — appropriate because EM loops
are already Python `for` loops at the CPU end.

### 3.3 CPU triad for Bessel-dependent distributions

**Design rule:** any distribution that calls `log_kv` must override the
Tier 3 CPU classmethods so the CPU solver path
(`solve_bregman(backend='cpu')`) avoids JAX dispatch entirely. The
three classmethods are `_log_partition_cpu`, `_grad_log_partition_cpu`,
`_hessian_log_partition_cpu` — all numpy in / numpy out.

Distributions that don't call `log_kv` (Gamma, InverseGamma,
InverseGaussian) inherit the default wrappers. They pay nothing.

### 3.4 GH marginal densities

Integrating the Gaussian conditional density changes the GIG parameters
from $(p,a,b)$ to $(p-d/2,A,B)$. Here $A=a+s$, $B=b+Q$,
$s=\gamma^\top\Sigma^{-1}\gamma$, and $Q=(x-\mu)^\top\Sigma^{-1}(x-\mu)$.
The mixing contribution to the log density is the difference of the two
GIG log partitions. At $b=0$ the prior is Gamma for $p>0$. At $a=0$ it is
inverse Gamma for $p<0$. The same limits apply to the posterior. In
particular, a VG observation with $Q=0$ has infinite density when
$p-d/2\leq 0$. An additive floor on $Q$ would hide this singularity.
When $p>1$, differentiating the Gamma-face integral gives the one-sided
slope $\partial_b\psi=-E[1/W]/2=-a/[4(p-1)]$. Keeping this slope at
$b=0$ preserves the curvature of the VG log density at its finite, twice
differentiable center. The inverse Gamma identity follows by replacing
$W$ with $1/W$.

For interior parameters the quadrature evaluates $\log(e^z K_\nu(z))$
using $\sqrt{\nu^2+z^2}-z=\nu^2/(\sqrt{\nu^2+z^2}+z)$ in its exponent.
The curvature of the log integrand is $-z\cosh u\leq-z$, which bounds the
panel width even when the peak is narrower than the window search can resolve.
The two exponential scales can be nearly equal. Their difference is

$$
\sqrt{AB}-\sqrt{ab}
=\sqrt A\,\frac{Q}{\sqrt B+\sqrt b}
+\sqrt b\,\frac{s}{\sqrt A+\sqrt a}.
$$

Both terms on the right are nonnegative and retain the increments $Q$ and
$s$ even when adding them to the rates rounds them away.

---

## 4. CPU/GPU Hybrid Backend

EM timing on 468 stocks, 2552 observations (GH). These figures were
measured pre-S10, with `scipy.special.kve` on CPU; they have not been
re-measured on the S10 kernel:

| Phase | JAX (GPU) | CPU hybrid | Speedup |
|---|---|---|---|
| E-step | ~1.1 s | ~0.07 s | ~15× |
| M-step (GIG solve) | ~5–7 s | ~0.01 s | ~500× |

After S10 the CPU E-step is the same 192-node kernel in NumPy, not
`kve`; it is slower than AMOS on $N=2552$. The split (quad forms in JAX,
GIG solve on CPU) is unchanged. `_fit_defaults` is a separate decision.

**Hybrid strategy:**

- Quad forms ($L_\Sigma^{-1}(x-\mu)$ etc.) stay in JAX (d-dimensional,
  GPU-friendly).
- `log_kv` calls and GIG optimization move to CPU
  (`backend='cpu'`).

`NormalMixture.e_step(X, backend='cpu')` is the hybrid path:

- Quad forms (`L⁻¹(x−μ)`, `‖z‖²`, `‖w‖²`) stay in JAX `vmap`
  (GPU-friendly).
- Bessel calls go to CPU via `GIG.expectation_params_batch(backend='cpu')`
  (same quadrature as JAX, NumPy backend).
- `_posterior_gig_params(z2, w2)` lives on each
  `JointNormalMixture` subclass.

Default fitter settings reflect the hot path:
`e_step_backend='jax'`, `m_step_backend='cpu'`, `m_step_method='newton'`.

### 4.1 Backend contract

`backend='jax'` runs pure JAX on the device the caller selects
(`jax.default_device`, `jax.device_put`); normix does not move it to a
host callback. `backend='cpu'` selects the eager NumPy/SciPy path. Fitter
defaults pick that explicit path; they do not change what
`backend='jax'` means. Automatic GIG CPU offload
([PR #141](https://github.com/xshi19/normix/pull/141)) was rejected for
this reason.
The record is the [closing comment](https://github.com/xshi19/normix/pull/141#issuecomment-6297078498).
A masked `fori_loop` with parallel multistart did not finish its first GPU solve within 30 min (same PR).

---

## 5. Random Variate Generation

PINV (Polynomial-Interpolation-based Numerical Inversion;
{ref}`HormannLeydold2011 <hormannleydold2011>`) in `utils/rvs.py` is pure JAX
and works for any univariate log-kernel — no normalising constant needed:

- `build_pinv_table(log_kernel, mode, *, x_of_w, n_grid, tail_eps)`
  builds a quantile table in JAX. Tail bisection via `lax.fori_loop`,
  trapezoidal CDF via `jnp.cumsum`.
- `rvs_pinv(key, u_grid, x_grid, n)` samples via `jnp.interp`
  (GPU-friendly, vectorised).

Distributions on $(0,\infty)$ supply
`log_kernel(w) = log_prob(exp(w)) + w` and seed the table at
`jnp.log(self.mode())`. Closed-form `mode()` lives on the distribution
itself (`Gamma`, `InverseGamma`, `InverseGaussian`, `GIG`).
`InverseGaussian.ppf` and both `GIG.cdf` / `GIG.ppf` inline a single
`build_pinv_table` call — `log_prob` is the only kernel.

GIG-specific sampling is inlined in
`distributions/generalized_inverse_gaussian.py`:

- `_gig_rvs_devroye(key, p, a, b, n)` — TDR on $w = \log x$
  ({ref}`Devroye2014 <devroye2014>`), batch-parallel (no `while_loop`).
- `GIG.rvs(method='pinv')` — `quantile_table().rvs` via
  `build_pinv_table` / `rvs_pinv` in `utils/rvs.py`.

Neither method evaluates the Bessel normalising constant.

### Quantile Functions (`cdf`, `ppf`)

- `Gamma.ppf` and `InverseGamma.ppf` invert the regularised incomplete
  gamma via `normix.utils.gammaincinv` — a pure-JAX Newton iteration on
  `jax.scipy.special.gammainc` with a Wilson–Hilferty seed
  ({ref}`WilsonHilferty1931 <wilsonhilferty1931>`). This is the JAX analogue of
  `scipy.special.gammaincinv`.
- `InverseGaussian.ppf`, `GIG.cdf`, `GIG.ppf` build a PINV table from
  `log_prob` (above).
- Univariate `Normal`-mixture marginals (`UnivariateVarianceGamma`,
  `UnivariateNormalInverseGamma`, `UnivariateNormalInverseGaussian`,
  `UnivariateGeneralizedHyperbolic`) use the same generic PINV machinery
  with `log_kernel(w) = self.log_prob(jnp.atleast_1d(w))`, seeded at
  `self.mean()` (no closed-form mode for Bessel mixtures).

---

## 6. Cross-References

- Triad design: {doc}`exponential_family`.
- Why EM / `fit_mle` rather than NLL gradient descent: {doc}`why_not_gradient_descent`.
- Theory: {doc}`GIG distribution <../theory/gig>`, {doc}`EM algorithm <../theory/em_algorithm>`.
