# Solvers and Bessel Functions

> **Scope.** Why the Bregman solver is decoupled from `ExponentialFamily`,
> why Bessel evaluation is one moment-quadrature kernel with two array
> backends, and why the EM hot path still splits quad forms (JAX) from
> the GIG solve (CPU).
>
> **Where things live.** The `backend × method` matrix is in
> `exponential_family.md` § 3. ARCHITECTURE.md has the
> compact runtime view. This file owns the deeper rationale.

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

`backend='cpu'` passes `bounds` directly to `scipy.optimize.minimize`
(native L-BFGS-B box constraints). `jaxopt.LBFGSB` also supports bounds
natively. Other JAX backends reparameterise.

### 1.2 Newton: hand-rolled, JIT-cached

No JAX library provides a Newton **minimizer** that accepts a user-supplied
Hessian:

| Library | Newton | Custom Hessian | Box constraints |
|---|---|---|---|
| Optimistix | root-finding only | no | no |
| JAXopt | none | n/a | yes (LBFGSB only) |
| Optax | none | n/a | n/a |

So we ship a hand-rolled Newton via `lax.while_loop` (true early
stopping). For repeated warm-started solves on the same shape (the GIG
EM hot path), `make_jit_newton_solver(f, grad_fn, hess_fn, bounds)`
builds a `@jax.jit`-decorated specialised solve whose XLA cache survives
across calls — critical, otherwise per-call retracing dominated GH
EM time (see `../tech_notes/jax_overhead_diagnosis.md` § Resolution).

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

Rescaling $Y$ to $sY$ equalizes $E[sY]$ and $E[1/(sY)]$.
The rates become $\tilde a=a/s$ and $\tilde b=bs$.
They coincide only if $s=\sqrt{a/b}$. The inverse parameter map is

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

Interior solves without `theta0` use `solve_bregman_multistart` on the rescaled problem.
The initial guesses come from the gamma, inverse-gamma and inverse-Gaussian special cases.

See `../tech_notes/gig_eta_to_theta.md` for the derivation and
`../tech_notes/bessel_moment_kernel.md` for the S10 Hessian.

**`cpu_legacy` — superseded.**

Commit `cd32363` sent the CPU GIG solve through `normix_numpy`.
[PR #16](https://github.com/xshi19/normix/pull/16) replaced it with self-contained SciPy L-BFGS-B (`solver='cpu'`).
Commit `6e650ae` deleted that legacy solver.
Both commits are on the closed [PR #23](https://github.com/xshi19/normix/pull/23) list and on master.
[PR #22](https://github.com/xshi19/normix/pull/22) removed `normix_numpy`.

### GIG projection derivatives (S14)

[S14](../decisions/S14-gig-projection-derivatives.md) separates convergence, moment matching and differentiability.
For $\theta=(p-1,-b/2,-a/2)$ let $r=\nabla\psi(\theta)-\eta$ in the original units.
An upper bound can block descent when $r_i<0$.
The corresponding multiplier is $-r_i$.
Dropping it from the stopping test can be correct even when the full residual is large.
Distance to the bound alone cannot distinguish a binding constraint from a small positive rate.

The target itself identifies the face.
Write $\eta=(\ell,m_-,m_+)$ and let $g(h)=\log h-\mathrm{digamma}(h)$.
On the Gamma face, matching the free moments gives shape $h$ and rate $h/m_+$ with $g(h)=\log m_+-\ell$.
The multiplier is nonnegative if $h>1$ and $m_-\ge h/((h-1)m_+)$.
For the admissible targets in [MD2](../decisions/MD2-gig-expectation-domain.md), this requires

$$
h\ge k=1+\frac{1}{m_-m_+-1}.
$$

Since $g$ decreases, the Gamma criterion is $\log m_+-\ell\le g(k)$.
Applying it to $1/Y$ gives the inverse-Gamma criterion $\log m_-+\ell\le g(k)$.
Both gaps are invariant under a change of scale.
Solve the two free moment equations on the selected face.
Treat equality within roundoff as a switch, independently of the tolerance for matching moments.
At a switch, use $k$ directly for the shape.
Keep the translated coordinate $p$ through reconstruction and the implicit solve.
Rounding $p-1$ near $p=-1$ can change the inverse-Gamma mean by a large factor as its denominator approaches zero.

On a stable Gamma face the fitted reciprocal moment $R=h/((h-1)m_+)$ is sensitive to shape error near $h=1$.
Write $P=m_-m_+$. At the optimum,

$$
\left|\frac{d\log R}{dg}\right|
=\frac{1}{h(h-1)(\psi_1(h)-1/h)}
<\frac{2h}{h-1}\le 2P.
$$

The trapezoidal sum for the convex function $(h+x)^{-2}$ on $[0,\infty)$ exceeds its integral.
With unit spacing this gives $\psi_1(h)-1/(2h^2)>1/h$.
The last inequality follows from $h\ge k$. Reciprocal transformation gives the same bound on the inverse-Gamma face.

Set the relative Newton tolerance to $\min(\texttt{tol},\rho)/(2P)$, bounded below by machine epsilon and above by `GAMMA_NEWTON_TOL`.
Here $\rho=16\varepsilon(1+|\ell|)$ is the existing roundoff allowance.
This keeps the estimated effect of Newton truncation within the roundoff budget when precision permits.
The bound describes local sensitivity. Rounding in the input and in the digamma evaluation can still affect a borderline decision.
The [matching check](../../tests/test_gig_expectation_domain.py) uses the recomputed moments and the caller's original tolerance.

For $\eta=(\mathrm{digamma}(3),c,3)$ and $c\ge 1/2$, the Gamma law with shape 3 and rate 1 gives $r=(0,1/2-c,0)$.
The gradient supports the convex objective at $\theta=(2,0,-1)$ over the feasible domain.
For $c>1/2$, moving $c$ changes the multiplier and leaves the solution fixed.
At $c=1/2$ all moments match, but the active set changes.

For a stable active set $A$ and free coordinates $F$, differentiate $r_F=0$ with $d\theta_A=0$.
The reduced system is $H_{FF}d\theta_F=d\eta_F$ with $H=\nabla^2\psi(\theta)$.
The full inverse Hessian would allow motion in the blocked direction.
Masking its rows after inversion would still give the wrong free block.
Apply [S11](../decisions/S11-implicit-expectation-inversion.md)'s rank check to the free block, since the blocked variance can diverge.
Project both the input and output of the linear solve onto the free coordinates.
In reverse mode the output projection removes an infinite normal cotangent before it can enter the triangular solves.
The [public guide](../../docs/design/solvers_and_bessel.md) describes the constructor options and traced failures.

---

## 3. Bessel Functions

`log_kv(v, z, backend='jax'|'cpu')` is the unified entry point in
`normix/utils/bessel.py`.

One centered whole-line Gauss–Legendre kernel implements both `log_kv`
and `log_kv_moments`. Geometry is frozen under `stop_gradient`; autodiff
of `log_kv` yields cumulants of that discrete measure. No regimes, no
`lax.cond`, no `custom_jvp`, no finite differences.

### 3.1 The kernel

$2K_\nu(z)=\int e^{\nu u-z\cosh u}\,du$. Production `log_kv` is a 192-point
Gauss–Legendre sum of that integrand (the kernel), not a library Bessel
call. Mode $u_0=\mathrm{asinh}(\nu/z)$; nodes sit around the peak and are
frozen (`stop_gradient`). **AD** = `jax.grad`/`jax.hessian` of that sum.
`log_kv_moments(v,z).d_arg` is $\partial_z\log K=-E[\cosh u]$ written as
an average; `jax.grad(lambda z: log_kv(v,z))(z)` is the same identity by
differentiating the log-sum-exp. GIG $\eta,H$ use the bundle. `backend`
selects JAX vs NumPy, not a different approximation. `scipy.kve` is a
test oracle. Hankel / Olver / small-$z$ identities live in
`tests/test_bessel_contract.py`. Detail:
`../tech_notes/bessel_moment_kernel.md`.

**TFP `log_bessel_kve` — rejected.**

[PR #12](https://github.com/xshi19/normix/pull/12) reverted `_bessel.py` to `scipy.kve` via `pure_callback`.
TFP segfaults on extreme $(v,z)$ that GIG optimisation probes.
TFP 0.25.0 is incompatible with JAX ≥ 0.9.1.
Commit `9ebfe3b` is the crash note:
[`tfp_bessel_crash_investigation.md`](../tech_notes/tfp_bessel_crash_investigation.md).

TFP stays out of the production kernel (S10).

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
- Bessel calls go to CPU via `GIG.expectation_params_batch(backend='cpu')`.
- `_posterior_gig_params(z2, w2)` lives on each
  `JointNormalMixture` subclass.

Default fitter settings reflect the hot path:
`e_step_backend='jax'`, `m_step_backend='cpu'`, `m_step_method='newton'`.

See `../tech_notes/em_gpu_profiling.md` for historical profiling.
Its `scipy.kve` timings and configuration advice predate S10.

<a id="s9-backend-decisions"></a>

### 4.1 Backend contract and rejected alternatives (S9/S11)

`backend='jax'` retains JAX execution on the caller-selected device, including CPU.
`backend='cpu'` selects the eager NumPy/SciPy path.
Fitter defaults select that explicit path; they do not authorize hidden offload inside `backend='jax'`.
Transformation support, derivative correctness, and execution placement are separate guarantees.
S11's implicit derivative does not authorize moving its stopped primal to a host callback.

[PR #16](https://github.com/xshi19/normix/pull/16) introduced explicit backend selection.
Its Python-level string selects the path before tracing; see § 3.2.
The current constructor and fitter defaults are described in § 2.2 and § 4.

**Earlier Bessel callbacks — superseded.**

[PR #12](https://github.com/xshi19/normix/pull/12) kept `pure_callback` plus `scipy.kve` after the TFP crashes in § 3.1.
A vmapped E-step then paid about five host callbacks per observation.
Commit `ca70328` kept a fallback, `5fc7a27` cut that use, and `3fd1385` removed the callback.
See the [historical motivation](../tech_notes/jax_native_bessel_feasibility.md#motivation).
S10 later replaced the four-regime kernel; `kve` stays a test oracle.

**Automatic GIG CPU offload — rejected (2026-10-20).**

[PR #141](https://github.com/xshi19/normix/pull/141) proposed one `pure_callback` for the stopped JAX primal on non-CPU backends.
The implicit derivative stayed on the caller device.
Xiang rejected the offload in the [closing comment](https://github.com/xshi19/normix/pull/141#issuecomment-6297078498).
A `backend='jax'` call must stay pure JAX on the caller device.
A host callback contradicts S9, S11, and the callback removal in `3fd1385`.

The same comment names the GPU stall.
The line search rejected steps under float64 rounding.
[PR #145](https://github.com/xshi19/normix/pull/145) changed the Armijo test in the JAX solver.
[Issue #136](https://github.com/xshi19/normix/issues/136) remains open.
The 1.5–4 ms figures in the PR compare speed only.
Reopen this offload only if Xiang says so.

**Fixed-length masked loops — inconclusive experiment.**

A masked `fori_loop` with parallel multistart did not finish its first GPU solve within 30 min ([PR #141](https://github.com/xshi19/normix/pull/141) body).
That branch is `perf/gig-gpu-latency-b`, and it is not on origin.
The closing comment rejects only the `pure_callback` offload.
Current multistart is `lax.while_loop` in `normix/fitting/solvers.py`.

Revisit this loop only with evidence that it compiles and finishes.
[PR #140](https://github.com/xshi19/normix/pull/140) pins mathematical tests to CPU.
It does not change runtime backend semantics.

---

## 5. Random Variate Generation

PINV (Polynomial-Interpolation-based Numerical Inversion) in
`utils/rvs.py` is pure JAX and works for any univariate log-kernel — no
normalising constant needed:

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

- `_gig_rvs_devroye(key, p, a, b, n)` — TDR on $w = \log x$,
  batch-parallel (no `while_loop`).
- `GIG.rvs(method='pinv')` — `quantile_table().rvs` via
  `build_pinv_table` / `rvs_pinv` in `utils/rvs.py`.

Neither method evaluates the Bessel normalising constant. See
`../tech_notes/gig_rvs.md`.

### Quantile Functions (`cdf`, `ppf`)

- `Gamma.ppf` and `InverseGamma.ppf` invert the regularised incomplete
  gamma via `normix.utils.gammaincinv` — a pure-JAX Newton iteration on
  `jax.scipy.special.gammainc` with a Wilson–Hilferty seed. This is the
  JAX analogue of `scipy.special.gammaincinv`.
- `InverseGaussian.ppf`, `GIG.cdf`, `GIG.ppf` build a PINV table from
  `log_prob` (above).
- Univariate `Normal`-mixture marginals (`UnivariateVarianceGamma`,
  `UnivariateNormalInverseGamma`, `UnivariateNormalInverseGaussian`,
  `UnivariateGeneralizedHyperbolic`) use the same generic PINV machinery
  with `log_kernel(w) = self.log_prob(jnp.atleast_1d(w))`, seeded at
  `self.mean()` (no closed-form mode for Bessel mixtures).

### 5.1 Quantile-table reuse: `QuantileTable` (DEC-5)

> Decision row: `design.md` § *2026-07 review Phase 0*, DEC-5. Decided
> 2026-07-20; implemented with roadmap item E3 (Phase 5, 2026-08-05).

Every `cdf`/`ppf` call above rebuilds the 4000-point table — 4000
Bessel-heavy `log_prob` evaluations per call. Distributions are
immutable (`eqx.Module`, row F1), so self-caching is out; DEC-5 gives
repeated quantile workloads an explicit handle instead:

```python
class QuantileTable(eqx.Module):
    """Frozen PINV quantile table; a pytree, so jit/vmap/scan-safe."""
    u_grid: jax.Array   # (n_grid,) trapezoidal CDF values
    x_grid: jax.Array   # (n_grid,) observation-axis values

    def cdf(self, x): ...   # jnp.interp(x, x_grid, u_grid, left=0.0, right=1.0)
    def ppf(self, q): ...   # jnp.interp(q, u_grid, x_grid)
    def rvs(self, n, seed=42): ...   # inverse-CDF sampling (rvs_pinv)
```

- Lives in `utils/rvs.py` next to `build_pinv_table`, which stays the
  raw functional core (the table object holds its output; interp
  bookkeeping like `left=0.0, right=1.0` moves off the call sites).
- PINV-backed distributions gain `quantile_table() -> QuantileTable`
  (the `_UnivariateNormalMixtureMixin`, `GIG`, `InverseGaussian`);
  their `cdf`/`ppf`/`rvs(method='pinv')` re-express through it with
  per-call semantics unchanged — holding the table is the caller's
  opt-in amortisation.
- Interaction: GIG's degenerate-regime `cdf`/`ppf` delegation to
  Gamma/InverseGamma closed forms (roadmap B4) bypasses the table —
  `quantile_table()` is only meaningful in the PINV regime; E3's
  implementation must not regress B4's resolution.

Alternative rejected: documenting `u_grid, x_grid = dist._pinv_grids()`
reuse. The helper exists only on the univariate-mixin today (no uniform
accessor across GIG / InverseGaussian), raw tuples push interp
bookkeeping onto every caller, and a bare tuple communicates nothing
about grid semantics. The table object is the same two arrays with the
three obvious methods attached.

---

## 6. Cross-References

- Architecture surface: `../ARCHITECTURE.md` § *Bessel Functions*,
  § *GIG η→θ Optimization*.
- Triad design: `exponential_family.md`.
- Tech notes: `../tech_notes/bessel_implementations_survey.md`,
  `../tech_notes/gig_eta_to_theta.md`,
  `../tech_notes/gradient_fitting_comparison.md`,
  `../tech_notes/em_gpu_profiling.md`,
  `../tech_notes/jax_overhead_diagnosis.md`,
  `../tech_notes/gig_rvs.md`.
- Historical / archived: `../archive/design/solver_redesign.md`,
  `../archive/design/log_partition_triad.md`.

## 7. Finance scenario quadrature (FIN-5)

The finance rule reuses `_ab_coeffs` and `_edge` from the existing Bessel
kernel, including exact zero coefficients at Gamma / inverse-gamma boundaries.
The Bessel kernel and its geometry are unchanged. The scenario measure is a
separate `eqx.Module` in `utils/quadrature.py`, following the DEC-5 table pattern.

The distribution owns rule construction. Finance consumes only positive
nodes, normalized log probabilities, and a source moment threshold. No
family dispatch or subordinator ABC is needed. The approved design and
rejected alternatives are recorded in the
[published rationale](../../docs/design/quadrature_scenarios.md).


## Multistart retry callbacks (S2)

The 2026-11-20 audit repair forwards `grad_fn` and `hess_fn` to the final CPU
retry after all starts raise. S2 already requires these theta-space callbacks;
the retry has the same contract as each initial attempt. Omitting them could
replace the gradient or make CPU Newton fail for a missing Hessian.
`test_multistart_final_retry_preserves_derivative_callbacks` forces both starts
to fail and records the callback identities and options on every attempt.
No successful-start numerical behavior changes. Authority: owner's audit task,
session-reported, no durable source. Reopen with a change to the solver interface.
