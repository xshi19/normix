# Exponential Family Core

> **Scope.** Why every distribution lives behind one log-partition function,
> how the triad pattern keeps gradient/Hessian and JAX/CPU evaluation
> consistent, and how these primitives plug into the η→θ Bregman solver.
>
> **Where things live.** Module hierarchy and the full triad table are in
> `../ARCHITECTURE.md` § *Exponential Family Core*. This file records
> the rationale.

---

## 1. One Function, Three Parametrizations

Each distribution is described by a single convex log-partition
$\psi(\theta)$. Everything else — densities, expectation parameters,
Fisher information, Bregman inversion — is derived from it. Three
parametrizations form a triangle:

```
classical (μ, σ², α, β, …)   ←→   natural θ   ←→   expectation η = ∇ψ(θ)
                  via from_classical / natural_params                ↑
                                                                from_expectation
```

`from_natural`, `natural_params`, and `from_expectation` are the only three
constructors a user ever needs. `from_expectation(η)` runs the universal
Bregman solver `min_θ [ψ(θ) − θ·η]` from `fitting/solvers.py`.

Why it matters: distributions never need to know about parameter
conversions other than their own classical mapping. The conversion graph
collapses into derivatives and Bregman minimisation of a single function.

---

## 2. The Log-Partition Triad

Three functions × two backends:

```
                     JAX (JIT-able)                  CPU (numpy/scipy)
log-partition        _log_partition_from_theta        _log_partition_cpu
gradient             _grad_log_partition              _grad_log_partition_cpu
Hessian              _hessian_log_partition           _hessian_log_partition_cpu
```

| Tier | Default | Override when |
|------|---------|---------------|
| 1: `_log_partition_from_theta` | abstract | always (it *is* the distribution) |
| 2: `_grad_*`, `_hessian_*` (JAX) | `jax.grad` / `jax.hessian` | analytical formula avoids recompilation or saves Bessel calls |
| 3: `_log_partition_cpu` etc.    | numpy wrappers around the JAX version | distribution calls `log_kv` (Bessel) and EM hot path needs CPU evaluation |

### 2.1 Why `@classmethod` for the triad

Tier 2 needs to differentiate the **subclass**'s `_log_partition_from_theta`,
not the parent's. `@classmethod` gives `cls`, which routes to the right
implementation. `@staticmethod` cannot — it would always call the parent.
`cls` is not traced by JAX, so this is JIT-safe.

### 2.2 Why the CPU tier exists

The CPU tier keeps `solve_bregman(backend='cpu')` off the JAX dispatcher.
GIG's CPU triad is the same moment-quadrature kernel in NumPy
(`solvers_and_bessel.md` § 3).

The old speed argument was `vmap` over `lax.cond` regime checks.
That dispatch is the superseded path in § 4.3.

Gamma, InverseGamma, and InverseGaussian do not call `log_kv`.
They inherit the default wrappers and pay nothing for the CPU tier.

### 2.3 Fusion vs coordinate separation

Sharing Bessel work between $\nabla\psi$ and $\nabla^2\psi$ happens
inside `log_kv_moments`, below the triad.
GIG's `_grad_log_partition` and `_hessian_log_partition` are affine images
of one `BesselMoments` bundle ($\eta$ = scaled mean, $H = D\,\mathrm{cov}\,D$).
The triad remains three θ-space classmethods; the solver still applies the
φ↔θ chain rule (S2). A combined `_grad_hess` on the distribution would
re-introduce a φ-space chain rule the distribution must understand, and is
not used.

**Bessel-ratio gradient — superseded.**

Commit `ee8cf8b` overrode GIG `_grad_log_partition` with five `log_kv` calls.
Orders $p$ and $p\pm 1$ gave the ratios.
A finite difference gave $\partial_p$.
The aim was to dodge a `jnp.where` NaN as $a \to 0$.

That commit is on the closed [PR #23](https://github.com/xshi19/normix/pull/23) list and on master.
[PR #113](https://github.com/xshi19/normix/pull/113) replaced the stencil with one `log_kv_moments` image (F3, S10).
`jax.grad` of the GIG log-partition still fails as $a \to 0$.
The override remains, and it is the moment bundle.

---

## 3. Bregman Solver Interface

`fitting/solvers.py` exposes `solve_bregman(f, η, θ₀, ...)` for any convex
$f$ — not just log-partitions. The interface uses **θ-space only** for
gradient/Hessian; bounds are handled by the solver via
`_setup_reparam` (φ ↔ θ). Distributions never see the reparametrization.

```python
solve_bregman(f, eta, theta0, *, backend, method, bounds,
              grad_fn, hess_fn, max_steps, tol, verbose)
```

| Decision | Choice | Why |
|---|---|---|
| `grad_fn` + `hess_fn` (vs combined `grad_hess_fn`) | separate | Distributions don't know about φ-space; solver applies chain rule via `jax.jacobian(to_theta)` |
| Newton implementation | hand-rolled `lax.while_loop` | No JAX library provides a Newton **minimizer** that accepts a user-supplied Hessian (Optimistix Newton is root-finding only, JAXopt has no Newton) |
| Multi-start | `jax.vmap` for JAX, Python `for` for CPU | Orthogonal wrapper, not baked into solver name |
| Result type | `BregmanResult` with `Any`-typed scalars | Survives `lax.scan` without `ConcretizationTypeError` |
| Cached JIT | module-level `_gig_jax_newton_jit` via `make_jit_newton_solver` | The GIG warm-start hot path otherwise retraces per call (see `../tech_notes/jax_overhead_diagnosis.md`) |

**`backend × method` matrix:**

| backend | method | bounds | What runs |
|---|---|---|---|
| `jax` | `newton` | reparam | hand-rolled `while_loop`, autodiff or supplied `grad_fn`/`hess_fn` |
| `jax` | `lbfgs` | native (LBFGSB) | `jaxopt.LBFGSB` |
| `jax` | `bfgs`  | reparam | `jaxopt.BFGS` |
| `cpu` | `newton`| reparam | `scipy.optimize.minimize(method='trust-exact')` |
| `cpu` | `lbfgs` | native | `scipy.optimize.minimize(method='L-BFGS-B')` |
| `cpu` | `bfgs`  | none   | `scipy.optimize.minimize(method='BFGS')` |

GIG warm-start hot path: `backend='cpu', method='lbfgs'` (scipy's L-BFGS-B
+ numpy `log_kv`) avoids GPU dispatch on this 3-D scalar problem. See
`../tech_notes/gig_eta_to_theta.md` for the η-rescaling derivation and
benchmarks.

---

## 4. Pre-1.0 Decisions Recorded Here

### 4.1 D3 — `MultivariateNormal` as `ExponentialFamily`

Promoted from a plain `eqx.Module` to a full `ExponentialFamily`. EF
structure:

| Component | Expression |
|---|---|
| $t(x)$ | $[x,\;\operatorname{vec}(xx^\top)]$, shape $(d + d^2,)$ |
| $\theta$ | $[\Sigma^{-1}\mu,\;-\tfrac12\operatorname{vec}(\Sigma^{-1})]$ |
| $\log h(x)$ | $0$ |
| $\psi(\theta)$ | $\tfrac12\theta_1^\top\Lambda^{-1}\theta_1 - \tfrac12\log\|\Lambda\| + \tfrac d2\log(2\pi)$, $\Lambda = -2\,\mathrm{reshape}(\theta_2)$ |

`vec` uses row-major (`ravel()`) throughout. All conversions are
analytical (Tier 2 override) — no Bregman solver is ever invoked for
MVN. `_log_partition_from_theta` uses Cholesky of $\Lambda$ for numerical
stability; `log_prob` overrides the inherited EF formula with a direct
Cholesky path (more efficient).

### 4.2 D4 — Keep `jaxopt` for now

JAXopt is unmaintained (last release 0.8.3) and emits a `DeprecationWarning`
on import. We keep it: it is the only pure-JAX library with a native box-
constrained quasi-Newton (`LBFGSB`). Migrating to `optax.scale_by_lbfgs`
loses the convergence loop; `optimistix.LBFGS` lacks box constraints.

The deprecation warning is suppressed in `normix/__init__.py`. Migration
recipe (when JAXopt breaks): wrap `optax.scale_by_lbfgs` in
`jax.lax.while_loop` (~100 lines), then drop `jaxopt`.

### 4.3 Constraints handling

F6 originally allowed specified constructor clamps. They avoided a dependency on
`paramax` and required little code because EM worked in constrained coordinates.
[BC3](#constructor-constraints-bc3) supersedes that clause for new and migrated paths.
F7 keeps `jnp.where` for batching. Use a valid dummy input only in a discarded branch.

**Single-branch `lax.cond` — superseded.**

Commit `9346ad6` dispatched one Bessel regime per scalar with `lax.cond`.
[PR #113](https://github.com/xshi19/normix/pull/113) removed that dispatch with the rest of the four-regime kernel (S10).
`jnp.where` stays the log-partition choice under `vmap` (F7).

**EF-06 exception (accepted, 2026-10-29; session authorization).**
`GIG.from_natural` rejects either positive rate coordinate with `eqx.error_if`,
following the runtime validation in `DiscreteMeasure`. Zero coordinates remain
valid Gamma/InverseGamma limits. There is no tolerance or output clamp.
The bounded expectation solver uses the unchecked algebraic conversion: its
upper bounds are zero, and positive rescaling preserves their signs. This also
preserves S9's callback-free solve and MD2's NaN failure result.
The former clamp hid invalid input; a Python-only check would miss traced input.
Reopen the tolerance choice only with a failing valid-input regression.
Tests: `tests/test_gig_expectation_domain.py`, `tests/test_no_host_callbacks.py`,
and the GH EM regressions.

#### Numerical boundary contract (BC1)

**Accepted** by Xiang Shi (owner), 2026-12-13, session-reported, no durable source.
Recorded 2026-12-13 for [BC1–BC5](design.md#numerical-boundaries).
The tests distinguish existing behavior from the repair targets.
[BC6](em_framework.md#gh-faces-bc6) covers GH rescaling.

**Rule A. Preserve mathematical inputs.** This applies to densities, partitions,
moments, derivatives, conversions, exact embeddings, rescalings and public quantiles.
A shared epsilon still changes the law. It also makes the derivative zero below the floor.
Only three roles justify a reviewed exception.

| Role | Required evidence |
|---|---|
| Dummy | Only the discarded branch gets a valid substitute. The selected value and its supported derivatives stay unchanged. |
| Solver | The guard controls initialization, trial steps, damping, feasibility or stopping. Acceptance checks the original residual. |
| Model | A named decision and a behavioral test specify where the fitted model or objective changes. |

**Rule B. Derive a continuous handoff.** Prefer a stable reformulation.
If an expansion is necessary, use the same parameter-dependent switch on both backends.
Bound the omitted term below $\epsilon_{64}=2^{-52}$ relative to a nonzero target.
Justify an absolute scale near zeros and for log quantities.
Recover the analytic endpoint, including infinity.

Test both representable neighbors of the switch against the total error budget.
The truncation bound alone does not cover floating-point error.

Derive a separate bound for each promised derivative and shifted moment order.
For GIG with $p=-3$, $b=1$ and $a\downarrow0$, the limiting mean is $1/4$.
A constant partition loses $\partial_a\psi=-E[Y]/2\to-1/8$.
Retaining $-a/8$ preserves that slope. [BC7](#autodiff-at-distribution-boundaries-bc7) specifies the derivative contract.

**Rule C. Classify before substitution.** Share one domain predicate per family across scalar, batched, JAX and CPU paths.
For GIG, first check representation (BC2) and finiteness.
The interior has $a,b>0$. The Gamma face requires $b=0$, $a>0$, $p>0$.
The inverse-gamma face requires $a=0$, $b>0$, $p<0$.

| State | Kernel result |
|---|---|
| Valid interior or face | Evaluate the supplied law or the exact limiting law. A nonexistent moment of a valid law remains $+\infty$ (MD1). |
| Other finite parameters | $\psi=+\infty$. Normalized moments and Fisher entries are NaN because no probability law exists. |
| Nonfinite parameters | NaN |
| Failed inversion | Preserve the failure status or exception under MD2, E17 and S11. |

Assigning infinity to every undefined statistic would conflate a missing law with a missing moment.
Reopen BC1 if an observable needs a different domain or a demonstrated error bound conflicts with the stated budget.

#### Rate precision (BC2)

F8 remains float64 only. Exact zero is distinct from a positive rate.
A supported positive rate is at least $2.2250738585072014\times10^{-308}$, the smallest normal float64.
Reject positive subnormals on JAX and CPU before a comparison can flush them to zero.
Treating them as a face would change moment existence.

Supporting all bit patterns needs evidence for values and derivatives on both backends.
Reopen with that evidence. The primitive's [NB-12 saturation test](../../tests/test_bessel_contract.py) stays unchanged.

An underflowing product of normal rates does not justify a face.
Use separate square roots or log differences where necessary.
Preserve the original coordinates if halving a rate or shifting a shape loses information.

**Open — how best to support float32 later.** No dtype refactor or change to the x64-off import warning.
With x64 off, `jax.dtypes.canonicalize_dtype(jnp.float64)` silently returns float32.
On JAX 0.9.1 CPU (2026-12-13), `jnp.asarray(1e-300)` returned zero.
Passing `dtype=jnp.float64` explicitly also produced zero with a truncation warning.

At `b72bbea8` on 2026-12-13, `grep -rh --include='*.py' 'float64' normix/ | wc -l`
counted 369 matching Python lines, including documentation. Adding `-o` counted 378 occurrences.
The following candidates are **not selected yet**.

- Derive thresholds from `jnp.finfo(dtype).tiny` and `jnp.finfo(dtype).eps`.
- Fit in float64, then cast the fitted model to float32 for GPU evaluation.
- Add a float32 CI job.

Revisit with an accuracy budget for each operation and measurements on the intended devices.

#### Constructor constraints (BC3)

BC3 supersedes the clamp clause of [F6](#43-constraints-handling) on 2026-12-13.
The old constraint stays active for unmigrated code until each repair PR lands.
EF-06 rejection and existing MD2 and E17 solver failure channels remain in force.

Public constructors preserve every valid value exactly. Invalid arguments raise eagerly or trigger traced `eqx.error_if`.
Even a relative projection would change a caller's requested model.
Only fitting may project a round-off violation $x$ with $|x|\le k\epsilon_{64}s$,
where $s$ is the relevant scale and $k$ a justified multiplier. Reject larger violations.

Apply a named lower bound on fitted parameters only in the M-step. Report how often it binds.
The factor M-step bounds the residual diagonal by `FACTOR_FIT_D_MIN` to maintain positivity.
Reapplying this bound to a rescaled diagonal breaks the determinant constraint.
See `test_factor_mstep_diagonal_bound` and `test_factor_rescaling` in the [boundary tests](../../tests/test_boundary_contract.py).

E12 remains a separate posterior policy for an exactly zero prior scale.
See `test_floor_binds_only_for_vg` in the [posterior tests](../../tests/test_posterior_gig.py).
Reopen with a valid parameter that cannot be preserved or an explicit change to the fitting objective.

#### Gamma mode (BC4)

For shape $\alpha>1$ and rate $\beta>0$, preserve $(\alpha-1)/\beta$ however small.
For $0<\alpha\le1$ use zero, including on the GIG Gamma face.
The density peaks at the endpoint in the limiting sense. An undefined open-support maximizer was the alternative.
A positive grid seed has no statistical meaning here. Reopen if a public mode API requires an attained interior maximum.

#### Boundary review (BC5)

The project owns `.agents/skills/normix-boundaries/SKILL.md`.
The short pointers in `AGENTS.md` and `REVIEW.md` avoid duplicating the workflow or changing pinned shared skills.
The [source checker](../../tests/test_lint_contracts.py) catches recurring syntax.
Independent [boundary tests](../../tests/test_boundary_contract.py) check numerical outcomes.
Reviewers still need to assess the omitted terms and the domain of each derivative.
Reopen if a shared skill covers those project-specific judgments.

**Evidence, 2026-12-13.** On `b72bbea8` with these tests, Python 3.12.15, JAX 0.9.1 CPU and float64,
the scan found 101 sites. Of these, 27 were reviewed safeguards and 74 were legacy findings.
At $a=10^{-32}$ the half-order GIG mean was about $10^{15}$ instead of $10^{16}$.
At $a=10^{-28}$ the $p=-3$ partition slope was zero instead of $-1/8$.
Reproduce with `JAX_PLATFORMS=cpu python -m pytest -p no:xdist tests/test_lint_contracts.py tests/test_boundary_contract.py --runxfail`.

The analytical cases use $10^{-12}$ relative tolerance and zero absolute tolerance for scales.
The exact faces allow $2\times10^{-15}$ absolute error for log quantities near zero.
For GIG $p=-1/2$, $b=1$, the CPU relative error against $1/\sqrt a$ was
$1.5\times10^{-9}$ at $a=10^{-32}$ and $3.83\times10^{-7}$ at $a=10^{-300}$.
The corresponding budgets are $10^{-8}$ and $10^{-6}$.
Reproduce with `abs(float(GIG(-.5, a, 1.).expectation_params("cpu")[2]) * a**.5 - 1)` under the same conditions.

**Constants during migration.** The solver uses `SOLVER_LOG_MIN` for coordinate transforms and initial damping.
The generic constants `TINY` and `LOG_EPS` are retired.
Keep `normix.utils.LOG_EPS` for one `DeprecationWarning` cycle before removal in a following minor release.
Separate the GIG partition threshold from moment and derivative switches.
`GIG_PSI_SMALL_Z_MAX` doubles GIG quadrature nodes below that $\sqrt{ab}$.
`GIG_INIT_RATE_THETA_MAX` caps GIG warm-start rates. `KKT_ACTIVE_GAP` is the strict active-set gap.

Reserve `GIG_FIT_RATE_MIN`/`GIG_FIT_RATE_MAX` for fit seeds and E17 recovery. Preserve the denominator sign when applying `MSTEP_DENOM_MIN`. Check the original denominator.
Keep the relative torsion policy. Use local interior values for dummy arguments.
Track renamed safeguards in the checker.

#### Autodiff at distribution boundaries (BC7)

**Accepted** on 2026-12-19 under [BC7](design.md#numerical-boundaries).
For each boundary-sensitive observable, specify its domain, derivative coordinates, supported orders and existence conditions.
At GIG $p=4$, $a=2$, $b=0$, the Gamma partition gives the right value but drops $\partial_b\psi=-E[1/Y]/2=-1/6$.
The [boundary tests](../../tests/test_boundary_contract.py) track this gap on both faces.

**BC7.1. Exact faces.** Preserve the supplied parameters.
Return derivatives along each valid face and inward one-sided derivatives normal to it wherever they exist.
Use a limiting expression only if it preserves every supported derivative.

**BC7.2. Transformations.** Where derivatives are finite, scalar and low-dimensional distribution formulas must support
`jax.jvp`, `jax.jacfwd`, `jax.grad` on scalar projections and `jax.jacrev`.
For supported second derivatives, require `jax.hessian` and both orders of nested forward and reverse differentiation.
Check the same results under `jit` and `vmap`.

**BC7.3. Derivative rules.** Prefer ordinary JAX operations and stable analytical formulas.
If differentiating the numerical algorithm loses accuracy, attach a `custom_jvp` to the smallest shared mathematical primitive.
S10 still governs the Bessel kernel.
A `custom_vjp` requires an explicit reverse-only API decision and regression tests for the lost transformations.

**BC7.4. Linearity.** A custom JVP must be linear in its tangent inputs so JAX can transpose it.
Select branches using primals or static symbolic zeros only. Never branch on numerical tangent or cotangent values.

**BC7.5. Singular derivatives.** [BC8](../decisions/BC8-divergent-pole-autodiff-scope.md) narrows the scope at divergent poles as of 2026-12-21.
Distinguish finite derivatives, signed divergent inward limits and undefined derivatives.
Where no finite linearization exists, document that limitation and preserve finite coordinates, defined restricted derivatives and analytic inward limits.
Never silently replace a promised divergent one-sided derivative with zero.
General AD consistency excludes full dense Jacobians, Hessians and higher-order tensors containing divergent components.
BC1 still governs invalid laws.

At GIG $(p,a,b)=(1.5,2,0)$, the mixed partition derivatives are finite even though the inward second derivative in $b$ diverges.
Check the mixed derivatives directly and compare the explicit Fisher entries with their analytic limits.
Encoding divergent Hessians with split slopes and an artificial linear solve made the result depend on multiplication order during transposition.

**BC7.6. Higher orders.** Each derivative rule must itself support differentiation through the promised order.
For finite natural-coordinate derivatives, verify $\nabla\psi=\eta$ and $D\eta=\nabla^2\psi=\operatorname{Cov}(T)$ for the sufficient statistic $T$.
Check Hessian symmetry and backend agreement. Check derived observables against higher cumulants or analytical identities.

**BC7.7. Error bounds and tests.** Apply BC1's separate error budgets to each derivative order, shifted moment and formula transition.
Use independent references at exact faces, on strictly positive approach grids, at both neighbors of switches and at moment thresholds.
Include scalar, batched and compiled differentiation.

**BC7.8. Separate domains.** Document derivative domains separately for restricted families' ambient moments (JEF-1), nonexistent moments (MD1),
support discontinuities, quantiles, sampling, model constraints and implicit inversion.
Keep S11's NaN derivatives for failed, singular or active-bound inversions.

**BC7.9. Optimization coordinates.** An unconstrained parameterization may keep an optimizer in the interior.
The public domain and derivative requirements in the original coordinates remain unchanged.
Reopen BC7 if a public observable needs a different derivative domain or transformation guarantee.

### 4.4 Module-level functions are forbidden

Distribution behaviour lives on the class as `@classmethod` or
`@staticmethod`. No `_helper(self.alpha, ...)` module-level functions
that close over attributes — they leak the class API into module globals
and are hard to override.

---

## 5. Divergences in Gauge Coordinates (DEC-1)

> Decision row: `design.md` § *2026-07 review Phase 0*, DEC-1. Status:
> decided 2026-07-20; implemented with roadmap item B1 (2026-07-29).

### 5.1 The failure and its geometry

Tier-2 divergences evaluated `type(p)`'s ψ at both operands' θ. That is
correct only when ψ is faithful on the whole θ-segment the formulas
touch: the Hellinger affinity needs ψ at the **midpoint**
$(\theta_p + \theta_q)/2$; the KL Bregman form needs ψ at both ends and
$\nabla\psi$ at $\theta_p$. Each special-case ψ is the restriction of
GH's (or GIG's) ψ to the family's embedded sub-manifold and ignores the
constrained coordinates — valid *on* the manifold, undefined off it.

Whether the divergence formulas stay on the manifold is a question of
embedding geometry:

**A sub-family ψ restriction is divergence-faithful iff its embedding
is θ-affine.**

| Family | Constraint in θ | Affine? | Same-family divergences today |
|---|---|---|---|
| Gamma ⊂ GIG | θ₂ ≡ 0 | yes | correct |
| InverseGamma ⊂ GIG | θ₃ ≡ 0 | yes | correct |
| InverseGaussian ⊂ GIG | θ₁ ≡ −3/2 | yes | correct |
| NIG ⊂ GH | θ₁ ≡ −3/2 − d/2 | yes | correct |
| VG ⊂ GH | θ₂ = −½μᵀΛμ (b = 0) | **no** (nonlinear in θ₅, θ₆: μᵀΛμ = θ₅ᵀΛ⁻¹θ₅) | **wrong** |
| NInvG ⊂ GH | θ₃ = −½γᵀΛγ (a = 0) | **no** (nonlinear in θ₄, θ₆) | **wrong** |

For curved embeddings the midpoint leaves the manifold, and the
restricted ψ silently drops the lost direction. Measured (d = 2,
μ_p = [0.1, −0.2], μ_q = [0.9, 0.5], γ = [0.3, 0.1],
Σ = [[1.0, 0.3], [0.3, 0.8]]):

| Pair | Today | Quadrature truth |
|---|---|---|
| H²(VG(μ_p), VG(μ_q)), α=3, β=1.5 | **0.0** | 0.0813770940 |
| KL(VG(μ_p) ‖ VG(μ_q)) | **0.0** | 0.3517605634 |
| H²(NInvG(γ₁), NInvG(γ₂)), α=3, β=2 | **0.0** | 0.1528534803 |
| H²(Gamma(2, 1.5), InvGamma(3, 2)) | 0.100563 | 0.0592459797 |
| H²(NIG, GH_p=0.7) vs H²(GH, NIG) | 0.064060 / 0.026949 | 0.026949 (symmetric) |

The cross-family case (review §1.1) is the same disease: Gamma's ψ
reading an InverseGamma θ, or NIG's ψ reading a GH θ, evaluates the
wrong restriction. Same-family VG/NInvG breakage means a
**type-mismatch trigger is insufficient** — the roadmap's original "when
`type(p) is not type(q)`, lift" sketch is superseded.

### 5.2 The decision: unconditional gauge canonicalization

Every operand is canonicalized into its *divergence gauge* — the
ambient family whose ψ is faithful on the convex hull of all lifted
members: GIG for the univariate subordinator tree, `JointGH` for the
joint-mixture tree, `self` for everything else (MVN, GIG, JointGH).
One hook, no faithfulness flags, no dual code path:

```python
class ExponentialFamily(eqx.Module):
    def _divergence_lift(self) -> "ExponentialFamily":
        """Return self in its divergence gauge. Default: identity."""
        return self
```

`Gamma/InverseGamma/InverseGaussian._divergence_lift → self.to_gig()`;
`JointNormalMixture._divergence_lift` assembles the GH joint from
`subordinator().to_gig()` (one base implementation — the same assembly
every `to_joint_generalized_hyperbolic` performs); `JointGH` returns
`self`. Tier-2 `squared_hellinger`/`kl_divergence` lift both operands,
require `type(lp) is type(lq)` (else `TypeError`; equal gauge with
different `d` → `ValueError`), then call Tier 1 with the gauge ψ.
`NormalMixture`'s delegation to joints and the Tier-3 module functions
are unchanged and inherit the fix. The public Tier-2 methods remain
overridable; the hooks are the default extension points.

Boundary semantics: **`boundary_eps = 0` always.** The lifts are
θ-preserving, and GIG's degenerate ψ branch (`GIG_PSI_SMALL_Z_MAX`)
evaluates boundary θ exactly — measured
ψ_GH(θ_VG) = ψ_VG(θ_VG) = −0.955414807309 to machine precision, and
every lifted H² above matches quadrature to ≤ 1e-10, including
both-operands-on-different-boundaries (Gamma vs InverseGamma: midpoint
is interior GIG). An ε > 0 would *introduce* error.

### 5.3 KL: exact η with a tail split

$\mathrm{KL}(p\|q) = \psi(\theta_q) - \psi(\theta_p) -
\Delta\theta^\top \eta_p$ needs $\eta_p = E_p[t]$ in gauge coordinates.
Two sourcing options fail:

- `jax.grad` of the gauge ψ at boundary θ differentiates through the
  degenerate-branch `jnp.where` and clamps: the E[1/Y] slot returns
  12896.0 where the truth is 1.0 (VG α = 2.5 lift).
- GIG's analytical Bessel-ratio gradient is exact in the *used* slots
  but the boundary-unused moment degrades near its pole (E[1/Y]
  relative error 4e-16 at α = 2.5, 1.9e-7 at 1.5, 1e-3 at 1.1, garbage
  for α ≤ 1 where the truth is +∞) — the same reason row E13 rejected
  lifted-Bessel moments for `compute_eta_from_model`.

So moments come from the source family's closed forms, through a
**tail-split** hook that represents possibly-infinite moments without
materializing `0·inf`:

```python
def _divergence_eta(self) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Exact (eta_fin, m, v) with η = eta_fin + m·v in gauge coordinates.

    m ≥ 0 is the one possibly-divergent scalar moment (may be jnp.inf);
    v is its structural direction in the gauge t-layout. At most one
    moment can diverge (a source sits on at most one GIG boundary).
    """
```

Tier 1 gains one pure sibling (the existing `kl_divergence_from_psi`
is untouched):

$$
\mathrm{KL} = \psi(\theta_q) - \psi(\theta_p)
- \Delta\theta^\top \eta_{\mathrm{fin}} + m \cdot A,
\qquad A = \max(-\Delta\theta^\top v,\, 0),
$$

with a double-`jnp.where` masking `m` when A = 0 (F7). The coefficient
A is provably nonnegative and has closed form — for a Gamma-boundary
source (VG):

$$
A = \tfrac{b_q}{2}
  + \tfrac{1}{2}(\mu_p - \mu_q)^\top \Lambda_q (\mu_p - \mu_q),
$$

and symmetrically $A = a_q/2 + \tfrac12 (\gamma_p - \gamma_q)^\top
\Lambda_q (\gamma_p - \gamma_q)$ for the InverseGamma boundary. So
KL = +∞ **exactly when the infinite moment couples to a nonzero chord
coefficient**: VG(α ≤ 1) vs any b_q > 0 target or shifted μ is honestly
infinite, while two VGs with identical (μ, Σ) differing only in (α, β)
have A = 0 and stay finite — the mathematically correct extended-real
semantics. Public expectations use exact moments. EM reconstructs its running statistics
using [finite reference moments](em_framework.md#prior-moment-reconstruction-e13).

Per-family η overrides: Gamma/InverseGamma closed forms with the split
(unfloored, honest ±∞ pole); InverseGaussian inherits the interior GIG
Bessel path; GIG gets a degenerate-aware split mirroring its ψ branches
(so hand-built boundary GIGs work); `JointNormalMixture` gets one base
assembly from `subordinator()._divergence_eta()` plus the normal block —
the split integrates the density-ratio chord before multiplication by the tail
moment. Individual public statistics also require absolute integrability of
the Gaussian noise terms.

Verified end-to-end against quadrature: KL(VG ‖ GH) = 0.1047209744,
KL(GH ‖ VG) = 0.0878955379, KL(Gamma(2.5, 1.5) ‖ InvGamma(3, 2)) =
0.4799889676 — all exact through the gauge formulas.

### 5.4 Reconciliation with the Simplicity row

The design.md Simplicity paragraph ("special cases must use their own
analytical formulas rather than routing through GH") binds
per-observation hot paths — densities and estimators — where the
special-case forms are strictly better. It does not bind divergences:
off the sub-manifold the special-case ψ is not "less optimal", it is
**undefined** (§ 5.1), so the gauge ψ is the only correct coordinate
system. At the boundary the GIG degenerate branch *is* the special-case
closed form (Gamma–Gamma through the gauge evaluates the identical
`gammaln(α) − α log β` expression), so nothing closed-form is routed
through approximating machinery. The row's spirit survives in the η
sourcing, where lifted-Bessel moments are explicitly rejected.

### 5.5 Arena synthesis note

Three candidates (Fable, Sol xhigh, Grok families) converged on
unconditional lift + Tier-2 ownership + exact η + `boundary_eps = 0` —
strong consensus on the shape. Base: the Fable candidate (gauge
concept, tail-split η, Tier-1 KL sibling with the A ≥ 0 coefficient —
the only candidate whose infinity semantics survive the
zero-chord-coefficient edge). Grafts: friendly `ValueError` on
dimension mismatch within a gauge, and preserving the public Tier-2
override contract (both from the Sol candidate); "ambient family"
prose terminology (Grok candidate). Rejected: a per-class
`_native_divergence_is_faithful` boolean with a native fast path for
affine same-family pairs (second source of truth re-encoding the
affineness criterion; measured accuracy gain nil — the degenerate
branch is formula-identical, and divergences are diagnostics, not hot
paths); blanket `any(~isfinite(η)) → +inf` (wrong for the
zero-coefficient edge); raising on all cross-family pairs (turns
measured-exact comparisons into errors); quadrature/MC fallbacks
(slow, non-JIT, unnecessary).

Out of scope, deliberately: marginal-of-X divergences (intractable;
the joint upper-bound semantics of `NormalMixture` delegation are
retained), factor-mixture divergences (no joint EF layer),
gradient semantics of an infinite KL (documented as undefined),
`boundary_eps` plumbing.

---

## 6. Cross-References

- Architecture surface: `../ARCHITECTURE.md` § *Exponential Family Core*.
- η→θ optimization for GIG: `solvers_and_bessel.md`.
- Tech notes: `../tech_notes/gig_eta_to_theta.md`,
  `../tech_notes/bessel_implementations_survey.md`,
  `../tech_notes/jax_overhead_diagnosis.md`,
  `../tech_notes/distribution_conversions.md` (lift/projection duality,
  boundary_eps rationale).
- Historical / archived rationale: `../archive/design/log_partition_triad.md`,
  `../archive/design/solver_redesign.md`.
