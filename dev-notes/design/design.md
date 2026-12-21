# normix Design

> **What this file is.** Design philosophy + the canonical
> decision table. Topical rationale lives in the sibling files listed
> in `index.md`.
>
> **What this file is not.** A duplicate of `../ARCHITECTURE.md`.
> The module hierarchy, distribution storage table, and constants
> table are in ARCHITECTURE; design decisions and their *why* are
> here.

---

## Philosophy

Priority: **Elegance > Numerical efficiency & robustness > Mathematical
clarity > Simplicity.**

- **Elegance.** Reading and using normix should be enjoyable. Code,
  mathematics, documentation, and agent instructions are all part of
  this. Think in high-level abstractions — modules, base classes,
  object hierarchies — and optimise for long-term maintainability.
  When a new feature feels like it needs a quick-fix function, ask
  whether the underlying design should be refactored instead.
- **Numerical efficiency & robustness.** normix targets the same
  standard as professional scientific-computing libraries: exploit
  Cholesky structure, `assume_a` flags for triangular / PSD solves,
  log-space arithmetic where magnitudes vary widely, cancellation-free
  quadrature for `log_kv`, etc.
- **Mathematical clarity.** Maintain a clean correspondence between
  symbols and code variables ($\theta \leftrightarrow$ `theta`,
  $\eta \leftrightarrow$ `eta`, $\psi \leftrightarrow$
  `log_partition`). Avoid ad-hoc notation in docstrings or theory
  docs.
- **Simplicity.** All else equal, simpler is better. Removing
  something for equal-or-better results is a simplification win.
  But simplicity must not sacrifice the higher-priority concerns.
  Routing a closed-form special case (NIG, VG, NInvG) through a
  general-case implementation (GH) is **not** simpler — it is
  mathematically more complex and numerically wasteful.

`eqx.Module` is a frozen dataclass that is automatically a JAX pytree.
Distributions are mathematical objects → immutable matches semantics;
no batch norm, no running averages, no `_fitted` flags. Parameter
updates go through `eqx.tree_at` or the `replace(**)` facade.

---

## Core Dependencies

| Package | Role |
|---|---|
| `jax` | Array computation, autodiff, JIT, vmap |
| `equinox` | Pytree-based modules (immutable, filterable) |
| `jaxopt` | L-BFGS and BFGS for JAX solves with reparameterized bounds |
| `numpy` | Array host; CPU triad / scipy interop |
| `scipy` | CPU triad / numpy interop; `kve` is a Bessel *test* oracle |
| `matplotlib` | optional (`plotting` extra; notebooks) |

Module-level functions are forbidden. Distribution behaviour lives on
the class as `@classmethod` or `@staticmethod`.

---

## Decision Table

Generated from `dev-notes/decisions/` with `uv run --frozen python scripts/generate_adr_index.py`.

> One row per design decision. Subsystem detail and rationale are
> linked from the right column.

### Foundational

| # | Decision | Choice | Why / Detail |
|---|---|---|---|
| F1 | [Base module](../decisions/F1-base-module.md) | `eqx.Module` (not Flax NNX) | Immutable matches math; no mutable state |
| F2 | [Parametrizations](../decisions/F2-parametrizations.md) | One class, three constructors | `from_classical`, `from_natural`, `from_expectation` — see `exponential_family.md` |
| F3 | [Autodiff](../decisions/F3-autodiff.md) | Default to `jax.grad` on `_log_partition_from_theta`. Preserve forward and reverse differentiation under [BC7](exponential_family.md#autodiff-at-distribution-boundaries-bc7). | S10 keeps frozen quadrature for `log_kv` without a `custom_jvp`. [PR #113](https://github.com/xshi19/normix/pull/113) replaced the GIG ratio and finite-difference gradient from [PR #23](https://github.com/xshi19/normix/pull/23) with one `log_kv_moments` evaluation. See `exponential_family.md` § 2.3. |
| F4 | [Triad classmethods](../decisions/F4-triad-classmethods.md) | `_grad_log_partition`, `_hessian_log_partition`, plus CPU triad | `exponential_family.md` § 2 |
| F5 | [Unbatched core](../decisions/F5-unbatched-core.md) | `log_prob(x)` for single obs | Clean; batch via `jax.vmap` |
| F6 | [Constraints](../decisions/F6-constraints.md) | Constructor clamps where specified. **Clamp clause superseded by [BC3](exponential_family.md#constructor-constraints-bc3)** on 2026-12-13 by Xiang Shi (owner, session-reported, no durable source). Applies only to unmigrated code until its repair lands. | EF-06 remains active. GIG `from_natural` rejects positive natural rate coordinates with `eqx.error_if`. [Original rationale](exponential_family.md#43-constraints-handling) |
| F7 | [`jnp.where` over `lax.cond` in log-partition](../decisions/F7-log-partition-branching.md) | `jnp.where` | Compatible with `vmap`. Guard discarded inputs (BC1). The selected formula must preserve the supported derivatives under [BC7](exponential_family.md#autodiff-at-distribution-boundaries-bc7). |
| F8 | [Precision](../decisions/F8-precision.md) | float64 throughout | Bessel and EM convergence require it. See [BC2](exponential_family.md#rate-precision-bc2). |
| F9 | [Numerical constants](../decisions/F9-numerical-constants.md) | Centralised in `utils/constants.py` | No scattered magic numbers |
| F10 | [Module-level functions](../decisions/F10-module-level-functions.md) | **forbidden**; classmethods or staticmethods | Keeps the interface on the class |
| F11 | [Concentration $\sqrt{ab}$](../decisions/F11-concentration.md) | $\omega$, not $\eta$ | Scale is $\delta=\sqrt{b/a}$. $\eta$ stays $\nabla\psi$. Docs and notes only; no code identifier. xshi-math and `gradient_fitting_comparison.md` already use $\omega$. Rejected: keep $\eta$ for $\sqrt{ab}$; rename varentropy's $z$ to $\omega$. Authority: match the xshi-math page. Reopen if that page changes the symbol. `tech_notes/gig_concentration_symbol.md`. |

### Numerical boundaries

Xiang Shi (owner) authorized BC1–BC6 on 2026-12-13 (session-reported, no durable source).
The owner authorized BC7 on 2026-12-19 (session-reported, no durable source).
Enforcement starts with the baseline. The repair PRs migrate existing implementations.

| # | Decision | Choice | Why / Detail |
|---|---|---|---|
| BC1 | [Rules A, B and C](../decisions/BC1-rules-a-b-and-c.md) | Preserve inputs. Bound each asymptotic switch and derivative. Classify the original parameters once. For finite off-domain parameters, $\psi=+\infty$ and normalized moments and Fisher entries are NaN. MD1 stands. | [Contract, evidence and alternatives](exponential_family.md#numerical-boundary-contract-bc1) |
| BC2 | [Rate representation](../decisions/BC2-rate-representation.md) | Float64 only. Allow exact zero where valid and positive rates at least `finfo(float64).tiny`. Reject positive subnormal rates on both backends. NB-12 stands. | [Precision and open float32 question](exponential_family.md#rate-precision-bc2) |
| BC3 | [Strict constructors](../decisions/BC3-strict-constructors.md) | Supersedes the F6 clamp clause. Preserve valid values exactly. Reject invalid inputs eagerly or with traced `eqx.error_if`. Model bounds belong in the M-step with binding counts. | [Scope and transition](exponential_family.md#constructor-constraints-bc3) |
| BC4 | [Gamma mode](../decisions/BC4-gamma-mode.md) | Return zero by endpoint convention for $0<\alpha\le1$, including the GIG Gamma face. | [Mode and grid seeds](exponential_family.md#gamma-mode-bc4) |
| BC5 | [Boundary review](../decisions/BC5-boundary-review.md) | One normix-owned `normix-boundaries` skill with pointers in `AGENTS.md` and `REVIEW.md`. | [Enforcement and review](exponential_family.md#boundary-review-bc5) |
| BC6 | [GH `regularize_a_eq_b`](../decisions/BC6-gh-regularize-a-eq-b.md) | Extend R4 on exact faces. Return the model unchanged when one rate is zero. Implementation pending B3. | [Rescaling on faces](em_framework.md#gh-faces-bc6) |
| BC7 | [Boundary autodiff](../decisions/BC7-boundary-autodiff.md) | Preserve tangential and inward derivatives in the original coordinates. Check both differentiation modes through each supported order. | [Autodiff at distribution boundaries](exponential_family.md#autodiff-at-distribution-boundaries-bc7) |
| BC8 | [Autodiff at divergent poles](../decisions/BC8-divergent-pole-autodiff-scope.md) | Where no finite linearization exists, preserve defined restricted derivatives and analytic inward limits. Never silently replace a promised divergent one-sided derivative with zero. | For GIG $(p,a,b)=(1.5,2,0)$, the log-partition has $\partial_{pb}\psi=2$ and $\partial_{ab}\psi=-1/2$, while $\partial_{bb}\psi$ tends to $+\infty$. See [BC7.5](exponential_family.md#autodiff-at-distribution-boundaries-bc7). |

### Moment and density-power domains

| # | Decision | Choice | Why / Detail |
|---|---|---|---|
| MD1 | [Non-existent moments / density powers](../decisions/MD1-moments-and-density-powers.md) | Public API returns `+∞` via `jnp.where` (not raise, not meromorphic `Γ`, no EM reference substitution). Guard `log_density_power`, not a blanket inf on `renyi`. Mixture mean/cov/kurtosis split on `γ=0` so `0·∞` is not NaN. | InverseGamma: `E[Y^k]<∞` iff `k<α`; mean `α>1`; var `α>2`. Rényi: `R(q)=+∞` when `qθ∉Θ` (Gamma: `q(α-1)+1>0`; InverseGamma: `q(α+1)-1>0`); `H_q=R(q)/(1-q)` supplies the sign. NInvG Student-t (`ν=2α`, `γ=0`): mean for `α>1/2`, cov for `α>1`; Cauchy mean is `+∞`, not `μ`. VG (Gamma subordinator) has all positive moments of `Y`. Closed-form `mean`/`var` are not routed through `raw_moment`. |
| MD2 | [GIG expectation-domain boundary](../decisions/MD2-gig-expectation-domain.md) | Require finite $(\ell,m_-,m_+)$, positive reciprocal/forward moments, $m_-m_+>1$, and $-\log m_-<\ell<\log m_+$. Eager violations raise before solving; traced violations return a NaN model and derivative. | Equality is a point-mass limit, outside the regular interior. These conditions are necessary, not sufficient; finite-moment Gamma/InverseGamma limits may satisfy them strictly. Keep the check at the public constructor, outside the Newton kernel. [Policy and tests](../archive/investigations/2026-09-05/numerics-followup.md#92-gig-target-domain-boundary). |
| MD3 | [Consistent moment existence and boundary conditional moments](../decisions/MD3-consistent-moment-existence-and-boundary-conditional-moments.md) | Require equivalent embeddings to agree on moment existence component by component (B1). Use the same exact boundary conditional moments on JAX and CPU (B2). | The [mixture moment conditions](../../docs/theory/gh.md#moments) depend on the drift. The [conditional law](../../docs/theory/em_algorithm.md) determines which posterior statistics remain finite. |


### Mixtures

| # | Decision | Choice | Why / Detail |
|---|---|---|---|
| M1 | [Mixture design](../decisions/M1-mixture-design.md) | Joint + Marginal classes | Joint **is** an EF, marginal is not — `mixtures.md` § 1 |
| M2 (D2) | [Joint public API](../decisions/M2-joint-public-api.md) | Public `ExponentialFamily` exports; `log_prob` on flat `concat(x,[y])` | `mixtures.md` § 2 |
| M3 (D3) | [`MultivariateNormal`](../decisions/M3-multivariate-normal.md) | Full `ExponentialFamily` with analytical η ↔ θ | `exponential_family.md` § 4.1 |
| M4 | [Factor analysis](../decisions/M4-factor-analysis.md) | **Sibling** of `NormalMixture`, not subclass | 10-stat complete data; Woodbury — `mixtures.md` § 6 |
| M5 | [`from_expectation` η→model](../decisions/M5-from-expectation.md) | Canonical map on both layers; closed-form pytree path + Bregman fallback | `mixtures.md` § 5 |
| M6 | [Parameter facade](../decisions/M6-parameter-facade.md) | `replace(**)` on `NormalMixture`; subordinator forwarders per subclass | `mixtures.md` § 4 |
| M7 | [`DispersionModel` ABC](../decisions/M7-dispersion-model-abc.md) | **deferred** | Only two storage variants today — `mixtures.md` § 6.5 |
| M8 | [Convergence diagnostic on FA $F$](../decisions/M8-factor-convergence-diagnostic.md) | Compare $\Sigma = F F^\top + \mathrm{diag}(D)$, not $(F, D)$, in `em_convergence_params()` | $F$ is gauge-only; Aitken stop is on $\ell_n$ — `em_framework.md` § 2.1 |
| M9 | [Dense Student-t](../decisions/M9-dense-student-t.md) | `JointStudentT` and `StudentT` share only the location and scatter machinery with the skew families. | Bounded ECM and scalar projections use four finite expectation blocks for all $\nu>0$. [Decision and alternatives](mixtures.md#dense-student-t-m9). |

### EM and η-update rules

| # | Decision | Choice | Why / Detail |
|---|---|---|---|
| E1 | [EM separation](../decisions/E1-em-separation.md) | Model + Fitter (GMMX-style) | `em_framework.md` § 1 |
| E2 | [EM return value](../decisions/E2-em-return-value.md) | `EMResult` (not bare model) | Diagnostics, timing, optional LL trace |
| E3 | [Convergence criterion](../decisions/E3-convergence-criterion.md) | Aitken remaining gap of mean log-likelihood $\ell_n$ (nats/obs): stop when $\ell_\infty-\ell_{t+1}<\mathtt{tol}$. $\ell_n(\theta_t)$ from E-step conjugacy (`BesselMoments.log_k`); `EStepResult(eta, log_lik)` — not a field of `NormalMixtureEta`, not a model cache. Hybrid-RMS `_param_change` on `em_convergence_params()` is a diagnostic in `EMResult.param_changes`. Same criterion for all regularisations. MCECM uses the first E-step of the cycle. Incremental: no Aitken stop. **Supersedes** parameter-change-only (subordinator excluded; LL diagnostic). | Unit-free; 2026-09-05 review VG false stop at $\alpha\approx 1.59$. Parameter-change stop: `e516372`. Hybrid-RMS-as-stop: [PR #75](https://github.com/xshi19/normix/pull/75). Aitken stop: [PR #117](https://github.com/xshi19/normix/pull/117). `em_framework.md` § 2.1; `../tech_notes/em_gpu_profiling.md` |
| E4 | [Fitter classes](../decisions/E4-fitter-classes.md) | `BatchEMFitter` + `IncrementalEMFitter` (D1) | Replaces obsolete `OnlineEMFitter` / `MiniBatchEMFitter` |
| E5 | [η-update rule abstraction](../decisions/E5-eta-update-rules.md) | Two layers: `EtaUpdateRule.__call__` + `AffineRule.weights` | Future ML-style predictors plug in; `em_framework.md` § 3 |
| E6 | [`EtaUpdateRule`](../decisions/E6-eta-update-rule.md) | `eqx.Module` (not plain ABC) | Hyperparams are JAX leaves — JIT-compatible, differentiable |
| E7 | [`affine_combine` weight forms](../decisions/E7-affine-combine-weights.md) | scalar / stats-shape pytree / callable | Per-field shrinkage, custom linear ops; `em_framework.md` § 3.1 |
| E8 | [`Shrinkage`](../decisions/E8-shrinkage.md) | Combinator wrapping any base rule (replaces `ShrinkageUpdate`) | `em_framework.md` § 4 |
| E9 | [Sufficient statistics](../decisions/E9-sufficient-statistics.md) | Pytree (`NormalMixtureEta`, `FactorMixtureStats`) in **theory order**; private GIG pack/unpack helpers in `fitting/eta.py` | First 6 fields shared across families. GIG arrays keep log/inverse/forward order; adapters preserve both contracts (Option C). `em_framework.md` § GIG statistic conversion |
| E10 | [`lax.scan` EM](../decisions/E10-lax-scan-em.md) | Both backends JAX, low verbosity, no `eta_update` | JIT-friendly; otherwise Python loop |
| E18 | [Batch observation weights](../decisions/E18-batch-observation-weights.md) | Optional `sample_weight` normalized to sum to one; weighted sufficient statistics, conjugacy mean LL, centering, and initialization. Count-dependent eta rules receive $n_{\mathrm{eff}}=(\sum w)^2/\sum w^2$; relative `Shrinkage.tau` stays unchanged. `None` retains the original reductions. Incremental EM is unchanged. | Extends E3/E16/E17 without changing loop or backend selection. Owner task, 2026-11-15, session-reported, no durable source. [Scope, alternatives, evidence, reopening](em_framework.md#weighted-batch-em-e18). |
| E11 | [Cold vs warm η→θ](../decisions/E11-cold-vs-warm-starts.md) | `from_expectation(theta0=None)` defaults to `jnp.zeros_like(eta)`; instance `fit` uses `natural_params()` | GIG overrides cold start with multistart |
| E15 | [Default likelihood fitter](../decisions/E15-default-likelihood-fitter.md) | EM + constrained Bregman $\eta\to\theta$. No first-class Adam / L-BFGS NLL fitter. | Interior GIG: L-BFGS+softplus matches `fit_mle` at $\sim 5$–$14\times$ cost; Adam lags. Degenerate GIG: NLL methods collapse $b\to 0$; η-rescaling does not. GH $d=2$: EM matches L-BFGS NLL, $\sim 10$–$25\times$ faster. The old claim "`log_kv` $\partial_\nu$ is not the blocker" was true only for CPU first-order FD away from seams; Hessians were wrong on every path (S10). Fitter decision unchanged. Reopen if a caller must co-optimise NLL with non-normix parameters, or if a full E-step is infeasible (streaming). Then expose `nll(params, X)`, not an optimiser. Public: `../../docs/design/why_not_gradient_descent.md`. Internal: `../tech_notes/gradient_fitting_comparison.md`. |

### EM numerical robustness (VG inverse-moment / unbounded-likelihood)

| # | Decision | Choice | Why / Detail |
|---|---|---|---|
| E12 | [Posterior-GIG map](../decisions/E12-posterior-gig-map.md) | One `_posterior_gig_params` / `_floored_posterior_gig_params` pair per hierarchy via `subordinator().to_gig()`; 8 subclass overrides deleted (R2) | Same conjugacy in GIG coordinates for all four families; single `B_POST_FLOOR` chokepoint, applied only when the prior GIG scale is exactly zero. Positive scales remain unchanged. [Audit correction and tiny-scale evidence](em_framework.md#posterior-floor-scope-e12). `../tech_notes/vg_em_inverse_moment_singularity.md` § 7 |
| E13 | [Prior moment reconstruction](../decisions/E13-prior-moment-reconstruction.md) | **2026-11-29, Xiang (session-reported).** Public VG/NInvG moments are exact. At $\alpha\le1$ EM replaces only the divergent mixing moment by $\max(11\beta/\alpha,\,\beta\exp(-\psi(\alpha)))$ for running statistics and model-based shrinkage. The traced M-step guard and shared subordinator weight from 2026-11-28 still apply. | The 2026-11-27 same-family reference moved incremental shapes toward 1.1. The earlier B2 floor could reverse the normal update. See [the dated evidence and alternatives](em_framework.md#prior-moment-reconstruction-e13). |
| E14 | [VG unbounded likelihood](../decisions/E14-vg-unbounded-likelihood.md) | Opt-in `fit(alpha_min=…)` clamps the Gamma shape (`ghyp` fix-λ analogue); VG-only, default `None` = no change (F4) | The b_post floor keeps EM *finite* but not *bounded*: for `α ≤ d/2` the VG density diverges at `x=μ`. `alpha_min` restricts the estimand. Threaded as a static `m_step_kwargs` entry; resolves `'density'`→`d/2+ε`, `'inverse_moment'`→`d/2+1+ε`. The margin $\varepsilon=$ `ALPHA_MIN_MARGIN` is 0.1 in both policies. VG alone needs it (unique `b=0` family); NInvG/NIG/GH have prior `b>0`. `tech_notes/vg_em_inverse_moment_singularity.md` § 5 |
| E16 | [Large location, support, invalid MLE](../decisions/E16-large-location-support-invalid-mle.md) | Centering is preprocessing in `fit`: subtract the sample mean, add it back to μ. Reopened 2026-11-20: statistics carry an explicit `origin`; their location fields refer to $X-\mathrm{origin}$. The M-step restores it after reconstructing Σ. The same shift is applied in batch and incremental EM, including the factor model. Shrinkage targets are translated by their recorded origin, without equality-based inference. `compute_eta_from_model` and E-step aggregation store $(s_4,s_5,s_6)$ about μ when $\varepsilon\|\mu\|^2|E[1/Y]| >$ `MOMENT_CANCEL_ATOL`, because a float64 uncentered $s_6$ has already lost Σ. Positive-support `log_prob` evaluates $t$ at a masked $x>0$, then selects $-\infty$ for $x<0$ and the one-sided limit at $x=0$; `cdf` is 0 for $x\le 0$ with the same double `where`. `fit_mle` raises `ValueError` for empty, non-finite, $x\le 0$, $n=1$, and constant data (Jensen gap 0) on a concrete sample; under `jit`/`vmap` the check is skipped. | Supersedes the implicit-origin clause: the old Γ(3,2), μ=$10^8$, γ=0.3, Σ=1 roundtrip returned μ=0. Owner explicitly authorized reopening E16; [counterexample, scope, alternatives](em_framework.md#explicit-statistic-origins-e16). `SIGMA_REG` cannot restore cancelled digits. $\gamma=0$ stays positive definite at $\Sigma\approx 10^{-8}$ and would otherwise report success. Translating an about-μ store by the sample mean writes $s_1 cc^\top$ back into $s_6$ ($\Sigma\sim 10^{15}$, `diverged=False`). A caller who passes already-accumulated uncentered statistics into the M-step is out of scope. Unknown `backend` strings: superseded by E17. |
| E17 | [Host checks and inner-solver status](../decisions/E17-host-checks-and-inner-solver-status.md) | Concrete `fit` data must be non-empty and finite (`BatchEMFitter` and `IncrementalEMFitter`). A dense fit without a scatter prior warns when $n \le d$ for $n$ positive-weight observations in $d$ dimensions ([NB-06](em_framework.md#scatter-support-e17)). A traced sample skips the check. `backend`, `e_step_backend`, and `m_step_backend` accept only `'jax'` and `'cpu'`; any other string raises `ValueError` at the public boundary (not inside a jitted Newton loop). `Gamma.from_expectation` rejects a concrete η unless it has length 2, is finite, has $E[X]>0$, and has $E[\log X] < \log E[X]$. A traced η skips that Jensen check. `EMResult.solver_failed` is separate from `diverged`. A non-finite subordinator after the M-step sets `solver_failed` and keeps the last finite model. On the Python loop, `SolverDidNotConverge` or `ValueError` does the same. A CPU GH warm GIG solve that raises either exception propagates to that handler, in both full and factor GH. Every other exception propagates out of EM. A finite GIG outside the clamp still falls back to the previous subordinator and is not a failure. NB-05 (2026-12-07, session-reported) removed the inner catch that had kept the previous GIG and let EM continue. | Silent NaN models and an unknown backend that meant JAX hid failed solves (2026-09-05 review, items 4.2, 4.3, 7.3, 7.4). The digamma loop stays unchecked so `jit` of a valid η still traces. [GH exception scope](em_framework.md#gh-exception-scope-e17). |

### Covariance regularisations (after each M-step)

| # | Decision | Choice | Why / Detail |
|---|---|---|---|
| R1 | [`'none'`](../decisions/R1-none.md) | Identity (default) | Don't move the model |
| R2 | [`'det_sigma_one'`](../decisions/R2-det-sigma-one.md) | $\|\Sigma\| = 1$ — classical GH convention | `em_framework.md` § 5 |
| R3 | [`'det_sigma_x'`](../decisions/R3-det-sigma-x.md) | $\log\|\Sigma\| = \log\|\Sigma_0\|$, captured at the start of `fit` | Aligns GH / FactorGH display with VG / NInvG / NIG when comparing fits |
| R4 | [`'a_eq_b'`](../decisions/R4-a-eq-b.md) | For positive rates, rescale GIG so $a = b = \sqrt{ab}$ (orbit invariant); NIG: $\mu_{IG} = 1$; no-op for VG / NInvG / MVN. See BC6 for exact GH faces. | `em_framework.md` § 5.2 |
| R5 | [`_rescale` / `_build_rescaled` pattern](../decisions/R5-rescale-and-build-rescaled.md) | Marginal handles Σ, γ; subclass `_build_rescaled` handles subordinator | `em_framework.md` § 5.3 |

### Solvers and Bessel

| # | Decision | Choice | Why / Detail |
|---|---|---|---|
| S1 | [Bregman divergence](../decisions/S1-bregman-divergence.md) | Generic `f` (not `log_partition_fn`) | Decouple optimization from EFs — `solvers_and_bessel.md` § 1 |
| S2 | [Solver interface](../decisions/S2-solver-interface.md) | `grad_fn` + `hess_fn` (both θ-space) — solver applies chain rule | Distributions never see φ-space. All CPU starts, including the final retry, retain both callbacks; [audit regression](solvers_and_bessel.md#multistart-retry-callbacks-s2). |
| S3 | [Newton implementation](../decisions/S3-newton-implementation.md) | Hand-rolled `lax.while_loop`; module-level JIT cache | No JAX library has Newton minimizer with custom Hessian |
| S4 | [Multi-start](../decisions/S4-multi-start.md) | Cached JAX `lax.while_loop`: ordered starts, first finite converged result; lowest finite objective if none converges. Python `for` over all CPU starts. | Avoid solving every seed after convergence; applies to Newton, L-BFGS and BFGS. [Cold-start evidence](../archive/investigations/2026-09-05/numerics-followup.md#round-5-cold-start-performance). |
| S5 | [GIG η→θ](../decisions/S5-gig-expectation-inversion.md) | η-rescaled; constructor defaults to `jax/newton`, with cached warm starts and an interior InverseGaussian seed first for cold starts. CPU cold starts use L-BFGS-B. | Balance moment units before inversion. JAX cold starts preserve S11 traceability without evaluating all 15 seeds. Execution placement follows S9. Rejected: accelerator `pure_callback` offload ([PR #141](https://github.com/xshi19/normix/pull/141) [closing comment](https://github.com/xshi19/normix/pull/141#issuecomment-6297078498)). Masked `fori_loop` multistart (`perf/gig-gpu-latency-b`, same PR body) timed out; inconclusive. Current multistart is `lax.while_loop`. Supersedes `cpu_legacy` through `normix_numpy` (`cd32363`, removed in `6e650ae`; [PR #16](https://github.com/xshi19/normix/pull/16), [PR #22](https://github.com/xshi19/normix/pull/22)). The JAX GIG solve jaxpr must contain no host-callback primitives. `tests/test_no_host_callbacks.py` enforces that ([PR #149](https://github.com/xshi19/normix/pull/149), `b90c2c5`). `solvers_and_bessel.md` § 2.2 and § 4.1. |
| S6 | [`BregmanResult` typing](../decisions/S6-bregman-result-typing.md) | Loose `Any` for scalars | Survives `lax.scan` carries |
| S7 (D4) | [`jaxopt` migration](../decisions/S7-jaxopt-migration.md) | Keep JAXopt for JAX-native L-BFGS and BFGS. | Upstream ended maintenance. The import filter suppresses its maintenance warning. For the migration options see `exponential_family.md` § 4.2 |
| S8 | [Bessel](../decisions/S8-bessel.md) | Single moment-quadrature kernel, JAX and numpy backends (S10); `backend='jax'\|'cpu'` API unchanged | `kve` overflow fallback was also wrong. `kve` is a test oracle. TFP `log_bessel_kve` rejected: segfaults on extreme GIG $(v,z)$; TFP 0.25 is incompatible with JAX ≥ 0.9.1 ([PR #12](https://github.com/xshi19/normix/pull/12), `9ebfe3b`, `../tech_notes/tfp_bessel_crash_investigation.md`). `pure_callback` to `scipy.kve` superseded (`ca70328`, `5fc7a27`, removed in `3fd1385`). `solvers_and_bessel.md` § 3.1 and § 4.1. |
| S9 | [Hybrid backend](../decisions/S9-hybrid-backend.md) | Explicit `backend='cpu'` hybrid; `backend='jax'` preserves caller-selected JAX execution | Quad forms stay in JAX; the selected CPU path handles Bessel and GIG inversion. CPU E-step under S10 is ~18× slower than AMOS `kve` on $N=2552$; Newton iterations / LL do not regress. `_fit_defaults` changes belong to DEC-3. [Superseded `kve` callback; rejected #141 offload; masked-loop timeout](solvers_and_bessel.md#s9-backend-decisions). TFP rejection is S8. |
| S10 | [Bessel derivative oracle](../decisions/S10-bessel-derivative-oracle.md) | Centered whole-line GL kernel; geometry frozen under `stop_gradient`; `log_kv_moments → BesselMoments`; GIG $\eta,H$ = affine image of one bundle. No regimes, no `custom_jvp`, no FD. `cov` = centered Gram; argument jets from $w=2\sinh(u_0+x/2)\sinh(x/2)$ (not from `cov`). $\kappa-\nu=z(z/(\kappa+\lvert\nu\rvert))$. Newton: relative Tikhonov $\lambda\,\mathrm{tr}H_\theta/n$ on the Fisher, then $J^\top(\cdot)J$ (no $\sum_i(g_\theta)_i\nabla^2\theta_i$). Unit Armijo step with $8\varepsilon\max(\lvert f_0\rvert,1)$ rounding allowance; else adaptive LM $\mu=\lVert g_\phi\rVert_\infty$ on $H_\phi$ only (eight full-step trials, then at most one backtrack). Skip the step and line search when the pre-step residual meets tolerance. Stop on the bound-projected residual of $g_\theta$ (drop a component a finite bound blocks); report $\lVert g_\theta\rVert_\infty$. | Supersedes nested `lax.cond` regime selection (`9346ad6`); [PR #113](https://github.com/xshi19/normix/pull/113) removed that kernel. Three FD stencils sampled shifted orders across seams → $L_{\nu\nu}=-600$ at GIG$(25,1,1)$. Ratio/θ-chain forms cancel at small $z$. Log-MGF `cov` reconstruction signed $L_{zz}$ at $(1/2,10^8)$. Verified $10^{-14}$–$10^{-16}$ on the mpmath table; $2z^2 L_{zz}=1$ at $\nu=1/2$ through $z=10^{12}$. Wall-time $\le 1.2\times$ vs `kve` missed (192 nodes required for the table contract; Hankel/Olver do not fire on SP500 E-step $z=O(1)$). `../tech_notes/bessel_moment_kernel.md`. Public: `../../docs/design/solvers_and_bessel.md` § 3. |
| S11 | [Implicit expectation inversion](../decisions/S11-implicit-expectation-inversion.md) | JAX numerical constructors attach one `ExponentialFamily._implicit_natural_params` rule: $H(\theta)d\theta=d\eta$, using the Hessian triad after a stopped primal solve. Diagonally equilibrated Cholesky; NaN derivatives for failed, active-bound, or numerically singular solutions. Gamma's shape projection follows the inverse. GIG cold-start Newton uses traceable multi-start seeds. CPU remains eager-only. | Optimizer loops and Python CPU seeds blocked reverse AD. Differentiating stationarity avoids optimizer-history derivatives and damping bias; equilibration preserves changes of units. No pseudoinverse is claimed for redundant coordinates. [Derivation and evidence](../archive/investigations/2026-09-05/numerics-followup.md#94-implicit-expectation-inversion). The JAX GIG solve jaxpr must contain no host-callback primitives. `tests/test_no_host_callbacks.py` enforces that ([PR #149](https://github.com/xshi19/normix/pull/149), `b90c2c5`; [`solvers_and_bessel.md`](solvers_and_bessel.md#s9-backend-decisions) § 4.1). |
| S12 | [Solver stop and CPU bounds](../decisions/S12-solver-stop-and-cpu-bounds.md) | `BregmanResult.num_steps` counts steps taken, as SciPy `nit` and jaxopt `iter_num` do. A one-step quadratic Newton solve reports 1. A start already inside `tol` reports 0. The outer Newton loop is `lax.while_loop` and stops on that pre-step check; the check itself is not a step. `reason` is an integer code, the same array type eager and traced: 0 `converged`, 1 `atol`, 2 `max_steps`, 3 `non_finite` (`_REASON_NAMES`). `converged` is `_inversion_converged` (traceable). `kkt_residual` is the free residual of $g_\theta$ (bound multipliers dropped). CPU BFGS and trust-exact honour box bounds by the φ map, with θ' and θ'' in closed form (exp: both equal θ; sigmoid: span·s·(1−s) and span·s·(1−s)·(1−2s); identity: 1 and 0). SciPy `gtol` applies to the φ-gradient; the KKT gate is acceptance. The trust-exact Hessian keeps $\sum_i (g_\theta)_i \theta_i''(\phi)$. CPU L-BFGS-B stays on native bounds. | Reporting `max_steps` on a short quadratic, and dropping `bounds` on CPU BFGS / trust-exact, made a failed or infeasible solve look successful (2026-09-05 review, items 3.3, 3.4). An eager Jacobian on every CPU callback made a warm GIG Newton several times slower. Supersedes the published "cpu bfgs: none" cell. |

### Conventions

| # | Decision | Choice | Why / Detail |
|---|---|---|---|
| C1 | [Class naming](../decisions/C1-class-naming.md) | `GeneralizedInverseGaussian` primary, `GIG` alias | Full name canonical; short alias for legacy code |
| C2 | [Cholesky factors](../decisions/C2-cholesky-factors.md) | always named `L_Sigma` | Single convention |
| C3 | [Sufficient statistics field naming](../decisions/C3-sufficient-statistics-field-naming.md) | descriptive (`E_inv_Y`, `E_X_inv_Y`, …) in theory order | Heterogeneous shapes, `tree.map` works naturally |
| C4 | [Workflow skills (pstack adoption)](../decisions/C4-workflow-skills.md) | `architect` (Phase B requires [independent external review](agent_instructions_design.md#external-review)), `interrogate` (Cursor Grok 4.7 lens reviewers, independent synthesis for cross-family reviews), `how`/`why` (single-agent), `tdd`, `unslop` (+ registers), `figure-it-out`; pinned shared principles with project attachments in `dev-notes/skill-overlays/`; `reflect` merged into `agent-maintenance` | Survey and verdicts (archived): `../archive/references/pstack_skills_review.md`; learnings promoted to `agent_instructions_design.md`; remaining loops/orchestrator work: `../plans/loops_and_orchestration.md`. In-repo model panels are retired. The consolidated `principles` skill was superseded on 2026-11-04; [attachment decision and authority](agent_instructions_design.md#attachment-decision-2026-11-04). Normix-owned skills live under `.agents/skills/` ([single skill directory](agent_instructions_design.md#single-skill-directory-2026-11-04)). |
| C5 | [Visual explanation skill (humanlayer `show-me`)](../decisions/C5-visual-explanation-skill.md) | Adapted `show-me` skill: smallest-view hierarchy; HTML last resort; Cursor-aware delivery (desktop Open in Browser, cloud screenshot bridge, no iOS HTML). Conversation-scoped artifacts — promote to `docs/` or `dev-notes/` if they should last. Codex delivery is C7. | Survey: `../references/humanlayer_skills_review.md`; skill: `.agents/skills/show-me/`; control-loop harvest: `../plans/loops_and_orchestration.md` |
| C6 | [JAX version for this repo](../decisions/C6-jax-version.md) | uv `constraint-dependencies`: `jax==0.9.1`, `jaxlib==0.9.1`. Published dep stays `jax>=0.4.38`. | Stops `uv lock --upgrade` / ASV from silently moving JAX. Not an ASV `matrix.req` axis. Bump the constraints on a deliberate upgrade. `../archive/plans/asv_benchmarking.md` |
| C7 | [Codex follow-up on agent instructions](../decisions/C7-codex-agent-instructions.md) | Functional comments are never delete candidates. A large comment diff uses one read-only Comment Sicko reviewer (Cursor `Task` + `grok-4.7-xhigh`; Codex agent `comment_sicko`, parent model, parent sandbox). Show-me on Codex uses a writable path and an ordinary link. Length caps live in `rule-authoring.mdc`. `figure-it-out` stays explicit-only. | `.agents/skills/no-comments/SKILL.md`; `.codex/agents/comment-sicko.toml`; `agent_instructions_design.md` § Host support. Subagents: https://learn.chatgpt.com/docs/agent-configuration/subagents |
| C8 | [Research notebooks](../decisions/C8-research-notebooks.md) | Two-tier Jupyter workspace. Scratch `.ipynb` stays gitignored. Preserved notebooks are jupytext percent `.py`. Published demos stay in `docs/tutorials/`. | marimo rejected for that scratchpad: no Cursor autocomplete. The preserved `notebooks/em_shrinkage_demo.py` stays. `../plans/docs_refactor.md` Phase 4; `../../notebooks/README.md`. [PR #66](https://github.com/xshi19/normix/pull/66). |

### 2026-07 review Phase 0 (DEC-1 … DEC-5)

> Decisions gating the [2026-07-12 review roadmap](../archive/plans/review_roadmap_2026-07-12.md)
> (archived — Phases 0–8 complete). Row IDs keep the roadmap's DEC-n names.
> Recorded 2026-07-20; implemented in Phases 3 (B1), 5 (E3), 6 (D1–D4), 8 (F1).

| # | Decision | Choice | Why / Detail |
|---|---|---|---|
| DEC-1 | [Divergence dispatch (gates B1)](../decisions/DEC-1-divergence-dispatch.md) | Tier 2 canonicalizes **both** operands into their *divergence gauge* — the ambient family whose ψ is faithful on the θ-chord (GIG for the subordinator tree, `JointGeneralizedHyperbolic` for the joint-mixture tree) — via hook `_divergence_lift()` (default `self`; sub-families reuse `to_gig()` / `to_joint_generalized_hyperbolic()` at `boundary_eps = 0`). Lifting is **unconditional**, not type-mismatch-triggered: same-family VG/NInvG pairs are wrong today too (curved embeddings). Mismatched gauges (e.g. MVN vs GH tree) raise `TypeError`; same gauge with different `d` raises `ValueError`. KL sources η_p from the source family's **closed forms** via the tail-split hook `_divergence_eta() → (eta_fin, m, v)` with η = eta_fin + m·v exact for finite and infinite m; Tier-1 sibling computes KL = ψ(θ_q) − ψ(θ_p) − Δθᵀeta_fin + m·A with A = max(−Δθᵀv, 0) and a double-`jnp.where` so +∞ appears **only** when the infinite moment couples to a nonzero chord coefficient. Never the E13 floor inside divergences. Public Tier-2 methods stay overridable; the hooks are the default extension points. | Same-family VG divergences are silently **zero** in the μ direction (H² measured 0.0 vs truth 0.081): the b=0 constraint θ₂ = −½μᵀΛμ is *curved* in θ, so VG's restricted ψ never reads θ₂ and Hellinger midpoints/KL chords lose that direction. Faithfulness criterion: **a sub-family ψ restriction is divergence-faithful iff its embedding is θ-affine** (NIG, Gamma, InvGamma, IG affine; VG, NInvG curved). Lifted H² is exact at `boundary_eps = 0` via GIG's degenerate ψ branch (≤ 1e-10 vs quadrature; ε > 0 would *add* error); boundary ∇ψ autodiff is garbage (E[1/Y] slot: 12896 vs truth 1.0), so ψ lifts but moments come from closed forms (E13 precedent). Full rationale + arena synthesis + measured targets: `exponential_family.md` § 5 |
| DEC-2 | [Computed-accessor spelling (gates D1, D2)](../decisions/DEC-2-computed-accessor-spelling.md) | **Method everywhere**: abstract `subordinator()` on `MarginalMixture`; `NormalMixture` forwards `self._joint.subordinator()`; `FactorNormalMixture` renames its field to `_subordinator` and returns it; the `_UnivariateNormalMixtureMixin` property is deleted (inherits the marginal method). `MultivariateNormal.sigma` property → `sigma()` method. | The joint/marginal accessor *constructs* a fresh subordinator per call and `sigma()` computes L Lᵀ — conventions avoid `@property` for computed values, so uniformity lands on the method spelling. An eqx field and a method cannot share a name, so the factor field goes private (mirrors `NormalMixture._joint`). Stored-parameter forwarders (`mu`, `gamma`, `alpha`, …) stay properties. `mixtures.md` § 4.1 |
| DEC-3 | [`fit()` defaults mechanism (gates D3)](../decisions/DEC-3-fit-defaults.md) | Classmethod `_fit_defaults() -> dict` per family, merged **under** user kwargs by the single base signature `MarginalMixture.fit(X, *, alpha_min=None, **fitter_kwargs)`; the three VG/NInvG/GH `fit` overrides are deleted. VG/NInvG: `{'e_step_backend': 'cpu'}`; GH: `{'e_step_backend': 'cpu', 'regularization': 'det_sigma_one'}`; base: `{}`. | One signature; `track_ll`, `eta_update`, `m_step_kwargs` become reachable on every family without dropping to `BatchEMFitter`; `BatchEMFitter.__init__` stays the single source of default values (base `fit` no longer re-lists them). `alpha_min` stays an explicit kwarg (needs `self.d` to resolve). `em_framework.md` § 1.1 |
| DEC-4 | [`finance/projection.py` placement (gates D4)](../decisions/DEC-4-finance-projection-placement.md) | **Delete** the module and `project_portfolio`; `model.project(w)` is the only spelling. | The function forwards to the method with zero added logic ("no wrapper that only forwards"). The finance plan's "start as a function, move into the core later" clause is resolved: `NormalMixture.project` landed in Phase D and is universally useful. Tutorials, user guide, tests, and `finance/__init__` update with D4 in roadmap Phase 6. |
| DEC-5 | [Quantile-table reuse (gates E3)](../decisions/DEC-5-quantile-table-reuse.md) | Frozen `QuantileTable(eqx.Module)` in `utils/rvs.py` — fields `u_grid`, `x_grid`; methods `cdf(x)`, `ppf(q)`, `rvs(n, seed)` — returned by `quantile_table()` on the PINV-backed distributions (`Univariate*` mixin, GIG, InverseGaussian). `build_pinv_table` stays the raw functional core; per-call `cdf`/`ppf` semantics unchanged (still stateless), repeated workloads hold the table. | Each `cdf`/`ppf` call today rebuilds a 4000-point Bessel-heavy table; modules are immutable (F1) so self-caching is out, but a small pytree table is jit/vmap-safe and closes over cleanly in scanned loops. Documented `(u_grid, x_grid)` tuple reuse rejected: no uniform accessor across GIG / IG / `Univariate*`, and it pushes `jnp.interp` bookkeeping (`left=0, right=1`) onto every caller. GIG's degenerate-regime `cdf`/`ppf` delegation is B4's concern and must not regress. `solvers_and_bessel.md` § 5.1 |

### Joint exponential family

| # | Decision | Choice | Why / Detail |
|---|---|---|---|
| JEF-1 | [Ambient moments for joint VG, NInvG, NIG](../decisions/JEF-1-joint-ambient-moments.md) | `expectation_params` is ambient $E[t]$ and `fisher_information` is ambient $\mathrm{Cov}[t]$, $t=[\log y, 1/y, y, x, x/y, \mathrm{vec}(xx^\top/y)]$. Assembled on `JointNormalMixture` from subordinator GIG-layout moments (`_gig_layout_eta`, `_gig_layout_cov`: Gamma and InverseGamma closed forms, InverseGaussian via its interior GIG embedding) plus the normal-conditional blocks. $+\infty$ where the moment does not exist. `_divergence_eta` still serves KL and calls the eta hook. EM, solvers, and Bessel are unchanged. Joint GH stays on the triad. | Restricted $\psi$ ignores the frozen slot, so $\nabla\psi_{\mathrm{ext}}=\nabla\psi_{\mathrm{GH}}-mv$ and the Hessian is indefinite for VG and NInvG. The subordinator's own 2-slot $\eta$ omits $E[1/Y]$ (Gamma), $E[Y]$ (InverseGamma), or $E[\log Y]$ (InverseGaussian). A `JointGeneralizedHyperbolic` lift has the same wrong $\eta$ and the same indefinite Hessian at $a=0$ or $b=0$ (the NIG lift is valid and is still not the source). |

### Finance

| # | Decision | Choice | Why / Detail |
|---|---|---|---|
| FIN-1 | [Diversification (ENB) shape](../decisions/FIN-1-diversification-enb.md) | Two concrete measures, no `DiversificationMeasure` ABC: `VarianceENB(torsion)` (Y-free, diagonalizes `model.cov()`; also `evaluate_covariance` for bare matrices) and `GeneralizedENB(risk, torsion)` (optional `scenarios`, quadrature by default; assembles $H_{r^2}=2\nabla r\nabla r^\top+2rH_r$ from **one** `value_grad_hess_w`, promoted to `RiskMeasure` as raising default). `Torsion` strategy ABC (`MinimumTorsion` closed-form $D{=}I$ default, `PCATorsion`; iterative unconstrained-$D$ MT deferred). Shared private core normalizes $p=d_kv_k^2/w^\top Hw$ (simplex by construction); `enb` is NaN on material indefiniteness or $r\le 0$. Result pytree `ENBResult(enb, p, risk, v, d, T, eigenvalues)`. Guards: legacy `LOG_EPS` entropy clamp (BC1 migration), relative `TORSION_SPECTRAL_FLOOR`; `HESSIAN_DAMPING` unused (bias). | Measure ABC has no polymorphic consumer and the two Y signatures honestly differ; `Torsion` has two polymorphic consumers. Amends the 2026-04 plan sketch. Arena synthesis: `../archive/plans/finance_architecture.md` § Phase F; theory corrections in `docs/theory/enb.md` / `generalized_enb.md`. |
| FIN-2 | [Degenerate mean-risk reachable set](../decisions/FIN-2-degenerate-mean-risk-reachable-set.md) | Truncated SVD of $B=L^{-1}M$, $M=[\mu\;\gamma\;e]$. Rank $=$ number of singular values above $\max(d,3)\,\varepsilon\,\sigma_{\max}$ (NumPy `matrix_rank` default on a $d\times 3$ matrix). On the reachable set $\mathcal{S}$ (dimension $r-1$), $w=L^{-\top}U_r S_r^{-1}V_r^\top c$ and $g=\lVert S_r^{-1}V_r^\top c\rVert^2$, equal to $\Sigma^{-1}MA^{+}c$ and $c^\top A^{+}c$. Off $\mathcal{S}$, `weights` / `dispersion` / the surface raise `ValueError` naming the coordinate of $M^\top w-c$ past `MEAN_RISK_REACH_ATOL` ($10^{-8}$). Infeasible targets have no portfolio solution. Feasible residuals were about $10^{-16}$. The symmetric target with $\tilde\gamma=0.1$ missed by 0.1, and the rank-one target with $\tilde\mu=0.05$ missed by 0.03. The same tolerance tests constant return along a rank-two line. $r=3$: existing plane. $r=2$: frontier applies the return constraint along the line; a constant return is either the whole line or infeasible. $r=1$: the single portfolio $\Sigma^{-1}e/(e^\top\Sigma^{-1}e)$. The $\Sigma$ anchor is unchanged. The name `min_variance_point` is superseded by FIN-3. The CVaR bracket is FIN-4. | Cholesky of $A=B^\top B$ squares the condition number and returns NaN when $\gamma=0$ or when a singular value of $B$ is near $\sqrt{\varepsilon}$ (near-collinear $\mu\parallel\gamma$ at gap $10^{-10}$: $\sigma(B)\sim 10^{-10}$, JAX `cho_solve` of $A$ is NaN, SVD weights stay finite). Threshold $\sigma(B)$, not $\sigma(A)$. Theory: `../../docs/theory/mean_risk_optimization.md` § Degenerate cases. |
| FIN-3 | [Dispersion anchor name](../decisions/FIN-3-dispersion-anchor-name.md) | `min_dispersion_point`. Same formula $w=\Sigma^{-1}e/(e^\top\Sigma^{-1}e)$, same $\Sigma$ objective. `min_variance_point` is removed. | The old name said variance. The portfolio minimises $w^\top\Sigma w$, not $w^\top\mathrm{Cov}(X)w$. Review sample ($E[Y]=\mathrm{Var}(Y)=1$, $\Sigma=I$, $\gamma=[0,10,0]$): anchor variance is $103/9$; the covariance minimiser is $101/203$. Supersedes the name clause of FIN-2. Call sites: user guide, tutorials 05 and 06. |
| FIN-4 | [CMC quantile bracket in `CVaR.value_reduced` and `quantile_cmc`](../decisions/FIN-4-cmc-quantile-bracket.md) | `bracket_raw` in `finance/_conditional.py` (legacy `_mc` imports retained): $[\min_i q_i,\max_i q_i]$ with $q_i=\tilde\mu+\tilde\gamma Y_i+\tilde\sigma\sqrt{Y_i}\,\Phi^{-1}(\alpha)$, then 60-step bisection in $x=c+h\sinh t$ (FIN-5). `eqx.error_if` on a NaN `value_reduced`; divergent moments return infinity (works under `jit` / `vmap`). No CDF-residual tolerance. `quantile_cmc` (behind `CVaR.value`, gradients, Hessians) uses the same bracket; its PINV seed and 8 outward doublings are removed. | Each component CDF is $\le\alpha$ at $\min q_i$ and $\ge\alpha$ at $\max q_i$, so $\hat F$ brackets $\alpha$ for every sample. No fixed $k$ in $E[X]\pm k\,\mathrm{std}$ works: one draw $Y=10^6$ among $n-1$ draws $Y=1$ at $\alpha=1/(2n)$ puts the root $\sqrt n$ std below the mean (31.6 at $n=10^3$, 141 at $2\cdot 10^4$). Review sample: $\pm 20$ gave $10^7$, this bracket gives $1000017.5498\ldots$ A CDF-residual check rejects correct roots: $Y_1=10^{-12}$, $\tilde\sigma=10^{-9}$ leaves $|\hat F-\alpha|=6\times 10^{-10}$ at float resolution. The PINV-seeded bracket stopped at $-2.6\times10^5$ on the review sample (`CVaR.value` $=10^7$). Dropping the PINV table took `CVaR.value` from 6.0 s to 89 ms and fused `value_grad_hess_w` from 70 ms to 9.4 ms (NIG, $n=2\cdot10^4$, CPU). |
| FIN-5 | [Scenario measure for finance risk](../decisions/FIN-5-scenario-measure.md) | `DiscreteMeasure(Y, log_p, tail_index)` in `utils/quadrature.py` (DEC-5 pattern). Validated positive nodes, nonnegative normalized weights. `from_sample`, `from_weights`, `coerce`; `None` means distribution-owned quadrature. `GIG.quadrature(512)` uses eight sinh-mapped GL panels in log Y, the existing S10 `_ab_coeffs` / `_edge` helpers, log drop 40, and tilts `(0, 1)` below the source tail index. Nodes / geometry frozen; density weights live. Three positive-family forwarders use exact `to_gig()`. RU at a frozen quantile supports first parameter derivatives; analytic portfolio Hessians retained. FIN-4 bracket bisected in an asinh coordinate. MD1 masks preserve divergent source moments; the skew gradient is negative infinity. `step_resolution` reports a heuristic. | Owner-approved design, stages 1–3. Positive weights preserve the computed law and its convex CVaR objective. Center at the discrete mean for finite-mean source laws; use the discrete geometric mean otherwise, because truncated arithmetic means can cause cancellation even for finite lower-tail CVaR. Keep `_mc` compatibility imports so existing tests / private callers need no migration. No Bessel kernel change was needed: edge search was already factored. Adaptive step refinement remains gated. Rationale / alternatives: [quadrature scenarios](../../docs/design/quadrature_scenarios.md). Verification state: [plan](../archive/plans/quadrature_scenarios.md). |

---

## Cross-References

- Topical detail: `index.md` (TOC).
- Architecture: `../ARCHITECTURE.md`.
- How decisions get made: one-way-door designs run through
  `.agents/skills/architect/` (independent review in Phase B) and
  land here as new rows.
- Implementation surface: `AGENTS.md` and `.cursor/rules/coding-conventions.mdc`.
- Theory: `../../docs/theory/`.
- Tech notes: `../tech_notes/`.
- Historical / archived design proposals: `../archive/design/`.
- Finance roadmap (Phases D–F done, archived): `../archive/plans/finance_architecture.md`.
