# Architecture

> Quick reference: `AGENTS.md`. Full design rationale: `design/design.md`.

## Module Hierarchy

```
normix/                     # JAX implementation
├── exponential_family.py   # ExponentialFamily(eqx.Module)
├── divergences.py          # squared_hellinger, kl_divergence (Tier 1 + Tier 3)
├── distributions/
│   ├── gamma.py                          # Gamma(α, β)
│   ├── inverse_gamma.py                  # InverseGamma(α, β)
│   ├── inverse_gaussian.py               # InverseGaussian(μ, λ)
│   ├── generalized_inverse_gaussian.py   # GeneralizedInverseGaussian (primary), GIG (alias)
│   │                                     # + private Devroye TDR / PINV samplers
│   ├── normal.py                         # MultivariateNormal(μ, L_Sigma)
│   ├── variance_gamma.py                 # Joint + Marginal + Factor VarianceGamma
│   ├── normal_inverse_gamma.py           # Joint + Marginal + Factor NormalInverseGamma
│   ├── student_t.py                      # JointStudentT + StudentT + UnivariateStudentT
│   ├── normal_inverse_gaussian.py        # Joint + Marginal + Factor NormalInverseGaussian
│   └── generalized_hyperbolic.py         # Joint + Marginal + Factor GeneralizedHyperbolic
├── mixtures/
│   ├── joint.py            # _JointLocationScaleMixture + JointNormalMixture
│   ├── marginal.py         # MarginalMixture ABC + _FullCovarianceMixture + NormalMixture
│   ├── factor.py           # FactorNormalMixture(MarginalMixture) abstract; Σ = F Fᵀ + diag(D)
│   └── _cdf_quadrature.py  # internal per-query CDF / quantile kernel for scalar mixtures
├── fitting/
│   ├── em.py               # EMResult; BatchEMFitter, IncrementalEMFitter
│   ├── eta.py              # StudentTEta, NormalMixtureEta, FactorMixtureStats, affine_combine
│   ├── eta_rules.py        # EtaUpdateRule + AffineRule; Identity, RobbinsMonro, EWMA, Shrinkage, ...
│   ├── shrinkage_targets.py # eta0_from_model, eta0_isotropic, eta0_diagonal, eta0_with_sigma
│   ├── solvers.py          # solve_bregman*, BregmanResult, make_jit_newton_solver; Newton, L-BFGS, scipy multi-start
│   └── __init__.py
├── finance/
│   ├── risk.py             # RiskMeasure ABC, CVaR(α): value, value_reduced, gradient, Hessian in (μ̃,γ̃,σ̃) and w
│   ├── functional.py       # WeightFunctional: risk as a JIT-able w ↦ ℝ with grad/hess
│   ├── optimization.py     # MeanRiskProblem, EfficientSurface, EfficientFrontier (2-D reduction)
│   ├── transaction_costs.py # local-quadratic turnover QP (TransactionCostProblem)
│   ├── diversification.py  # VarianceENB / GeneralizedENB (Meucci ENB); Torsion strategies
│   ├── _conditional.py     # weighted conditional-normal CDF / asinh quantile bisection
│   └── _mc.py              # compatibility imports for equal-weight helper callers
│                           # portfolio projection: NormalMixture.project(w) → Univariate*
└── utils/
    ├── bessel.py            # log_kv, log_kv_moments (one kernel, jax|cpu)
    ├── quadrature.py        # DiscreteMeasure: positive nodes, log probabilities, source tail index
    ├── constants.py         # SOLVER_LOG_MIN, GIG_PSI_SMALL_Z_MAX, BESSEL_QUAD_*, ...
    ├── gammainc.py          # gammaincinv (JAX equivalent of scipy.special.gammaincinv)
    ├── rvs.py               # Generic RVS: QuantileTable, build_pinv_table, rvs_pinv
    ├── plotting.py          # notebook plotting helpers (golden-ratio figures)
    └── validation.py        # moment validation, parameter printing (notebooks)
```

## Exponential Family Core

Every distribution subclasses `ExponentialFamily(eqx.Module)` and implements four abstract methods:

| Method | Purpose |
|---|---|
| `_log_partition_from_theta(theta)` | Log partition function $\psi(\theta)$ — **single source of truth** |
| `natural_params()` | Compute $\theta$ from stored classical parameters |
| `sufficient_statistics(x)` | Compute $t(x)$ for a single observation |
| `log_base_measure(x)` | Compute $\log h(x)$ |

### The Log-Partition Triad

Every distribution gets six derived classmethods, organised as three pairs:

```
                     JAX (JIT-able)                  CPU (numpy/scipy)
                     ─────────────                   ─────────────────
log-partition        _log_partition_from_theta        _log_partition_cpu
gradient             _grad_log_partition              _grad_log_partition_cpu
Hessian              _hessian_log_partition           _hessian_log_partition_cpu
```

**Tier 1** (`_log_partition_from_theta`) is abstract — subclasses must implement it.

**Tier 2** (JAX grad/Hessian) defaults to `jax.grad` / `jax.hessian`; subclasses override with analytical formulas when available.

**Tier 3** (CPU) defaults to wrapping the JAX versions; Bessel-dependent distributions (GIG) override with the same moment kernel in NumPy.

| Method | Gamma | InverseGamma | InverseGaussian | GIG |
|---|---|---|---|---|
| `_log_partition_from_theta` | ✓ | ✓ | ✓ | ✓ |
| `_grad_log_partition` | analytical | analytical | analytical | `log_kv_moments` affine image |
| `_hessian_log_partition` | analytical | analytical | analytical | `H = D cov D` (same bundle) |
| `_log_partition_cpu` | inherits | inherits | inherits | same kernel, numpy |
| `_grad_log_partition_cpu` | inherits | inherits | inherits | same kernel, numpy |
| `_hessian_log_partition_cpu` | inherits | inherits | inherits | same kernel, numpy |

Everything else is derived automatically:

- `log_partition()` = `_log_partition_from_theta(natural_params())`
- `expectation_params(backend='jax'|'cpu')` = `_grad_log_partition(θ)` → $\eta = \nabla\psi(\theta)$
- `fisher_information(backend='jax'|'cpu')` = `_hessian_log_partition(θ)` → $I(\theta) = \nabla^2\psi(\theta)$
- `log_prob(x)` = `log_base_measure(x) + t(x)·θ − ψ(θ)`
- `pdf(x)` = `exp(log_prob(x))`
- `cdf(x)` — analytical where available (Gamma, InverseGamma, InverseGaussian)
- `mean()`, `var()`, `std()` — analytical formulas per distribution
- `rvs(n, seed)` — JAX-based sampling (Devroye TDR / PINV for GIG; JAX primitives for others)

### Three Parametrizations

```
classical (α, β, μ, L_Sigma, ...)
    ↕  from_classical / natural_params
natural θ
    ↕  from_natural / expectation_params (via _grad_log_partition)
expectation η = E[t(X)]
    ↕  from_expectation(eta, *, backend, method, theta0, maxiter, tol, verbose)
         fit_mle(X, *, theta0, maxiter, tol, verbose)
         fit(self, X, ...) — warm-start η→θ from self.natural_params()
         default_init(X) — η̂ then from_expectation(η̂) for cold start
```

All conversions are JIT-compatible and support `jax.grad` and `jax.vmap`.

### Divergences

Three-tier design for statistical divergences between exponential family distributions:

**Tier 1** (`divergences.py`): Functional core — `squared_hellinger_from_psi`, `kl_divergence_from_psi`, and the tail-split sibling `kl_divergence_from_eta(psi, θ_p, θ_q, η_fin, m, v)`. Pure functions of callables + arrays.

**Tier 2** (`ExponentialFamily`): Instance methods lift both operands into their divergence gauge via `_divergence_lift()` (GIG / JointGH, `boundary_eps=0`), then call Tier 1. KL sources η from `_divergence_eta() → (η_fin, m, v)` (closed forms; honest `+∞` on boundary moments). Mismatched gauges raise `TypeError`. `NormalMixture` delegates to its joint (upper bound). Rationale: `design/exponential_family.md` § 5 (DEC-1).

**Tier 3** (`divergences.py`): `squared_hellinger(p, q)` and `kl_divergence(p, q)` accept exponential families and dense marginals. Both delegate to Tier 2.

### Distribution Storage

Each distribution stores canonical parameters as named `eqx.Module` fields. Cholesky factors of covariance matrices are always named `L_Sigma`.

| Distribution | Stored Attributes | Notes |
|---|---|---|
| Gamma | `alpha`, `beta` | shape, rate |
| InverseGamma | `alpha`, `beta` | shape, rate |
| InverseGaussian | `mu`, `lam` | mean, shape |
| GeneralizedInverseGaussian (GIG) | `p`, `a`, `b` | shape, rate, rate |
| MultivariateNormal | `mu`, `L_Sigma` | mean, Cholesky of covariance |
| VarianceGamma | `mu`, `gamma`, `L_Sigma`, `alpha`, `beta` | Gamma subordinator |
| NormalInverseGamma | `mu`, `gamma`, `L_Sigma`, `alpha`, `beta` | InverseGamma subordinator |
| StudentT, UnivariateStudentT | `mu`, `L_Sigma`, `nu` | InverseGamma with $\alpha=\beta=\nu/2$ |
| NormalInverseGaussian | `mu`, `gamma`, `L_Sigma`, `mu_ig`, `lam` | InverseGaussian subordinator |
| GeneralizedHyperbolic | `mu`, `gamma`, `L_Sigma`, `p`, `a`, `b` | GIG subordinator |

## Mixture Structure

```
_JointLocationScaleMixture(ExponentialFamily)
├── JointStudentT                        X|Y ~ N(μ, Σy)
└── JointNormalMixture                   X|Y ~ N(μ + γy, Σy)
    ├── JointVarianceGamma                Y ~ Gamma
    ├── JointNormalInverseGamma           Y ~ InverseGamma
    ├── JointNormalInverseGaussian        Y ~ InverseGaussian
    └── JointGeneralizedHyperbolic        Y ~ GeneralizedInverseGaussian

MarginalMixture(eqx.Module)              abstract; fitter contract
├── _FullCovarianceMixture
│   ├── StudentT                          owns a JointStudentT
│   │   └── UnivariateStudentT            scalar observations and quantiles
│   └── NormalMixture                     owns a JointNormalMixture
│       ├── VarianceGamma
│       ├── NormalInverseGamma
│       ├── NormalInverseGaussian
│       └── GeneralizedHyperbolic
└── FactorNormalMixture                   Σ = F Fᵀ + diag(D); Woodbury solves
    ├── FactorVarianceGamma
    ├── FactorNormalInverseGamma
    ├── FactorNormalInverseGaussian
    └── FactorGeneralizedHyperbolic
```

`NormalMixture` owns a `JointNormalMixture`. The joint is an exponential family; the marginal is not. Per `docs/theory/gh.md`, both layers are parameterised by the same classical tuple `(μ, γ, Σ, subordinator)`, so the marginal exposes those parameters as forwarders on top of its joint storage.

`FactorNormalMixture` is a sibling of `NormalMixture`: same `MarginalMixture` contract, but stores `(μ, γ, F, D, subordinator)` directly without a joint exponential-family layer (the FA complete-data structure is over `(X, Y, Z)` with ten sufficient statistics — `FactorMixtureStats` in `fitting/eta.py` — rather than the six of `NormalMixtureEta`). All Σ-related linear algebra (`_solve`, `_quad_form`, `_log_det_sigma`, `_beta`) goes through Woodbury at `O(d r² + r³)`, never forming a dense `d × d` solve. Convergence is measured on `Σ = F Fᵀ + diag(D)` to sidestep `F`'s rotational gauge. See `docs/theory/factor_analysis.md` and `design/mixtures.md` § 6.

Both `NormalMixtureEta` and `FactorMixtureStats` lay out their fields in **theory order** (`s_1 = E[Y⁻¹]`, `s_2 = E[Y]`, `s_3 = E[log Y]`, `s_4 = E[X]`, `s_5 = E[X/Y]`, `s_6 = E[X X^T/Y]`; factor stats add `s_7..s_10` for the latent `Z`). Both carry an additional `origin` array: location fields refer to $X-\mathrm{origin}$. `FactorMixtureStats` inherits the six-statistic layout and `rebase` from `NormalMixtureEta`, extending translation to the X–Z cross moment. `affine_combine` aligns origins and weights only the statistics. See [E16](design/em_framework.md#explicit-statistic-origins-e16).

`StudentTEta` stores four moments and an origin. See [the Student-t contract](../docs/theory/gh.md#student-t-joint-statistics) and [distribution page](../docs/distributions/student_t.md).

Key methods on `JointNormalMixture`:
- `conditional_expectations(x)` → E[log Y|x], E[1/Y|x], E[Y|x] (EM E-step)
- `_compute_posterior_expectations(x)` — implemented by each concrete joint
- `_mstep_normal_params(eta: NormalMixtureEta)` → μ, γ, L_Sigma (closed-form M-step for normal parameters)
- `_quad_forms(x)` → z=L_Sigma⁻¹(x-μ), w=L_Sigma⁻¹γ (EM hot path)
- `from_expectation(eta, **kw)` — η→joint constructor; dispatches on `isinstance(eta, NormalMixtureEta)` (closed-form M-step) vs flat `jax.Array` (inherited Bregman solver). Per-subclass `_subordinator_from_eta` and `_from_normal_and_subordinator` hooks bridge the differing subordinator field names.

Key methods on `NormalMixture`:
- `from_expectation(eta, **kw)` → marginal wrapper around the joint constructor; the canonical η→model map.
- `mu`, `gamma`, `L_Sigma`, `sigma()`, `log_det_sigma()` — read-only forwarders to the joint.
- `mean()`, `cov()`, `skewness()`, `kurtosis()` (excess) — marginal moments from subordinator raw moments; see `docs/theory/gh.md`.
- Per-subclass subordinator forwarders: `alpha`/`beta` (VG, NInvG), `mu_ig`/`lam` (NIG), `p`/`a`/`b` (GH).
- `replace(**updates)` — immutable update via `eqx.tree_at`. Accepts normal keys, subordinator keys (per `_subordinator_keys()`), and `sigma` as a Cholesky-converted alias for `L_Sigma`.
- `m_step(eta) ≡ type(self).from_expectation(eta, **kw)` for VG / NInvG / NIG; `GeneralizedHyperbolic` overrides to inject a warm-start `theta0` for the GIG solver and a sanity-check fallback.

## EM Algorithm

The model knows math; the fitter knows iteration (following GMMX).

- **E-step**: `model.e_step(X, backend='jax'|'cpu') -> EStepResult`
  - `backend='jax'` (default): `jax.vmap(joint.conditional_expectations)(X)` — JIT-able
  - `backend='cpu'`: quad forms stay in JAX (vmapped), Bessel on CPU via the same moment kernel in NumPy
  - Returns `EStepResult(eta, log_lik)`: `eta` is a `NormalMixtureEta` pytree (6 aggregated expectation fields); `log_lik` is the conjugacy mean $\ell_n(\theta_t)$ from `BesselMoments.log_k` (no extra Bessel call). Not a field of `NormalMixtureEta`, not a cache on the model.
- **M-step**: `model.m_step(eta: NormalMixtureEta, **kwargs) -> NormalMixture` — full update from aggregated η. MCECM uses `m_step_normal(eta)` and `m_step_subordinator(eta, **kwargs)` separately. The closed-form `μ, γ, Σ` update uses `E[1/Y|x]`, which diverges for near-mode observations when the subordinator has `b=0` (VG only); the E-step floors `b_post` at `B_POST_FLOOR` to bound it. The floor keeps EM *finite* but not *bounded* — for `α ≤ d/2` the VG density itself diverges at `x=μ`; the opt-in `fit(alpha_min=…)` (VG only) clamps the Gamma shape to restrict the estimand to the bounded-likelihood region (threaded as a static `BatchEMFitter(m_step_kwargs=…)` entry). See `tech_notes/vg_em_inverse_moment_singularity.md`.
- **`compute_eta_from_model() -> NormalMixtureEta`**: reconstruct η from model parameters (initialises incremental EM running average).
- **Batch fitter**: `BatchEMFitter` is a plain Python class (not an `eqx.Module`). Its `fit(model, X)` returns **`EMResult`**: fitted `model`, optional per-iteration conjugacy log-likelihoods, `param_changes` (hybrid-RMS diagnostic on $\mu$, $\gamma$, $L_\Sigma$), `n_iter`, `converged` (Aitken remaining gap of $\ell_n$ in nats/obs; E3), `elapsed_time`. Optional `eta_update` rule enables penalised / shrinkage batch EM. Incremental EM has no Aitken stop (`converged=None`).
- **Incremental fitter**: `IncrementalEMFitter` processes data in random mini-batches with a pluggable `EtaUpdateRule` (Robbins-Monro, EWMA, sample-weighted, shrinkage, etc.). With both E- and M-step backends set to `'jax'` and `verbose==0`, the outer minibatch iterations run inside `jax.lax.scan` (nested `jax.lax.fori_loop` when `inner_iter>1`) so the algorithm body traces once; verbose output or CPU backends keep a Python loop using the same pre-stacked RNG keys per step as before.
- **Defaults**: `tol=1e-3`, `regularization='none'`, `e_step_backend='jax'`, `m_step_backend='cpu'`, `m_step_method='newton'`.
- **Regularizations** (post-M-step rescales; the joint density is unchanged in every case — they pick a canonical representative of the orbit $Y \to s\,Y$):

  | Mode | Effect | Marginal method |
  |---|---|---|
  | `'none'` | identity | — |
  | `'det_sigma_one'` | `det(Σ) = 1` (classical GH convention) | `regularize_det_sigma(0.0)` |
  | `'det_sigma_x'` | `log det(Σ)` matches the **initial** model passed to `fit` (target captured once) | `regularize_det_sigma(target)` |
  | `'a_eq_b'` | rescale GIG so `a = b = sqrt(a·b)` (orbit invariant); NIG: `μ_IG = 1`; no-op for VG / NInvG / MVN | `regularize_a_eq_b()` |

  Each marginal owns the Σ / γ side via `_rescale(s)`; per-subclass `_build_rescaled` handles the subordinator (e.g. for GIG: `a → a/s`, `b → b·s`). `FactorNormalMixture` follows the same pattern with `F → F/√s`, `D → D/s`. See `design/em_framework.md` § 5.
- **Verbosity**: `verbose=0` silent, `1` summary, `2` per-iteration diagnostics.
- **Convenience**: `NormalMixture.fit(X, **fitter_kwargs) → EMResult` delegates to `BatchEMFitter` using **`self` as initialization**. Cold start: `SomeMixture.default_init(X)` then `result = model.fit(X)`.

## Bessel Functions (`utils/bessel.py`)

`log_kv(v, z, backend='jax')` — unified entry point. One centered
whole-line Gauss–Legendre kernel (S10). Geometry frozen under
`stop_gradient`; `jax.grad` / `jax.hessian` of `log_kv` are cumulants.
`log_kv_moments` returns `BesselMoments`; GIG $\eta,H$ are an affine
image of one bundle. Argument jets on the bundle are product-form
projections, not reconstructions from `cov`. `backend='cpu'` is the
same sums in NumPy.
`scipy.kve` is a test oracle. Detail: `tech_notes/bessel_moment_kernel.md`.

### CPU Versions for Bessel-Dependent Functions

Any distribution that calls `log_kv` must override the Tier 3 CPU classmethods (`_log_partition_cpu`, `_grad_log_partition_cpu`, `_hessian_log_partition_cpu`) so that the CPU solver path (`solve_bregman(backend='cpu')`) avoids JAX dispatch entirely. Distributions that do not call `log_kv` inherit the default CPU wrappers at no additional cost. See `design/exponential_family.md` § 2.2 for rationale.

## Random Variate Generation (`utils/rvs.py`, `distributions/generalized_inverse_gaussian.py`)

Generic PINV (Polynomial-Interpolation-based Numerical Inversion) in `utils/rvs.py`:

- `build_pinv_table(log_kernel, mode, *, x_of_w, n_grid, tail_eps)` — pure-JAX quantile table from any univariate log-kernel. Tail bisection via `lax.fori_loop`, trapezoidal CDF via `jnp.cumsum`. No normalising constant needed.
- `QuantileTable(u_grid, x_grid)` — frozen pytree with `cdf` / `ppf` / `rvs`; returned by `quantile_table()` on PINV-backed distributions (`Univariate*` mixin, GIG, InverseGaussian) so repeated quantile workloads amortise the build (DEC-5 / E3).
- `rvs_pinv(key, u_grid, x_grid, n)` — samples via `jnp.interp`. Fully vectorised, GPU-friendly.

GIG uses the mode of $\log X$ for both PINV and Devroye TDR. The public mode of $X$ can be zero on the Gamma face. Exact faces use Gamma or inverse-gamma CDFs, quantiles and samples. Invalid laws return NaNs.

- `_gig_rvs_devroye(key, p, a, b, n)` uses $e^{-1}$ tangents and redraws unaccepted columns with `lax.while_loop`. Exhausted columns return NaN.
- `GIG.rvs(method='pinv')`, `cdf` and `ppf` use the centered log density for all $a,b>0$. Hold `quantile_table()` to reuse the grid.
- `GIG.rvs(method='scipy')` uses SciPy on the CPU, with a log-coordinate envelope at extreme concentrations.

The JAX samplers need no Bessel normalizer. See [GIG sampling](tech_notes/gig_rvs.md).

## Conditional scenario quadrature

`DiscreteMeasure(Y, log_p, tail_index)` is an immutable probability measure.
`from_sample` assigns equal weights; `from_weights` validates and normalizes.
`GIG.quadrature()` builds a sinh-mapped composite GL rule in log Y using
`bessel._ab_coeffs` / `_edge`; those shared helpers and Bessel numerics are
unchanged. Gamma / InverseGamma / InverseGaussian forward via `to_gig()`.
Finance consumers default to quadrature; explicit arrays retain MC semantics.
Rationale and limits: `../docs/design/quadrature_scenarios.md` (FIN-5).

`_MixtureQuadrature` in `mixtures/_cdf_quadrature.py` integrates the same conditional CDF
on nodes chosen for each query. Public `cdf` and `ppf` still use `QuantileTable`.
See [mixture CDF quadrature](tech_notes/mixture_cdf_quadrature.md).

## Numerical Constants (`utils/constants.py`)

All shared numerical constants are defined in `utils/constants.py` and imported
from there. Never define magic numbers locally in distribution files.

| Constant | Value | Purpose |
|---|---|---|
| `SOLVER_LOG_MIN` | `1e-30` | Lower bound for solver coordinate transforms and initial damping |
| `GIG_PSI_SMALL_Z_MAX` | `1e-10` | Double the quadrature nodes for GIG statistics below this $\sqrt{ab}$ |
| `GIG_PINV_NODES` | `131072` | Knots for GIG CDF, PPF and inverse sampling |
| `GIG_SHAPE_QUAD_NODES` | `128` | Gamma shape curvature on GIG faces |
| `HESSIAN_DAMPING` | `1e-6` | Relative Tikhonov coefficient: Newton uses $H+\lambda(\mathrm{tr}\,H/n)I$ |
| `GAMMA_NEWTON_TOL` | `1e-12` | Default tolerance for the Gamma shape equation. [GIG face fits](design/solvers_and_bessel.md#gig-projection-derivatives-s14) tighten it near divergent moments. |
| `GIG_INIT_RATE_THETA_MAX` | `-1e-8` | Upper bound for GIG θ₂, θ₃ warm-start |
| `KKT_ACTIVE_GAP` | `1e-8` | Strict KKT gap; drop a coordinate within this distance of a finite bound |
| `GIG_THETA_PERTURB` | `1e-4` | Near-zero perturbation for θ₂, θ₃ in GIG multi-start |
| `GIG_FIT_RATE_MIN` | `1e-6` | Lower fit bound for GIG `a`, `b` in the GH M-step and fit seeds |
| `GIG_FIT_RATE_MAX` | `1e6` | Upper fit bound for GIG `a`, `b` in the GH M-step and fit seeds |
| `GIG_P_MAX` | `50.0` | Maximum \|p\| from GIG solver before fallback |
| `B_POST_FLOOR` | `1e-6` | Floor for posterior GIG scale `b_post` in E-step, applied only when the prior `b = 0` (VG); positive prior scales are kept (E12) |
| `EM_REFERENCE_PRODUCT` | `11.0` | Minimum mixing-moment product when EM substitutes a divergent VG/NInvG moment |
| `ALPHA_MIN_MARGIN` | `0.1` | Margin ε for the opt-in VG `fit(alpha_min=…)` shape bound: `'density'`→`d/2+ε`, `'inverse_moment'`→`d/2+1+ε` |
| `SIGMA_REG` | `1e-8` | Covariance regularisation in M-step |
| `MOMENT_CANCEL_ATOL` | `1e-6` | Statistic producers set `origin = μ` (moments of X−μ) when ε‖μ‖²\|E[1/Y]\| exceeds this (E16) |
| `MSTEP_DENOM_MIN` | `1e-10` | Magnitude floor for near-singular normal M-step denominators; keep the sign |
| `FACTOR_FIT_D_MIN` | `1e-8` | Positivity floor for diagonal `D` in factor M-step |
| `SIGMA_INIT_REG` | `1e-4` | Regularisation for empirical Σ during moment init |
| `RENYI_TAYLOR_EPS` | `1e-6` | Half-width of Rényi Taylor window about α = 1 |
| `STUDENT_T_BETALN_MIN` | `1024` | Minimum shape for the log-beta form of the Student-t gamma ratio |
| `STUDENT_T_NU_BOUNDS` | `(1, 200)` | Default inclusive ECM bounds |
| `STUDENT_T_DIGAMMA_MIN` | `128` | Minimum shape for the digamma gap expansion |
| `STUDENT_T_BETA_PAIRS` | `48` | Term pairs in the incomplete beta continued fraction |
| `STUDENT_T_PPF_STEPS` | `64` | Bisections for scalar Student-t quantiles |
| `BESSEL_QUAD_NODES` | `192` | GL nodes for the whole-line `log_kv` kernel (two panels) |
| `BESSEL_QUAD_LOG_DROP` | `40` | Target log-density drop at each window edge |
| `BESSEL_WINDOW_TILT` | `2` | Largest \|k\| the window must cover |
| `BESSEL_WINDOW_ITERS` | `40` | Bisection steps per window edge |
| `BESSEL_WINDOW_HI_MAX` | `800` | Cap on \|x\| during window search |
| `BESSEL_PANEL_FLOOR` | `1e-12` | Floor on each GL panel half-width |
| `SCENARIO_QUAD_NODES` | `512` | Default positive scenario nodes |
| `SCENARIO_QUAD_PANELS` | `8` | Sinh-coordinate GL panels, four per side |
| `SCENARIO_WINDOW_TILTS` | `(0, 1)` | Density / first-moment window tilts below the source tail index |
| `SCENARIO_LOG_Y_MAX` | `700` | Absolute representable log-node cap |
| `CVAR_BISECT_STEPS` | `60` | Conditional quantile bisections in the asinh coordinate |
| `MIXTURE_CDF_PANEL_NODES` | `14` | GL nodes per panel of the mixture CDF integral |
| `MIXTURE_CDF_DROPS` | `(0.7, 3, 8, 18, 36)` | Log-envelope drops at panel edges; the last ends the window |
| `MIXTURE_CDF_Z_LEVELS` | `(0.3, 1.5, 3.5, 7)` | Conditional z-scores whose roots are panel edges |
| `MIXTURE_CDF_DECAY_LEVELS` | `(0.003, 9)` | Range of geometric z-levels when the score decays to zero |
| `MIXTURE_CDF_WALLS` | `(0.003, 0.1, 1.5, 20)` | Values of $(a/2)Y$ and $b/(2Y)$ at panel edges |
| `MIXTURE_CDF_PROBES` | `24` | Probes per side that locate the envelope drops |
| `MIXTURE_CDF_REFINE` | `2` | Secant refinements of each drop |
| `MIXTURE_CDF_REFINE_RANGE` | `(0.2, 0.8)` | Bracket fractions allowed in a refinement |
| `MIXTURE_CDF_SPLITS` | `4` | Widest panels split in half |
| `MIXTURE_CDF_SCALE_RANGE` | `(1e-11, 2)` | Range of the probe scale in log Y |
| `MIXTURE_CDF_LOG_Y_MAX` | `700` | Absolute cap on log Y at nodes |
| `MIXTURE_CDF_REACH_MIN` | `1e-3` | Smallest probe distance for the outer window |
| `MIXTURE_CDF_REACH_PROBES` | `32` | Probes that size the outer window |
| `MIXTURE_CDF_SERIES_RADIUS` | `0.1` | Taylor radius for $e^v-1-v$ |
| `MIXTURE_CDF_SERIES_TERMS` | `12` | Incomplete gamma series terms for the power-law remainder |
| `MIXTURE_CDF_NARROW` | `1e3` | Score amplitude above which density terms use Hermite nodes |
| `MIXTURE_CDF_OUTER_PANELS` | `6` | Coarse panels per side for tilted derivatives |
| `MIXTURE_CDF_OUTER_NODES` | `8` | GL nodes per coarse panel |
| `MIXTURE_PPF_STEPS` | `80` | Iteration limit of the quantile solve |
| `MIXTURE_PPF_TOL` | `1e-13` | Stopping tolerance on the log-probability residual |
| `MIXTURE_PPF_ACCEPT` | `1e-9` | Largest accepted log-probability residual |
| `MIXTURE_PPF_MARGIN` | `0.05` | Smallest bracket fraction for an interpolated step |
| `TORSION_SPECTRAL_FLOOR` | `1e-12` | Relative spectral floor for Meucci torsion / ENB |
| `MEAN_RISK_REACH_ATOL` | `1e-8` | Infinity-norm gap on \(M^\top w-c\) for a reduced target to be a portfolio |

## GIG η→θ Optimization

Given $\eta = (E[\log Y], E[1/Y], E[Y])$, find $\theta$ such that $\nabla\psi(\theta) = \eta$.

This is equivalent to minimising the **Bregman divergence** $\psi(\theta) - \theta\cdot\eta$.

**η-rescaling** reduces Fisher condition number by up to $10^{30}$:
$$s = \sqrt{\eta_2/\eta_3}, \quad \tilde\eta = \bigl(\eta_1 + \tfrac{1}{2}\log s^2,\; \sqrt{\eta_2\eta_3},\; \sqrt{\eta_2\eta_3}\bigr)$$

**Solvers** (via `GeneralizedInverseGaussian.from_expectation(backend, method)`):
- `backend='cpu', method='lbfgs'` (typical for EM M-step): `scipy.optimize.minimize` + numpy `log_kv` — avoids GPU kernel dispatch overhead on this 3D scalar problem.
- `backend='jax', method='newton'`: JAX Newton via `lax.scan`. Uses `GIG._hessian_log_partition` (affine image of `log_kv_moments`). The warm-started hot path is routed through a module-level `_gig_jax_newton_jit` produced by `make_jit_newton_solver` so all warm-started GIG solves share one cached XLA executable.
- `backend='jax', method='lbfgs'`: JAXopt L-BFGS.
- Omitting `theta0` in **`ExponentialFamily.from_expectation`**: defaults to **`jnp.zeros_like(eta)`**. **GIG** overrides: `theta0=None` runs **`solve_bregman_multistart`** on the η-rescaled problem (CPU L-BFGS-B, seeds from Gamma / InverseGamma / InverseGaussian special cases).

The solver passes `grad_fn` and `hess_fn` (both in θ-space) from the triad. The solver applies the φ↔θ chain rule internally via `jax.jacobian(to_theta)`, so distributions never need to know about reparametrization.

The general solver infrastructure lives in `fitting/solvers.py`: **`solve_bregman`**, **`solve_bregman_multistart`**, returning **`BregmanResult`** (`theta`, objective value, `grad_norm`, `num_steps`, `converged`, **`elapsed_time`**). Optional **`verbose`** prints solver progress. Scalar result fields use loose typing so results can be carried through **`lax.scan`** without forcing concrete Python `float`/`bool` on traced values. **`make_jit_newton_solver(f, grad_fn, hess_fn, bounds)`** builds a `@jax.jit`-decorated specialised Newton solve whose XLA cache survives across calls — used by the GIG warm-start hot path to avoid the per-call retrace that previously dominated GH JAX/JAX EM time (see `tech_notes/jax_overhead_diagnosis.md` § Resolution).

See `tech_notes/gig_eta_to_theta.md` for derivations and benchmarks.

## Documentation Map

| Document | Content |
|---|---|
| `design/index.md` | TOC of all living design docs (internal); public subset at `docs/design/` (includes `why_not_gradient_descent.md`) |
| `design/design.md` | Philosophy + canonical decision table |
| `design/exponential_family.md` | EF base class, log-partition triad, Bregman solver interface |
| `design/mixtures.md` | Joint vs Marginal, parameter facade, factor-analysis sibling family |
| `design/em_framework.md` | Model/Fitter separation, η-rules, `Shrinkage`, covariance regularisations |
| `design/solvers_and_bessel.md` | Bregman solver, GIG η→θ, Bessel regimes, CPU/GPU hybrid, RVS |
| `design/agent_instructions_design.md` | How AGENTS.md, rules, skills, and design docs work together |
| `tech_notes/` | Deep dives: Bessel survey, EM profiling, GIG optimization, GIG RVS benchmarks, distribution conversions, VG inverse-moment singularity, VG/NInvG marginal-pdf Bessel floor mismatch, mixture CDF quadrature, gradient-fitting vs EM/MLE comparison, GIG concentration symbol $\omega$ |
| `docs/theory/` | Library contracts for `gig`, `gh`, `varentropy`, `em_algorithm`, and `online_em`; derivations for the other theory pages, including `quadrature_scenarios.md` |
| `docs/research/` | Published research notes (subordinator tracking); working notes in `research/` |
| `references/distribution_packages.md` | Survey of TFP, FlowJAX, efax, GMMX |
| `references/gpjax_review.md` | GPJax survey: design, JAX usage, lessons for normix |
| `asv_bench/` | ASV trend-tracking micro-suite (Bessel, GIG, E-step, EM, compile, sampling, conditional CVaR; cpu+cuda via `JAX_PLATFORMS`). Dashboard published at `/benchmarks/`. PR tripwire: `.github/workflows/asv.yml`. Deep-dive scripts stay in `benchmarks/`. Plan: `archive/plans/asv_benchmarking.md` |
| `archive/plans/finance_architecture.md` | `normix.finance` roadmap; Phases D–F implemented (Phase F: diversification / ENB); archived 2026-08-09 |
| `archive/design/` | Implemented proposals retained for context (em_covariance_extensions, penalised_em, log_partition_triad, solver_redesign) |
