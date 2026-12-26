# Mixture Architecture

> **Scope.** Why normal-mixture distributions are split into a Joint and
> a Marginal class, why the joint is itself an `ExponentialFamily`,
> and how the factor-analysis family slots in as a sibling without
> forcing the joint hierarchy to lie about its EF signature.
>
> **Where things live.** Class diagram and storage table are in
> `../ARCHITECTURE.md` § *Mixture Structure*. EM details are in
> `em_framework.md`.

---

## 1. Two Classes, Not One

The Generalized Hyperbolic family is a normal variance–mean mixture:

$$X \mid Y \sim \mathcal{N}(\mu + \gamma y,\; \Sigma y),\qquad Y \sim \text{subordinator}.$$

The joint law is an exponential family. Its sufficient statistics include
the mixing variable $Y$. The marginal law integrates out $Y$, and its
density generally involves a Bessel function.

For Student-$t$, $\gamma=0$ and $Y$ is inverse gamma with shape and
rate $\nu/2$. The marginal density has a closed form without Bessel
functions. The joint needs only four statistic blocks, all finite in
expectation even when $X$ has no mean.

---

## 2. D2 — Joint Classes Are Public

`JointVarianceGamma`, `JointNormalInverseGamma`,
`JointNormalInverseGaussian`, `JointGeneralizedHyperbolic`, `JointStudentT`, and the
abstract `JointNormalMixture` are first-class public `ExponentialFamily`
objects: exported from `normix`, documented alongside marginals, intended
for direct use where the joint law $f(x,y)$ matters (simulation,
complete-data MLE, divergences, custom EM variants).

### 2.1 Observation vector convention

`sufficient_statistics`, `log_base_measure`, and `log_prob` /
`pdf` take a **single flat array** `xy = jnp.concatenate([x, y])`, with
$x$ of shape `(d,)` and scalar $y > 0$ last.
For readability, `log_prob_joint(x, y)` and `rvs(n, seed) -> (X, Y)`
remain the preferred entry points when $x$ and $y$ are already separate.

### 2.2 GIG sign convention

For GIG-based joints, natural parameters $\theta_2,\theta_3$ must align
with the **GIG** convention
$\theta_{\mathrm{GIG}} = [p-1,\,-b/2,\,-a/2]$ on $[\log y,\,1/y,\,y]$:
scalar coefficients $-(b/2 + \cdots)$ and $-(a/2 + \cdots)$ on $1/y$ and
$y$, **not** $-b$ and $-a$. Gamma and InverseGamma joints already match
this limit; GH and NIG joints follow the same pattern.

### 2.3 `from_natural` for joints

`JointGeneralizedHyperbolic` inverts the full joint family directly.
`JointVarianceGamma`, `JointNormalInverseGamma`, and
`JointNormalInverseGaussian` validate that `theta` lies on the
constrained subfamily before reconstructing classical parameters.

### Dense Student-t (M9)

Accepted for the dense distribution by the owner on 2026-12-11
(session-reported, no durable source). The private bases share Cholesky
operations, parameter forwarding, replacement and joint divergences.
Declaring the Cholesky field abstract preserves the existing
`(mu, gamma, L_Sigma)` pytree order. See `tests/test_marginal_api.py`.

Inheriting from NInvG would expose a skew vector and two independent
mixer parameters. A marginal-only implementation would omit joint
sampling and parameter conversions. The chosen joint stores $\nu$ once.
Its ambient log-partition keeps the two mixer coordinates independent
for differentiation (JEF-1). Divergences use the exact GH embedding
and the NInvG tail split (DEC-1). See `tests/test_student_t.py`.

Revisit sharing when another family needs the same four-block statistic.
Factor storage and fitting stay unchanged.

The owner authorized dense ECM and the scalar subclass on 2026-12-11
(session-reported). Estimating a free rate changes the scatter update.
Clearing skew after an unrestricted M-step gives location $3/7$ on
$(0,1,3)$ at zero location, unit scatter and $\nu=3$. The constrained
maximizer is $3/4$. See `test_symmetric_m_step` in `tests/test_student_t.py`.
Revisit acceleration if the near-Gaussian iteration count limits applications.

---

## 3. Marginal Mixture API

`MarginalMixture` (in `normix/mixtures/marginal.py`) is the abstract
contract that fitters and downstream code depend on:

```python
class MarginalMixture(eqx.Module):
    # distribution surface
    def log_prob(self, x: jax.Array) -> jax.Array: ...
    def pdf(self, x: jax.Array) -> jax.Array: ...
    def mean(self) -> jax.Array: ...
    def cov(self) -> jax.Array: ...
    def rvs(self, n: int, seed: int = 42) -> jax.Array: ...
    def marginal_log_likelihood(self, X: jax.Array) -> jax.Array: ...

    # EM hooks (stats type chosen by subclass)
    def e_step(self, X, *, backend='jax'): ...  # -> EStepResult(eta, log_lik)
    def m_step(self, eta, **kw) -> "MarginalMixture": ...
    def m_step_normal(self, eta) -> "MarginalMixture": ...
    def m_step_subordinator(self, eta, **kw) -> "MarginalMixture": ...
    def compute_eta_from_model(self): ...
    def em_convergence_params(self): ...  # hybrid-RMS diagnostic

    # convenience
    def fit(self, X, **kw) -> "EMResult": ...
```

The fitters use this interface for `NormalMixture`, `FactorNormalMixture`,
and `StudentT`. The [Student-t update](../../docs/theory/em_algorithm.md#student-t) fixes skew at zero
and keeps the inverse-gamma shape and rate equal. It needs only four
expectation blocks, all finite even for the Cauchy law.

---

## 4. Parameter Facade on `NormalMixture`

The marginal density is parameterised by the same classical tuple
$(\mu,\gamma,\Sigma,\text{subordinator})$ as the joint. Rather than
exposing this through `model._joint.*`, the marginal forwards them:

| Forwarded | Read | Write (via `replace`) |
|---|---|---|
| `mu`, `gamma`, `L_Sigma` | property | `replace(mu=...)`, `replace(L_Sigma=...)` |
| `sigma()` | method | `replace(sigma=...)` (Cholesky internally) |
| `log_det_sigma()` | method | — |
| Subordinator fields | per-subclass property | `replace(<key>=...)` (per `_subordinator_keys`) |

`replace(**updates)` validates keys against
`_NORMAL_KEYS ∪ _subordinator_keys()`, treats `sigma` as a write-only
alias for `L_Sigma`, and uses `eqx.tree_at` for an immutable update. The
storage stays in `_joint`; the facade is forwarders + immutable update —
no duplicated state.

```python
vg2 = vg.replace(mu=new_mu)
vg3 = vg.replace(alpha=2.5, beta=0.5)
vg4 = vg.replace(sigma=sigma2 * jnp.eye(d))
gh2 = gh.replace(p=1.0, a=3.0, b=4.0)
```

The marginal `mean()` and `cov()` (=$E[Y]\Sigma + \mathrm{Var}[Y]\gamma\gamma^\top$)
remain distinct from `mu` and `sigma()`: those are the **conditional**
Gaussian's parameters, not the marginal's moments.

### 4.1 Accessor spelling: method for computed, property for stored (DEC-2)

> Decision row: `design.md` § *2026-07 review Phase 0*, DEC-2. Decided
> 2026-07-20; implementation lands with roadmap items D1/D2 (Phase 6).

Before DEC-2 "the subordinator" had three spellings —
`model.joint.subordinator()` (method), `factor_model.subordinator`
(eqx field), `univariate.subordinator` (mixin property) — and
`NormalMixture` itself had none; `MultivariateNormal.sigma` was a
property while every mixture class spells `sigma()` as a method. The
rule that resolves both:

- **Computed values are methods.** `subordinator()` *constructs* a
  fresh distribution object from stored fields on the joint/marginal
  path, and `sigma()` computes $L_\Sigma L_\Sigma^\top$ — the
  conventions say "no `@property` for expensive operations — compute
  explicitly", so uniformity lands on the method spelling everywhere:
  abstract `subordinator()` on `MarginalMixture`, forwarded by
  `NormalMixture` (`self._joint.subordinator()`), returned by
  `FactorNormalMixture` from a now-private `_subordinator` field
  (an eqx field and a method cannot share a name; the private field
  mirrors `NormalMixture._joint`), and inherited by the `Univariate*`
  mixin (its property is deleted). `MultivariateNormal.sigma` becomes
  `sigma()`.
- **Stored-parameter forwarders stay properties.** `mu`, `gamma`,
  `L_Sigma`, and the per-subclass subordinator *fields* (`alpha`,
  `beta`, `mu_ig`, `lam`, `p`, `a`, `b`) are attribute reads, not
  computations — the facade table above is unchanged.

Alternative rejected: property everywhere. It would misrepresent the
constructing accessors as free attribute reads and contradict the
"no `@property` for computed values" convention; the factor family's
stored field is the only case a property spelling fits, and one class's
convenience does not justify a three-way public wart.

---

## 5. `from_expectation` as the Canonical η→Model Map

The closed-form M-step is exactly the conjugate-dual map η → θ on the
joint exponential family. Both layers expose it:

```python
JointNormalMixture.from_expectation(eta: NormalMixtureEta, **kw) -> JointNormalMixture
NormalMixture.from_expectation(eta: NormalMixtureEta, **kw)      -> NormalMixture
```

The joint method dispatches on `isinstance(eta, NormalMixtureEta)`:

- **pytree path** — closed form (`_mstep_normal_params` for $\mu,\gamma,\Sigma$;
  `_subordinator_from_eta` for the subordinator).
- **flat `jax.Array`** — falls back to the inherited Bregman solver.
  Kept for API symmetry; not the recommended route for high-dimensional
  joint EFs.

Per-subclass plumbing collapses to two hooks:

| Method | Purpose |
|---|---|
| `_subordinator_from_eta(cls, eta, *, theta0=None, **kw)` | Fit the subordinator from $(E[\log Y], E[1/Y], E[Y])$. `theta0` warm-starts GIG; closed-form subordinators ignore it. |
| `_from_normal_and_subordinator(cls, μ, γ, L, sub)` | One `cls(...)` call per joint subclass to bridge differing field names (`α/β`, `μ_ig/λ`, `p/a/b`). |

The instance `m_step` is a thin wrapper. Only `GeneralizedHyperbolic`
overrides `m_step` (and keeps a sanity-check `m_step_subordinator`):
the GIG solver needs a warm-start `theta0` and a fall-back when it
wanders out of the sane region. VG / NInvG / NIG drop their per-subclass
`m_step_subordinator` overrides.

Inverting any prior or shrinkage target back to a model is a one-liner:

```python
sigma_recovered = VarianceGamma.from_expectation(eta0_iso).sigma()
joint_recovered = JointVarianceGamma.from_expectation(eta0_iso)
```

---

## 6. Factor Analysis Family

`FactorNormalMixture` is a **sibling** of `NormalMixture`, **not** a
subclass: it stores `(μ, γ, F, D, subordinator)` directly with
$\Sigma = F F^\top + \mathrm{diag}(D)$. `FactorVarianceGamma`,
`FactorNormalInverseGamma`, `FactorNormalInverseGaussian`, and
`FactorGeneralizedHyperbolic` follow.

### 6.1 Why no shared `JointNormalMixture`

The factor-analysis complete-data structure is over $(X, Y, Z)$ with
**ten** sufficient statistics (`FactorMixtureStats` in `fitting/eta.py`),
not the six of `NormalMixtureEta`. Reusing `JointNormalMixture` would
force the joint hierarchy to lie about its EF signature. A separate
sibling family keeps each story clean.

### 6.2 Woodbury everywhere

All Σ-related linear algebra goes through Woodbury at $O(d r^2 + r^3)$,
never forming a dense $d \times d$ solve:

```python
def _M(self):           return I_r + Fᵀ D⁻¹ F                    # (r, r)
def _solve(self, x):    return D⁻¹ x − D⁻¹ F · M⁻¹ · Fᵀ D⁻¹ x    # Σ⁻¹ x
def _quad_form(self,x): return x · _solve(x)
def _log_det_sigma(self): return Σ log D + slogdet(M)
def _beta(self):        # β = Fᵀ Σ⁻¹, used per E-step pass
```

`_beta` is computed once per E-step pass, not per observation.

### 6.3 `D` positivity and `F` gauge

- `D = jnp.maximum(D, FACTOR_FIT_D_MIN)` after each M-step
  (`FACTOR_FIT_D_MIN = 1e-8` in `utils/constants.py`).
- `F` is identifiable only up to a right $r \times r$ orthogonal
  rotation, so `(μ, γ, F, D)` would never converge in norm. The
  hybrid-RMS diagnostic `em_convergence_params` returns
  `(μ, γ, Σ = F F^\top + \mathrm{diag}(D))` — invariant to the
  rotation. Stopping is the Aitken remaining gap of $\ell_n$.

### 6.4 `default_init` for FactorGH

Mirrors the standard `GeneralizedHyperbolic.default_init`: short EM
on `FactorNIG`, `FactorVG`, `FactorNInvG` (each converted into the
GIG embedding), plus a moment-based fallback `(p=1, a=1, b=1)`. Picks
the candidate with the highest marginal log-likelihood.
JAX-native: no `try/except`, no Python branching on data values.

### 6.5 Why not a `DispersionModel` ABC yet

A previous draft proposed `DispersionModel` with `FullDispersion(L_Σ)`
and `FactorDispersion(F, D)` implementations. We defer this:

- Only two storage variants exist today.
- An interface designed for two implementations adds indirection without
  observable benefit.
- The third variant's needs (SVD? banded? low-rank-plus-diagonal?) are
  unknown — committing to an interface now is the worst time.

When at least three variants are needed, the starting sketch is:

```python
class DispersionModel(eqx.Module):
    def solve(self, x): ...
    def solve_matrix(self, X): ...
    def quad_form(self, x): ...
    def log_det(self): ...
    def sigma(self): ...
    def sample_noise(self, key, shape=()): ...
```

Until then, `JointNormalMixture._quad_forms` and
`FactorNormalMixture._solve` carry the linear algebra inline.

---

## 7. Sufficient Statistics in Theory Order

Both stats classes use **descriptive field names** in **theory order**
(matching `../../docs/theory/shrinkage.md` and `../../docs/theory/factor_analysis.md`):

```python
class NormalMixtureEta(eqx.Module):
    E_inv_Y:     # s_1 = E[Y⁻¹],                 scalar
    E_Y:         # s_2 = E[Y],                    scalar
    E_log_Y:     # s_3 = E[log Y],                scalar
    E_X:         # s_4 = E[X−o],                  (d,)
    E_X_inv_Y:   # s_5 = E[(X−o)/Y],              (d,)
    E_XXT_inv_Y: # s_6 = E[(X−o)(X−o)^T/Y],       (d, d)
    origin:      # o, keyword-only, default 0;     (d,)  not a statistic

class FactorMixtureStats(NormalMixtureEta):
    # inherits s_1 … s_6 and origin
    E_XZT_inv_sqrtY: # s_7  = E[(X−o) Z^T Y^{-1/2}], (d, r)
    E_Z_inv_sqrtY:   # s_8  = E[Z Y^{-1/2}],         (r,)
    E_Z_sqrtY:       # s_9  = E[Z Y^{1/2}],          (r,)
    E_ZZT:           # s_10 = E[Z Z^T],              (r, r)
```

Sharing the first six fields means shrinkage targets, weights, and
tests written for the standard family port directly to the factor
family.

`origin` is a pytree leaf but not a statistic. Six-field constructors
get `origin = 0`, so raw moments and per-field weight pytrees (for
example a Σ-only `tau` for `Shrinkage`) keep working unchanged.
`eta.rebase(o)` changes coordinates; `affine_combine` aligns the
statistics to `eta_new.origin` before combining and ignores the
weight pytree's `origin`. See [E16](em_framework.md#explicit-statistic-origins-e16).

---

## 8. Cross-References

- Architecture: `../ARCHITECTURE.md` § *Mixture Structure*.
- EM machinery: `em_framework.md`.
- Theory: `../../docs/theory/gh.md`, `../../docs/theory/factor_analysis.md`,
  `../../docs/theory/shrinkage.md`.
- Historical / archived rationale: `../archive/design/em_covariance_extensions.md`.
