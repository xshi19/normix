# EM Framework

> **Scope.** Why model and fitter are separate, what the η-update rule
> abstraction buys, how the `Shrinkage` combinator generalises penalised
> EM, and what the four covariance-regularisation modes do.
>
> **Where things live.** Public API is in the {doc}`API Reference <../api/index>`.
> Parameter facade and `from_expectation` dispatch are in {doc}`mixtures`.
> Solver internals are in {doc}`solvers_and_bessel`.

---

## 1. Model Knows Math, Fitter Knows Iteration

Following the GMMX style: distributions implement E/M-step math and
return immutable models; fitters implement iteration, convergence, and
diagnostics. Fitters are **plain Python classes**, not `eqx.Module`
(they carry no JAX state — moving them onto pytrees would buy nothing
and make their attributes traceable).

```python
class BatchEMFitter:           # full-dataset EM with convergence monitoring
class IncrementalEMFitter:     # mini-batch / online with fixed budget
```

Both return `EMResult`:

| Field | Always set | Notes |
|---|---|---|
| `model` | yes | the fitted pytree |
| `param_changes` | yes | hybrid-RMS diagnostic on `em_convergence_params()` (not the stop) |
| `n_iter` | yes | iterations actually run |
| `converged` | yes (Batch) / `None` (Incremental) | Aitken remaining gap $<$ `tol` for batch; incremental is fixed-budget |
| `log_likelihoods` | optional (`track_ll` / verbose ≥ 1) | conjugacy mean $\ell_n$; the length depends on the path (§6.2) |
| `elapsed_time` | yes | wall clock |

---

## 2. EM Steps on Marginal Mixtures

```python
e_step(X, *, backend='jax'|'cpu')        -> EStepResult  # eta + conjugacy ℓ_n
m_step(eta, **kw)                        -> MarginalMixture       # full update
m_step_normal(eta)                       -> MarginalMixture       # MCECM cycle 1
m_step_subordinator(eta, **kw)           -> MarginalMixture       # MCECM cycle 2
compute_eta_from_model()                 -> stats pytree          # public prior moments
em_convergence_params()                  -> pytree                # hybrid-RMS diagnostic
```

`e_step` returns {py:class}`~normix.fitting.eta.EStepResult`: aggregated
expectation parameters (`eta`) plus the conjugacy mean log-likelihood
$\ell_n(\theta)$ at the E-step parameters. $\ell_n$ is *not* a field of
{py:class}`~normix.fitting.eta.NormalMixtureEta` — `affine_combine` /
shrinkage would mix it — and is not a cache on the model. The first six
fields of `FactorMixtureStats` are identical to `NormalMixtureEta`, so
shrinkage targets and rule weights port across the two families (see
{doc}`mixtures` §7).
{py:meth}`~normix.mixtures.marginal.MarginalMixture.marginal_log_likelihood`
stays the public standalone method (one Bessel pass per observation).

### 2.1 Stopping: Aitken remaining gap of $\ell_n$

`converged` is the Aitken remaining gap of the mean log-likelihood
$\ell_n$ in nats per observation ({ref}`McLachlanKrishnan2008 <mclachlankrishnan2008>`). With three consecutive values $\ell_{t-1},\ell_t,\ell_{t+1}$,

$$
\Delta_1 = \ell_t - \ell_{t-1},\qquad
\Delta_2 = \ell_{t+1} - \ell_t,\qquad
a = \Delta_2/\Delta_1,
$$

stop when $\ell_\infty - \ell_{t+1} = a\Delta_2/(1-a) < \mathtt{tol}$
for $\Delta_1 > 0$ and $0 \le a < 1$. Earliest stop is `n_iter=3`.
Default $\mathtt{tol}=10^{-3}$ is a remaining gap of $10^{-3}$ nats/obs.
A negative $\Delta\ell$ under plain EM is a bug detector (Aitken is
not a stop); under scalar-$\tau$ MAP shrinkage the tracked sequence is
the penalised objective $\ell_n + \tau(\theta\cdot\eta_0 - \psi)$.

$\ell_n(\theta_t)$ comes from the E-step at $\theta_t$. Posterior GIG
conjugacy already evaluates $\psi_{\mathrm{post}}$ from
`BesselMoments.log_k`:

$$
\log f(x) = \log h(x) + \psi_{\mathrm{post}} - \psi,
\qquad
\log h(x) = -\tfrac{d}{2}\log(2\pi) - \tfrac12\log|\Sigma|
+ \gamma^\top\Sigma^{-1}(x-\mu).
$$

$\psi$ is the subordinator log-partition in the GIG convention
(`subordinator().to_gig().log_partition()`). InverseGaussian stores
$\tfrac12\log(2\pi)$ in $h$, so its own $\psi$ is the wrong gauge for
this identity. Gamma / InverseGamma / GIG already match.

Zero extra *per-observation* Bessel calls relative to the E-step (the
prior $\psi$ is a scalar). The same $\ell_n$ is
valid for every regularisation (`none` / `det_sigma_one` /
`det_sigma_x` / `a_eq_b`): they reparametrise along the $Y\to sY$ orbit
and leave the density unchanged. MCECM uses $\ell_n$ from the first
E-step of the cycle. `EMResult.log_likelihoods` stores that sequence
when the fitter records it.
Section 6.2 lists the length on each path.
The fitted model is one M-step ahead of the last stored value.

The previous stop — hybrid-RMS on `em_convergence_params()` =
$(\mu,\gamma,L_\Sigma)$, subordinator excluded — reported
`converged=True` while the mixer was still travelling. The 2026-09-05
review VG experiment (2000 draws, $Y_i\sim\mathrm{Gamma}(0.7,0.7)$,
init $\alpha=\beta=2$) stopped at $\alpha\approx 1.59$; continuation
recovered the generating shape $0.7$. The additive $1$ in the RMS
denominator also stopped $X\mapsto 0.001\,X$ after one iteration.

Parameter change became the stop in [`e516372`](https://github.com/xshi19/normix/commit/e516372ff1a342e1d569cbf0a8ab2aebe7bc9fcd).
[PR #75](https://github.com/xshi19/normix/pull/75) made hybrid-RMS the stop.
[PR #117](https://github.com/xshi19/normix/pull/117) replaced that stop with the Aitken gap.

### 2.2 Hybrid-RMS diagnostic

`em_convergence_params()` still returns a pytree whose leaf-wise
hybrid-RMS change is stored in `EMResult.param_changes`:

| Marginal | Returns |
|---|---|
| `NormalMixture` | $(\mu, \gamma, L_\Sigma)$ |
| `FactorNormalMixture` | $(\mu, \gamma, \Sigma = F F^\top + \mathrm{diag}(D))$ |

Returning $\Sigma$ from `FactorNormalMixture` (rather than $(F, D)$)
sidesteps the $r \times r$ orthogonal gauge of $F$. `_param_change`
is

$$
\max_{\text{leaves}}\;
\frac{\mathrm{rms}(\Delta)}{1 + \mathrm{rms}(\theta)},
\qquad
\mathrm{rms}(v) = \|v\|_2 / \sqrt{m},\quad m = |v|.
$$

The additive $1$ avoids near-zero-$\mu$ inflation from a pure relative
$\|\Delta\|/\|\theta\|$. RMS keeps a fixed diagnostic roughly
dimension-free. It is not `converged`.

---

## 3. η-Update Rules: Two Layers

Online and shrinkage updates compose. The current abstraction has two
layers so future ML-style predictors can plug in without an API revision.

```python
class EtaUpdateRule(eqx.Module):
    """Most general: η_t = rule(η_{t-1}, η̂)."""
    def initial_state(self) -> dict: ...
    def __call__(self, eta_prev, eta_new, step, batch_size, state)
        -> tuple[EtaLike, dict]: ...

class AffineRule(EtaUpdateRule):
    """Specialisation: η_t = a + b·η_{t-1} + c·η̂."""
    def weights(self, step, batch_size, state)
        -> tuple[Optional[EtaLike], Weight, Weight, dict]: ...
```

`__call__` (rather than `predict` / `apply`) is the Equinox idiom:
a module **is** its forward pass, like `eqx.nn.Linear(x)`.

| Rule (concrete) | Layer | Stored | $(a, b, c)$ |
|---|---|---|---|
| `IdentityUpdate` | affine | — | $(0, 0, 1)$ |
| `EWMAUpdate` | affine | `w` | $(0, 1-w, w)$ |
| `RobbinsMonroUpdate` | affine | `tau0` | $c = 1/(\tau_0 + t)$ |
| `SampleWeightedUpdate` | affine | (state-only `cumulative_n`) | $n/(n+m), m/(n+m)$ |
| `AffineUpdate` | affine | `a, b, c` directly | as-is |
| `Shrinkage` | non-affine combinator | `base, eta0, tau` | derived (see §4) |

### 3.1 Generalised `affine_combine`

`affine_combine(eta_prev, eta_new, b, c, a=None)` accepts three weight
forms via `jax.tree.map`:

| Form | Math | Use case |
|---|---|---|
| Scalar (or 0-d `jax.Array`) | $b\cdot I_n$ broadcast to every leaf | EWMA, Robbins–Monro, uniform shrinkage |
| Stats-shape pytree | block-diagonal: leaf-wise multiply | per-field / per-element shrinkage |
| Callable `η → η` | arbitrary linear operator | user-supplied; e.g. wrap `eqx.nn.Linear` |

`eta_prev` is rebased to `eta_new.origin` first, and the result keeps that
origin. Weight pytrees and the shift `a` are not coordinates: their `origin`
leaves are ignored, so a six-field weight such as a Σ-only `tau` works
unchanged. `a` is added in `eta_new`'s coordinates.

We do **not** ship a flat $n \times n$ matrix form. That would force
the public API to commit to a flatten order across $(s_1,\dots,s_6)$,
leaking the contract into every user script. Users who want a true
$n \times n$ linear operator wrap an `eqx.nn.Linear` inside a custom
rule and use `jax.flatten_util.ravel_pytree` locally.

### 3.2 State and trainability

`eqx.Module` is immutable. Anything that genuinely changes per iteration
(cumulative sample count, RNN hidden state, momentum buffers) lives in
`state`, threaded by the fitter:

```python
state = rule.initial_state()
for step in range(...):
    eta_t, state = rule(eta_prev, eta_new, step, batch_size, state)
```

Pure rules round-trip an empty `state = {}` at zero cost. Every JAX-array
leaf of an `eqx.Module` is automatically a parameter visible to
`jax.grad` / `optax`. The scan body is array code.
Eager `jax.grad` through an EWMA weight in `fit` matches a central difference.
An outer `jax.jit` of `fit` concretizes the host result, so that gradient stops.
Meta-learning of those step sizes is not a current goal.

---

## 4. Penalised EM via the `Shrinkage` Combinator

### 4.1 Theory recap (η-affine derivation)

For an exponential family with log-partition $\psi$, the penalised
M-step solves

$$
\theta_{k+1} = \arg\max_\theta\,\theta^\top\Bigl(\hat\eta_k + \tau\,\eta_0\Bigr) - (1+\tau)\psi(\theta)
$$

which is identical to ordinary MLE on the **shrunk expectation**

$$
\hat\eta_k^{\,\text{shrunk}} = \tfrac{1}{1+\tau}\hat\eta_k + \tfrac{\tau}{1+\tau}\eta_0.
$$

This generalises in two directions:

1. **Per-field $\tau$.** Replace the scalar by a pytree
   $\tau \in \eta$-shape. Setting $\tau$ non-zero only on the
   $E[X X^\top/Y]$ leaf shrinks **only** $\Sigma_{k+1}$.
2. **Composition with running rules.** Replace $\hat\eta_k$ by
   $\mathrm{base}(\eta_{k-1},\hat\eta_k)$ — Robbins–Monro, EWMA,
   or sample-weighted updates. `affine_combine` applies the weights
   to the corresponding fields.

### 4.2 The combinator

```python
class Shrinkage(EtaUpdateRule):
    """η_t = (τ/(1+τ)) ⊙ η_0 + (1/(1+τ)) ⊙ base(η_{t-1}, η̂).

    base : EtaUpdateRule    (e.g. IdentityUpdate, RobbinsMonroUpdate)
    eta0 : NormalMixtureEta or FactorMixtureStats   (the prior)
    tau  : scalar | stats-shape pytree
    """
    base: EtaUpdateRule
    eta0: EtaLike
    tau:  Union[jax.Array, EtaLike]

    def initial_state(self):
        return self.base.initial_state()
```

`Shrinkage` lives one level above `AffineRule`: even though its action
on η is affine, its `base` may be an arbitrary `EtaUpdateRule` (including
non-affine predictors).

For both `NormalMixtureEta` and `FactorMixtureStats`, the constructor
requires the same τ for `E_inv_Y`, `E_Y`, and `E_log_Y`. Each Gaussian
or latent-factor field can have its own weight. A mismatch raises
`ValueError` for concrete weights and triggers `equinox.error_if` for
traced weights, including when the fitter supplies the target.

### 4.3 Why a combinator (not `ShrunkX` copies)

Composing shrinkage with a running rule by hand requires getting the
algebra right twice. The combinator does it in one place. The four
hypothetical `ShrunkRobbinsMonro` / `ShrunkEWMA` / `ShrunkSampleWeighted`
/ `ShrunkIdentity` classes collapse into one `Shrinkage(base, eta0, tau)`
with no behaviour lost.

### 4.4 Usage patterns

| Use case | Construction |
|---|---|
| Batch EM, uniform shrinkage | `Shrinkage(IdentityUpdate(), eta0, tau)` |
| Batch EM, Σ-only shrinkage | `Shrinkage(IdentityUpdate(), eta0, tau_pytree)` |
| Robbins–Monro online + shrinkage | `Shrinkage(RobbinsMonroUpdate(τ0), eta0, tau)` |
| EWMA + shrinkage | `Shrinkage(EWMAUpdate(w), eta0, tau)` |
| Sample-weighted + shrinkage | `Shrinkage(SampleWeightedUpdate(), eta0, tau)` |

The current `ShrinkageUpdate` class was removed (pre-1.0 rename); users
now construct `Shrinkage(IdentityUpdate(), eta0, tau)` explicitly.

Any `eta_update` selects the Python loop.
`EWMAUpdate` and `RobbinsMonroUpdate` take that path.
The loop calls `bool` on traced flags, so `fit` stops tracing there.
The wrapped rule can be any callable, so the fitter does not treat that loop as traceable.

### 4.5 Shrinkage targets

The four `eta0_*` builders return the model's exact expectations. Full and
univariate models return six statistics. For factor models, `eta0_from_model`
also returns the four latent-factor statistics.

| Builder | Effect |
|---|---|
| `eta0_from_model(model)` | prior = current model's η (L2 trust-region in η-space) |
| `eta0_isotropic(model, σ²)` | $\Sigma_0 = \sigma^2 I_d$ |
| `eta0_diagonal(model, diag)` | $\Sigma_0 = \mathrm{diag}(s^2)$ |
| `eta0_with_sigma(model, Σ₀)` | arbitrary user-supplied PSD matrix |

The dispersion-substitution builders use the supplied $\Sigma_0$ and keep the
model's location, skewness and subordinator. As in `compute_eta_from_model()`,
a nonexistent moment is $+\infty$. In particular, for $\alpha\le1$ the VG
inverse moment $E[1/Y]$ and the NInvG forward moment $E[Y]$ diverge.

`Shrinkage(base, tau=tau)` uses the fitter's finite reference to the initial
model. EM uses the same reference to initialize running statistics and to
reconstruct them after inner minibatch iterations. An explicit `eta0` must
have finite entries.

For VG and NInvG at $0<\alpha\le1$, EM keeps $E[\log Y]$ and the finite
mixing moment $\alpha/\beta$ at the fitted shape. It substitutes
$\max(11\beta/\alpha,\,\beta\exp(-\psi(\alpha)))$ for the divergent moment
and builds the location and factor statistics from these finite values.
Here $\psi$ is the digamma function. The first bound keeps the product at
least 11. The second gives $E[1/Y]\ge\exp(-E[\log Y])$ for VG and
$E[Y]\ge\exp(E[\log Y])$ for NInvG. If the bound exceeds floating-point
range, EM reports an error. For $\alpha>1$ it uses all exact moments.

The normal M-step rejects
nonfinite statistics, nonpositive mixing moments $E[Y]$ or $E[1/Y]$, and
violations of $E[Y]E[1/Y]\ge1$ beyond roundoff. The factor M-step also
requires a nonsingular Schur block that is positive definite up to roundoff.
A violation raises `ValueError` eagerly. Under tracing, both the M-step
and the shrinkage constructor use `equinox.error_if`. With the default
`EQX_ON_ERROR=raise`, `equinox.filter_jit` reports
`equinox.EquinoxRuntimeError`. Plain `jax.jit` wraps the callback error
and preserves the diagnostic message.

### 4.6 Choosing $\tau$ and $\Sigma_0$

Practical guidance (the scalar τ has the interpretation "the prior
contributes the same weight as $n_{\text{prior}} = \tau\,n$
pseudo-observations"):

| Regime | Suggested $\tau$ | Notes |
|---|---|---|
| $n \gg d$ | $0$ – $0.05$ | Shrinkage rarely helps |
| $n \approx d$ | $0.1$ – $1$ | Sample $\Sigma$ ill-conditioned |
| $n < d$ | $\geq 1$ | Required for invertibility |
| Online streaming | match base rule's horizon | E.g. $\tau \sim 1/T$ |

Cross-validation on held-out $\log f(x_{\text{test}})$ is the default;
running fits across a τ-grid maps to `jax.vmap` over the rule's leaves.

---

## 5. Covariance Regularisations

After each M-step the fitter optionally rescales the model. The
regularisation family is enumerated by
`BatchEMFitter._REGULARIZATIONS`:

| Mode | What it enforces | Implementation |
|---|---|---|
| `'none'` (default) | identity | — |
| `'det_sigma_one'` | $\|\Sigma\| = 1$ (the original GH convention) | `model.regularize_det_sigma(0.0)` |
| `'det_sigma_x'` | $\log\|\Sigma\| = \log\|\Sigma_0\|$, the **initial** model's log-determinant | `model.regularize_det_sigma(target)`; target captured once in `fitter._target_log_det = model.log_det_sigma()` at the start of `fit` |
| `'a_eq_b'` | $a = b = \sqrt{ab}$ on the GIG subordinator (orbit invariant) | `model.regularize_a_eq_b()`; no-op for VG / NInvG / MVN |

All four are reparametrisations: the joint density is unchanged. They
move the model along the orbit $Y \to s\,Y$, $\Sigma \to \Sigma/s$,
$\gamma \to \gamma/s$, with the subordinator absorbing the scale.

### 5.1 Why three Σ-targeting modes

| Mode | Use when |
|---|---|
| `'none'` | EM should leave the scale alone (e.g. when downstream code reads $\Sigma$ directly) |
| `'det_sigma_one'` | Comparing across distributions where only the orbit matters; classical GH convention |
| `'det_sigma_x'` | Running multiple distributions on the same data and you want their displayed $(a, b, \gamma)$ on a comparable scale (e.g. the SP500 study compares VG / NIG / NInvG / GH side by side; only `det_sigma_x` keeps GH's `(a, b)` aligned with the others) |

### 5.2 Why `'a_eq_b'` matters separately

GH's $(p, a, b, \gamma)$ has a one-parameter orbit $s$ that rescales
$a, b, \gamma$. The most useful **canonical representative** sets
$a = b = \sqrt{ab}$ — the orbit-invariant pair $(a\cdot b)$ becomes
visible directly. NIG, where $a = \lambda/\mu_{IG}^2$ and $b = \lambda$,
has the same orbit; the canonical representative there is $\mu_{IG} = 1$.
VG (Gamma subordinator, $a = 0$) and NInvG (InverseGamma, $b = 0$) are
already on a degenerate orbit — `'a_eq_b'` is a no-op for those.

### 5.3 The `_rescale` / `_build_rescaled` pattern

Each marginal owns the linear-algebra side of the rescale; the
subordinator-side is delegated to a per-subclass `_build_rescaled`:

```python
class NormalMixture(MarginalMixture):
    def _rescale(self, scale):
        # Σ → Σ/s, γ → γ/s, then defer subordinator to subclass
        L_new = self._joint.L_Sigma / jnp.sqrt(scale)
        gamma_new = self._joint.gamma / scale
        return self._build_rescaled(self._joint.mu, gamma_new, L_new, scale)

    def regularize_det_sigma(self, target_log_det=0.0):
        s = jnp.exp((self._joint.log_det_sigma() - target_log_det) / d)
        return self._rescale(s)

    def regularize_det_sigma_one(self):
        return self.regularize_det_sigma(0.0)

    def regularize_a_eq_b(self):
        # default no-op; overridden by GH and NIG
        return self
```

Per-subclass `_build_rescaled` knows how the subordinator absorbs
$Y \to s\,Y$:

| Subordinator | Stored | $Y \to s\,Y$ rule |
|---|---|---|
| Gamma($\alpha,\beta$) (VG) | `alpha, beta` | $\beta \to \beta/s$, $\alpha$ unchanged |
| InverseGamma($\alpha,\beta$) (NInvG) | `alpha, beta` | $\beta \to \beta\cdot s$, $\alpha$ unchanged |
| InverseGaussian($\mu_{IG},\lambda$) (NIG) | `mu_ig, lam` | $\mu_{IG} \to s\mu_{IG}$, $\lambda \to s\lambda$ |
| GIG($p, a, b$) (GH) | `p, a, b` | $a \to a/s$, $b \to b\cdot s$, $p$ unchanged |

`FactorNormalMixture` follows the same pattern: $F \to F/\sqrt{s}$,
$D \to D/s$, plus the same subordinator rules.

The lesson learned during Phase 4: NIG's `_build_rescaled` was originally
`mu_ig/scale, lam/scale`, which is **wrong** — the correct rule is
`mu_ig·scale, lam·scale`. The orbit invariance test in
`tests/test_regularizations.py` would have caught it (and now does).

---

## 6. Loop Dispatch (Batch)

```python
use_scan = (
    algorithm == 'em'
    and e_step_backend == 'jax'
    and m_step_backend == 'jax'
    and verbose <= 1
    and eta_update is None
)
```

Otherwise → Python `for` loop (CPU backends, verbose tables, or any
`eta_update`).

That scan branch still returns through host code (§6.1).

`IncrementalEMFitter` runs `lax.scan` over minibatch steps when both
backends are `'jax'` and `verbose == 0`; `inner_iter > 1` nests
`lax.fori_loop`. RNG keys are pre-stacked (`_materialize_incremental_subkeys`).

(em-fit-tracing)=
### 6.1 Backends

`e_step_backend` and `m_step_backend` are `'jax'` or `'cpu'`.

`'cpu'` calls host NumPy and SciPy.
That path is eager.
A traced host conversion or `float` cast raises inside the step.
The normal-inverse-Gaussian CPU M-step is closed form and can finish.
Tracing then fails at the Python loop's `bool` check.

`'jax'` is array code.
It runs on the device that holds the input arrays.
The scan body uses this backend.

`BatchEMFitter.fit` still returns on the host.
The tail calls `int` on the iteration count and `bool` on the flags.
It also reads the clock and builds a plain `EMResult`.
`verbose >= 1` prints from that same tail.

`fit` replaces `self.eta_update` for the call and writes the saved rule back.

`BatchEMFitter` defaults to an E-step of `'jax'` and an M-step of `'cpu'`.
`VarianceGamma.fit`, `NormalInverseGamma.fit`, and `GeneralizedHyperbolic.fit` set the E-step to `'cpu'`.
`GeneralizedHyperbolic.fit` also sets `regularization='det_sigma_one'`.
`NormalInverseGaussian.fit` keeps the fitter defaults.

A traced sample skips the empty and non-finite check in `fit`.
Traced weights keep their runtime check.

### 6.2 History lengths

`param_changes` has length `n_iter` when `fit` returns.
`log_likelihoods` follows the path below.

| Situation | Scan | Python loop |
|---|---|---|
| Successful steps, `track_ll=True` | length `n_iter` | length `n_iter` |
| Failed step, `track_ll=True` | length `n_iter`, that attempt's objective, including NaN | length `n_iter - 1`, or `None` when no step succeeded |
| `track_ll=False`, `verbose=0` | `None` | `None` |
| `track_ll=False`, `verbose=1`, normal stop | shape `(1,)`, last objective | shape `(n_iter,)`, full history |
| `track_ll=False`, `verbose=1`, failed step | shape `(1,)`, last accepted objective, or `0` before any acceptance | successful steps only, or `None` when none succeeded |
| `max_iter=0`, `track_ll=True` | shape `(0,)` | `None` |
| `max_iter=0`, `verbose=1`, `track_ll=False` | shape `(1,)`, value `0` | `None` |

On a failed step the scan stores that attempt's objective.
A NaN attempt is stored as NaN.
The loop omits that step and returns `None` when no step succeeded.
With `track_ll=False` and `verbose=1`, the scan stores the last accepted objective.
Before any acceptance that stored value is 0.

A failed step increments `n_iter` and appends one `param_changes` entry.
That entry keeps the recorded change.
A `+inf` change is stored as `[inf]` on both paths.
A NaN change is stored as NaN.

A non-finite mixing update stores the finite normal-block change.
`SolverDidNotConverge` and `ValueError` are caught on the Python loop only.
The loop then stores NaN and omits the log-likelihood.
The scan lets those exceptions leave `fit`.

`verbose >= 2` and `max_iter=0` raise `IndexError` in the loop footer.
With `algorithm='em'` and both backends `'jax'`, `verbose=2` prints `lax.scan` and runs the Python loop.
The same backends with `algorithm='mcecm'` print `Python loop`.

### 6.3 Planned: jittable fit

`EMResult` becomes one `eqx.Module`.
The field `padded` is static.

`fit(..., trim=True)` stays the default.
The result is trimmed to the attempts that ran.
`trim=False` returns NaN-padded buffers of shape `(max_iter,)` and a `mask`.

`trim=False` requires `e_step_backend='jax'` and `m_step_backend='jax'`.
`verbose >= 2` with `trim=False` raises, because that setting prints a Python table.
A separate `run` or `EMRun` entry point was rejected.
Callers keep `fit` and the `trim` argument.

The tests in `tests/test_jit_contract.py` pin today's host concretization.
They call the default trimmed `fit`, which stays non-jittable.
B1 must rewrite them against `fit(..., trim=False)`.
Each lane compares the model, `converged`, `diverged`, `solver_failed`, `n_iter`, the tracked log-likelihood, the mask, and the NaN tail.

`differentiable=False` is the default.
It stops with `lax.while_loop`.
`differentiable=True` uses `lax.scan`, so reverse mode sees the whole fit.

A custom eta rule must be traceable when `trim=False`.

History lengths will be unified.
Each attempted step stores one parameter change and one log-likelihood.
A failed step stores a NaN log-likelihood.
`log_likelihoods` is set only when `track_ll` is true.

---

## 7. Cross-References

- Solvers (η→θ): {doc}`solvers_and_bessel`.
- Why EM rather than NLL gradient descent: {doc}`why_not_gradient_descent`.
- Theory: {doc}`EM algorithm <../theory/em_algorithm>`,
  {doc}`Shrinkage <../theory/shrinkage>`,
  {doc}`Factor analysis <../theory/factor_analysis>`.


## Statistic coordinates

{class}`~normix.fitting.eta.NormalMixtureEta` stores an explicit `origin`,
zero by default. Its location fields are moments of $X-\mathrm{origin}$.
{class}`~normix.fitting.eta.FactorMixtureStats` shares that contract and includes
the translated X–Z cross moment. The M-step restores the origin after computing
the covariance. At large locations this preserves both location and dispersion.

Use {meth}`~normix.fitting.eta.NormalMixtureEta.rebase` to express moments about
another origin. Use {func}`~normix.fitting.eta.affine_combine` for statistic
arithmetic: it aligns origins before combining the moment fields. An ordinary
pytree sum also sums the coordinate metadata and is not a statistic combination.
Raw moments whose covariance digits were already lost cannot be repaired by
changing their origin afterward.

Batch fitting still subtracts the weighted sample mean, or the ordinary mean
when weights are absent. Incremental fitting uses its ordinary sample mean.
Shrinkage targets are translated using their stored origin, including targets
built from another model or with a custom covariance.

## Posterior scale regularization

The E-step applies {data}`~normix.utils.constants.B_POST_FLOOR` only when the
prior GIG scale $b$ is exactly zero, as in variance-gamma. A positive prior
scale is preserved even below that floor, in both mixture hierarchies and both
backends. This keeps the existing VG mode regularization while leaving positive
GH, NIG, and NInvG posterior scales unchanged.
