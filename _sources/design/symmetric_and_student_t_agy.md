# Design Document: Multivariate Student-$t$ and Symmetric Normal Variance–Mean Mixtures in `normix`

> **Provenance.** This page is an independent second design, produced by a different model from the one that wrote {doc}`symmetric_and_student_t`. It was written from the same brief and the repository code at master `5454860`, without access to that page or its predecessor. The text is kept close to verbatim, with Markdown cleanup only. Where the two pages disagree, treat both as proposals to be checked against the code.

## 1. Summary of recommendations

| Decision | Choice | Reason |
|---|---|---|
| Architecture (Option A vs B vs Hybrid) | **Hybrid**: dedicated `StudentT` family (4 classes) + `symmetric: bool = False` fit/M-step constraint on GH, NIG, VG, NInvG | `StudentT` has a different parameter count (no $\gamma$, no $\beta$ gauge), a zero-Bessel closed-form density/E-step, closed-form marginal entropy/CDF, and distinct 4-block EF statistics. Symmetric GH, NIG, and VG still need the 192-node Bessel kernel and identical subordinator M-steps; duplicating 12 more classes buys almost nothing and doubles the maintenance matrix. |
| New public classes | `StudentT`, `JointStudentT`, `UnivariateStudentT`, `FactorStudentT`, plus `StudentTEta` and `FactorStudentTStats` | Mirrors the existing 4-class mixture pattern (`normix/__init__.py`) and gives JAX a discoverable, canonical multivariate Student-$t$ with EM/ECME fitting and factor support. |
| Existing class names & skew-$t$ | **No renames**. Keep `NormalInverseGamma` as the GH skew-$t$; add `from_skew_t` / `regularize_alpha_eq_beta` / `to_student_t` | Preserves naming symmetry across subordinators (`Gamma` $\to$ `VarianceGamma`, `InverseGamma` $\to$ `NormalInverseGamma`, `InverseGaussian` $\to$ `NormalInverseGaussian`, `GIG` $\to$ `GeneralizedHyperbolic`) and avoids collision with Azzalini–Capitanio skew-$t$. |
| Parameterization of `StudentT` | Canonical $(\mu, L_\Sigma, \nu)$ with $Y \sim \mathrm{InvGamma}(\nu/2, \nu/2)$ | Matches SciPy `multivariate_t`, TFP, NumPyro, `QRM::fit.mst`, and `fitHeavyTail::fit_mvt`; eliminates the scale orbit so $\Sigma$ is uniquely identified and `regularization='none'` is the only valid mode. |
| EM E-step for $\gamma = 0$ | **Dedicated closed-form InverseGamma E-step** for `StudentT`, `FactorStudentT`, and symmetric `NormalInverseGamma`; **shared GIG E-step** (with `w2 = 0`, `zw = 0`) for symmetric GH, NIG, VG | Only the InverseGamma subordinator closes to a non-Bessel posterior when $\gamma = 0$. Skipping Bessel removes 192-node quadrature per observation and fixes a $10\times$–$10^{81}\times$ backend-dependent clamp blowup at $d = 1, \nu \le 1$. |
| EM M-step for $\gamma = 0$ | **Dedicated symmetric normal and factor M-steps** ($\mu = s_5/s_1$, $\Sigma = s_6 - s_1\mu\mu^\top$; FA $\mu = q_4/q_1$) | Enforces $\gamma = 0$, drops dependence on $E[Y]$ and $E[X]$, removes the Gaussian-limit singularity $D = 1 - s_1 s_2 \to 0$ (and FA $q_2^2 - q_1 q_3 \to 0$), and works for $d = 1, \nu \le 1$ where $E[Y \mid x] = +\infty$. |
| Student-$t$ fitting algorithm | **PX-ECME** (`algorithm='ecme'`) as default for unpenalized MLE (`lax.scan`-compatible); **exact constrained EM** (`algorithm='em'`) on `StudentTEta` for `Shrinkage` / `IncrementalEMFitter` | PX-EM cuts $\Sigma$ scale convergence rate from $(d+2)/(\nu+d+2)$ to $2/(\nu+d+2)$; ECME solves the observed-likelihood 1-D score for $\nu$ in 5–15 steps even at large $\nu$; exact EM preserves MAP monotonicity under joint-KL `Shrinkage`. |
| Expectation-parameter pytrees | New 4-field `StudentTEta` and 7-field `FactorStudentTStats` (no `E_Y` or `E_X`); existing 6-field `NormalMixtureEta` and 10-field `FactorMixtureStats` for GH, NIG, VG, NInvG | Every field of `StudentTEta` is finite for all $\nu > 0$ (including Cauchy $\nu = 1$), eliminating the E13 pole substitution (`EM_REFERENCE_PRODUCT`) for `StudentT` shrinkage and online EM. |
| Delivery order | 5 PRs, **13.5–17 working days total**; `StudentT` + `UnivariateStudentT` ship in **PR 1 (4–5 days)** | Puts the flagship JAX multivariate Student-$t$ fitter in users' hands first, followed by `FactorStudentT`, symmetric GH/NIG/VG/NInvG, finance/docs, and external benchmarks. |

---

## 2. The math: posterior of $Y \mid X$, E-step, and M-step for $\gamma = 0$

### 2.1 Setup and prior GIG coordinates

In `normix`, a $d$-dimensional normal variance–mean mixture is defined by

$$
X \mid Y = y \sim \mathcal{N}_d(\mu + \gamma y,\; y\Sigma), \qquad Y \sim f_Y(y), \quad y > 0,
$$

with location $\mu \in \mathbb{R}^d$, skewness $\gamma \in \mathbb{R}^d$, positive-definite dispersion $\Sigma = L_\Sigma L_\Sigma^\top \succ 0$ ($\Lambda := \Sigma^{-1}$), and mixing law $Y$ embedded into $\mathrm{GIG}(p, a, b)$ (`normix/mixtures/joint.py::JointNormalMixture._posterior_gig_params`, `normix/mixtures/factor.py::FactorNormalMixture._posterior_gig_params`):

$$
f_Y(y \mid p, a, b) \propto y^{p-1} \exp\!\left(-\frac{1}{2}\left(a y + \frac{b}{y}\right)\right), \qquad y > 0.
$$

Define the three quadratic forms computed by `normix/mixtures/joint.py::JointNormalMixture._quad_forms` and `normix/mixtures/factor.py::FactorNormalMixture._quad_forms`:

$$
q(x) := (x - \mu)^\top \Sigma^{-1} (x - \mu) \ge 0, \qquad
\tilde{q} := \gamma^\top \Sigma^{-1} \gamma \ge 0, \qquad
zw(x) := \gamma^\top \Sigma^{-1} (x - \mu).
$$

### 2.2 Posterior $Y \mid X = x$ with and without $\gamma$

The conditional Gaussian density is

$$
f(x \mid y) = (2\pi)^{-d/2} |\Sigma|^{-1/2} y^{-d/2}
\exp\!\left(-\frac{q(x)}{2y} + zw(x) - \frac{\tilde{q}}{2} y\right).
$$

Multiplying by $f_Y(y)$ and collecting powers of $y$ gives the conjugate GIG posterior

$$
Y \mid X = x \sim \mathrm{GIG}\!\bigl(p_{\mathrm{post}},\; a_{\mathrm{post}},\; b_{\mathrm{post}}\bigr),
\qquad
p_{\mathrm{post}} = p - \frac{d}{2}, \quad
a_{\mathrm{post}} = a + \tilde{q}, \quad
b_{\mathrm{post}} = b + q(x).
$$

Setting $\gamma = 0$ sets $\tilde{q} = 0$ and $zw(x) = 0$, so $a_{\mathrm{post}} = a$. Checking each subordinator:

| Family | Prior $(p, a, b)$ (`to_gig()`) | Posterior with $\gamma \neq 0$ | Posterior with $\gamma = 0$ ($\tilde{q} = 0$) | Closes to non-Bessel? |
|---|---|---|---|---|
| **GH** | $(p, a, b)$, $a, b > 0$ | $\mathrm{GIG}(p - \frac{d}{2},\; a + \tilde{q},\; b + q(x))$ | $\mathrm{GIG}(p - \frac{d}{2},\; a,\; b + q(x))$ | **No** ($a > 0$, $b + q > 0$) |
| **NIG** | $(-\frac{1}{2},\; \frac{\lambda}{\mu_{IG}^2},\; \lambda)$ | $\mathrm{GIG}(-\frac{d+1}{2},\; \frac{\lambda}{\mu_{IG}^2} + \tilde{q},\; \lambda + q(x))$ | $\mathrm{GIG}(-\frac{d+1}{2},\; \frac{\lambda}{\mu_{IG}^2},\; \lambda + q(x))$ | **No** ($a, b > 0$; half-integer order for even $d$ gives elementary polynomials, integer order for odd $d$ is genuinely Bessel) |
| **VG** | $(\alpha,\; 2\beta,\; 0)$, $\alpha, \beta > 0$ | $\mathrm{GIG}(\alpha - \frac{d}{2},\; 2\beta + \tilde{q},\; q(x))$ | $\mathrm{GIG}(\alpha - \frac{d}{2},\; 2\beta,\; q(x))$ | **No** ($a_{\mathrm{post}} = 2\beta > 0$, $b_{\mathrm{post}} = q(x) > 0$ for $x \neq \mu$; Gamma only at exact $x = \mu$ when $\alpha > d/2$) |
| **NInvG** | $(-\alpha,\; 0,\; 2\beta)$, $\alpha, \beta > 0$ | $\mathrm{GIG}(-\alpha - \frac{d}{2},\; \tilde{q},\; 2\beta + q(x))$ | $\mathrm{InvGamma}\!\left(\alpha + \frac{d}{2},\; \beta + \frac{q(x)}{2}\right)$ | **Yes** ($a_{\mathrm{post}} = 0$, $p_{\mathrm{post}} < 0$) |
| **Student-$t$** | $(-\frac{\nu}{2},\; 0,\; \nu)$, $\nu > 0$ | N/A ($\gamma \equiv 0$) | $\mathrm{InvGamma}\!\left(\frac{\nu + d}{2},\; \frac{\nu + q(x)}{2}\right)$ | **Yes** ($a_{\mathrm{post}} = 0$, $p_{\mathrm{post}} < 0$) |

For NInvG with $\gamma = 0$ (and canonical Student-$t$ where $\alpha = \beta = \nu/2$), the posterior is $\mathrm{InvGamma}(\alpha_{\mathrm{post}}, \beta_{\mathrm{post}})$ with $\alpha_{\mathrm{post}} = \alpha + d/2$ and $\beta_{\mathrm{post}} = \beta + q(x)/2$. Its exact conditional moments and GIG-gauge log-partition (base measure $h \equiv 1$, matching `normix/mixtures/marginal.py::MarginalMixture._conjugacy_mean_log_lik`) are:

$$
E[Y^{-1} \mid X = x] = \frac{\alpha_{\mathrm{post}}}{\beta_{\mathrm{post}}} = \frac{\alpha + d/2}{\beta + q(x)/2} \qquad (\text{Student-}t:\; \frac{\nu + d}{\nu + q(x)}),
$$

$$
E[\log Y \mid X = x] = \log \beta_{\mathrm{post}} - \psi_0(\alpha_{\mathrm{post}}) = \log\!\left(\beta + \frac{q(x)}{2}\right) - \psi_0\!\left(\alpha + \frac{d}{2}\right),
$$

$$
E[Y \mid X = x] = \begin{cases}
\dfrac{\beta_{\mathrm{post}}}{\alpha_{\mathrm{post}} - 1} = \dfrac{\beta + q(x)/2}{\alpha + d/2 - 1}, & \alpha + \dfrac{d}{2} > 1, \\[1.5ex]
+\infty, & \alpha + \dfrac{d}{2} \le 1,
\end{cases}
$$

$$
\psi_{\mathrm{post}}(x) = \log\Gamma(\alpha_{\mathrm{post}}) - \alpha_{\mathrm{post}}\log\beta_{\mathrm{post}},
$$

where $\psi_0$ is the digamma function. Notice that $E[Y^{-1} \mid x]$ and $E[\log Y \mid x]$ are **always finite** for every $\alpha > 0$, $d \ge 1$, and $q(x) \ge 0$. By contrast, $E[Y \mid x]$ **diverges identically for every observation** whenever $d = 1$ and $\nu = 2\alpha \le 1$ (including univariate Cauchy, $d = 1, \nu = 1$).

### 2.3 Exact M-step derivation for $\gamma = 0$

Let $\bar{w}_i \ge 0$ with $\sum_{i=1}^n \bar{w}_i = 1$ be the normalized observation weights (`normix/exponential_family.py::_normalize_sample_weight`, equal to $1/n$ when unweighted), and denote the six averaged statistics in `normix/fitting/eta.py::NormalMixtureEta` (shifted by origin $o$, omitted below for readability):

$$
s_1 = \sum_i \bar{w}_i E[Y_i^{-1} \mid x_i], \qquad
s_2 = \sum_i \bar{w}_i E[Y_i \mid x_i], \qquad
s_3 = \sum_i \bar{w}_i E[\log Y_i \mid x_i],
$$

$$
s_4 = \sum_i \bar{w}_i x_i, \qquad
s_5 = \sum_i \bar{w}_i x_i E[Y_i^{-1} \mid x_i], \qquad
s_6 = \sum_i \bar{w}_i x_i x_i^\top E[Y_i^{-1} \mid x_i].
$$

#### Full-covariance normal block ($\gamma = 0$)

With $\gamma = 0$, the expected complete-data log-likelihood decouples as $Q(\mu, \Sigma, \phi_Y) = Q_{\mathrm{norm}}(\mu, \Sigma) + Q_{\mathrm{sub}}(\phi_Y) + \text{const}$, where

$$
Q_{\mathrm{norm}}(\mu, \Sigma) = -\frac{1}{2}\log|\Sigma| - \frac{1}{2}\operatorname{tr}\!\Bigl(\Sigma^{-1}\bigl[s_6 - s_5\mu^\top - \mu s_5^\top + s_1 \mu\mu^\top\bigr]\Bigr).
$$

Setting $\nabla_\mu Q_{\mathrm{norm}} = \Sigma^{-1}(s_5 - s_1\mu) = 0$ and $\nabla_{\Sigma^{-1}} Q_{\mathrm{norm}} = 0$ gives:

$$
\mu_{\mathrm{new}} = \frac{s_5}{s_1}, \qquad
\Sigma_{\mathrm{new}} = s_6 - s_1 \mu_{\mathrm{new}}\mu_{\mathrm{new}}^\top = \sum_{i=1}^n \bar{w}_i E[Y_i^{-1} \mid x_i]\,(x_i - \mu_{\mathrm{new}})(x_i - \mu_{\mathrm{new}})^\top.
$$

Compare this with the skewed update in `normix/mixtures/joint.py::JointNormalMixture._mstep_normal_params`, which computes $D = 1 - s_1 s_2$, $\mu = (s_4 - s_2 s_5)/D$, $\gamma = (s_5 - s_1 s_4)/D$:
1. Even if $\gamma^{(k)} = 0$, the skewed M-step produces $\gamma^{(k+1)} \neq 0$ from finite-sample noise.
2. The symmetric normal M-step **does not use $s_2 = E[Y]$ or $s_4 = E[X]$**.
3. The symmetric normal M-step divides only by $s_1 > 0$, never by $D = 1 - s_1 s_2$, so the Gaussian limit ($Y \to \text{const}$, $D \to 0^-$) is completely non-singular.

#### Factor-analysis normal block ($\gamma = 0$)

For the factor model $X = \mu + \sqrt{Y}(FZ + \varepsilon)$ with $Z \sim \mathcal{N}_r(0, I_r)$ and $\varepsilon \sim \mathcal{N}_d(0, \operatorname{diag}(D))$ (`docs/theory/factor_analysis.md`, `normix/mixtures/factor.py::FactorNormalMixture`), setting $\gamma = 0$ eliminates all terms containing $s_2$, $s_4$, and $s_9 = E[Z Y^{1/2}]$ from both the $Z$ E-step and the complete-data log-likelihood $L_{\mathrm{FA}}$. With $\beta = F^\top (F F^\top + \operatorname{diag}(D))^{-1}$ (`FactorNormalMixture._beta`):

- **Symmetric $Z$ E-step** (replaces `FactorNormalMixture._z_stats_from_six`):
  $$
  s_7 = (s_6 - s_5\mu^\top)\beta^\top, \qquad
  s_8 = \beta(s_5 - s_1\mu), \qquad
  s_{10} = I_r - \beta F + \beta(s_6 - s_5\mu^\top - \mu s_5^\top + s_1\mu\mu^\top)\beta^\top.
  $$
  None of $s_7, s_8, s_{10}$ uses $s_2$ or $s_4$, and $s_9$ is never needed.

- **Symmetric FA M-step** (maximizing $L_{\mathrm{FA}}|_{\gamma=0}$ over $(\mu, F, D)$):
  The first-order conditions are $F s_{10} + \mu s_8^\top = s_7$ and $s_1\mu + F s_8 = s_5$. Substituting $F$ into the $\mu$ equation yields (in the notation of `docs/theory/factor_analysis.md` eq. `fa-aux` and `FactorNormalMixture._mstep_factor_params`):
  $$
  q_1 = s_8^\top s_{10}^{-1} s_8 - s_1 < 0, \qquad q_4 = s_7 s_{10}^{-1} s_8 - s_5,
  $$
  $$
  \mu_{\mathrm{new}} = \frac{q_4}{q_1} = \frac{s_5 - s_7 s_{10}^{-1} s_8}{s_1 - s_8^\top s_{10}^{-1} s_8}, \qquad
  F_{\mathrm{new}} = (s_7 - \mu_{\mathrm{new}} s_8^\top) s_{10}^{-1},
  $$
  $$
  D_{\mathrm{new}} = \max\!\Bigl(\operatorname{diag}(s_6) - 2 s_5 \odot \mu_{\mathrm{new}} + s_1 \mu_{\mathrm{new}}^2 - 2\sum_{k=1}^r s_{7,\cdot k} \odot F_{\mathrm{new},\cdot k} + 2(F_{\mathrm{new}} s_8) \odot \mu_{\mathrm{new}} + \operatorname{diag}(F_{\mathrm{new}} s_{10} F_{\mathrm{new}}^\top),\; D_{\mathrm{floor}}\Bigr).
  $$
  Because $\begin{pmatrix} s_1 & s_8^\top \\ s_8 & s_{10} \end{pmatrix} = E\!\left[\begin{pmatrix} Y^{-1/2} \\ Z \end{pmatrix}\begin{pmatrix} Y^{-1/2} & Z^\top \end{pmatrix}\right]$ and $\mathrm{Cov}(Z \mid X, Y) = (I_r + F^\top D^{-1} F)^{-1} \succ 0$, the Schur complement $-q_1 = s_1 - s_8^\top s_{10}^{-1} s_8$ is strictly positive even in the Gaussian limit $Y \equiv 1$ (where the skewed FA denominator $q_2^2 - q_1 q_3 \to 0$ collapses because $s_8 \to s_9$ and $s_1, s_2 \to 1$).

### 2.4 Sufficient statistics required by each M-step update

| Family ($\gamma = 0$) | Normal / FA M-step inputs | Subordinator M-step inputs | E-step $Y$-moments required | Bessel needed in E-step? |
|---|---|---|---|---|
| **Student-$t$** ($\alpha = \beta = \nu/2$) | $s_1, s_5, s_6$ (+ $s_7, s_8, s_{10}$ for FA) | $s_1, s_3$ (EM/PX-EM) or $q_i$ (ECME) | $E[Y^{-1} \mid x]$, $E[\log Y \mid x]$ (**no $E[Y \mid x]$**) | **No** (closed-form InvGamma) |
| **Symmetric NInvG** ($\alpha, \beta$ free) | $s_1, s_5, s_6$ (+ $s_7, s_8, s_{10}$ for FA) | $s_1, s_3$ (`InverseGamma.from_expectation`) | $E[Y^{-1} \mid x]$, $E[\log Y \mid x]$ (**no $E[Y \mid x]$**) | **No** (closed-form InvGamma) |
| **Symmetric VG** | $s_1, s_5, s_6$ (+ $s_7, s_8, s_{10}$ for FA) | $s_2, s_3$ (`Gamma.from_expectation`) | $E[Y^{-1} \mid x]$, $E[Y \mid x]$, $E[\log Y \mid x]$ (all 3) | **Yes** (`log_kv_moments`) |
| **Symmetric NIG** | $s_1, s_5, s_6$ (+ $s_7, s_8, s_{10}$ for FA) | $s_1, s_2$ (`InverseGaussian.from_expectation`) | $E[Y^{-1} \mid x]$, $E[Y \mid x]$ ($E[\log Y \mid x]$ unused, free from bundle) | **Yes** (`log_kv_moments`) |
| **Symmetric GH** | $s_1, s_5, s_6$ (+ $s_7, s_8, s_{10}$ for FA) | $s_1, s_2, s_3$ (`GIG.from_expectation`) | $E[Y^{-1} \mid x]$, $E[Y \mid x]$, $E[\log Y \mid x]$ (all 3) | **Yes** (`log_kv_moments`) |

### 2.5 Explicit answer: does EM need a dedicated $\gamma = 0$ path?

- **M-step: YES, for every family.** The normal M-step (and FA M-step) must replace the $2 \times 2$ $(\mu, \gamma)$ system with the $\gamma = 0$ update $\mu = s_5/s_1$ (and FA $\mu = q_4/q_1$). This is required both to enforce $\gamma = 0$ and to avoid the Gaussian-limit singularity $1 - s_1 s_2 \to 0$ and dependence on $E[Y]$. The subordinator M-step is unchanged for GH, NIG, VG, and NInvG; only canonical `StudentT` adds the 1-parameter $\nu$ update (EM, PX-EM, or ECME).
- **E-step: YES for Student-$t$ and symmetric NInvG; only a minor simplification (`w2 = 0, zw = 0`) for symmetric GH, NIG, and VG.**
  - For Student-$t$ and symmetric NInvG, the posterior closes to $\mathrm{InvGamma}(\alpha + d/2, \beta + q(x)/2)$ and $E[Y \mid x]$ is never needed. Routing through `GIG._eta_psi_from_pab_jax` (`normix/distributions/generalized_inverse_gaussian.py`) both wastes a 192-point Bessel quadrature per observation and triggers severe clamp artifacts when $d = 1, \nu \le 1$ (Section 5.2).
  - For symmetric GH, NIG, and VG, the posterior remains interior GIG (with $b_{\mathrm{post}} = q(x)$ floored at `B_POST_FLOOR` for VG). Setting `w2 = 0, zw = 0` skips the $\gamma$ triangular solve and dot products; the `log_kv_moments` call is unchanged.

---

## 3. Class layout and naming

### 3.1 Current catalog

`normix/__init__.py` currently exports 21 distribution classes: 4 positive subordinators (`Gamma`, `InverseGamma`, `InverseGaussian`, `GeneralizedInverseGaussian` / `GIG`), `MultivariateNormal`, and 4 mixture families $\times$ 4 structural variants (`Joint*`, full-$\Sigma$ marginal `*`, `Univariate*`, `Factor*`) = 16 mixture classes, under three bases (`JointNormalMixture`, `MarginalMixture` / `NormalMixture`, `FactorNormalMixture`).

### 3.2 Evaluation of Option A, Option B, and Hybrids

#### Option A: dedicated `Symmetric*` class per family

Creating `Symmetric*` siblings across all 4 families and 4 structural variants adds 16 classes (32 mixture classes total), with names like `FactorSymmetricNormalInverseGaussian` and `JointSymmetricGeneralizedHyperbolic`.

- **Strengths**: Clean pytrees with no `gamma` leaf; distinct XLA traces; exact 5-block joint EF for symmetric GH/NIG/VG.
- **Hard weaknesses**:
  1. **Combinatorial explosion with minimal math payoff on GH, NIG, and VG.** Symmetric GH, NIG, and VG still run the 192-node Bessel quadrature in `log_prob` and `e_step`, still run the exact same subordinator M-steps, and already have zero-safe $\gamma = 0$ moment paths in `normix/mixtures/marginal.py::_normal_mixture_mean`, `_normal_mixture_cov`, and `_normal_mixture_skew_kurt`. Dropping `gamma` saves $<1\%$ of runtime on a Bessel-dominated kernel.
  2. **Redundancy between `SymmetricNormalInverseGamma` and `StudentT`.** Since $X \mid Y \sim \mathcal{N}(\mu, Y\Sigma)$ with $Y \sim \mathrm{InvGamma}(\alpha, \beta)$ equals $t_{2\alpha}(\mu, (\beta/\alpha)\Sigma)$, shipping both creates two classes for one distribution.
  3. **Hierarchy and downstream churn.** `JointNormalMixture` (`normix/mixtures/joint.py`) and `FactorNormalMixture` (`normix/mixtures/factor.py`) declare `gamma: jax.Array` as an `eqx.Module` field, and `normix/finance/{risk,optimization,diversification,functional,transaction_costs}.py` assume `NormalMixture` with `.gamma`. Duplicating all four families doubles the API reference, distribution gallery, divergence pair matrix, and test suite.

#### Option B: fit-time `symmetric=True` only (no new classes)

Keeping all 16 existing classes and adding `fit(..., symmetric=True)` avoids class explosion, **but fails on Student-$t$ and trace-time dispatch**:

1. **Unusable Student-$t$ API.** Users wanting multivariate Student-$t$ would have to instantiate `NormalInverseGamma.from_classical(mu=..., gamma=jnp.zeros(d), sigma=..., alpha=nu/2, beta=nu/2)` and manually rescale `sigma()` by $\beta/\alpha$ after fitting.
2. **50$\times$–500$\times$ runtime penalty in `log_prob`.** `normix/distributions/normal_inverse_gamma.py::NormalInverseGamma.log_prob` delegates to `normix/distributions/generalized_inverse_gaussian.py::_log_gig_partition_ratio`, which uses `jnp.where(interior, scaled, face)`. Under JAX tracing, `jnp.where` executes **both** arms — so calling `NormalInverseGamma.log_prob` with `gamma = 0` still evaluates **two** 192-node `_log_kve` quadratures per observation and discards both results.
3. **Missing Student-$t$ capabilities.** No canonical 1-parameter $\nu$ (no scale orbit), no closed-form marginal `entropy`/`varentropy`/`renyi`, no analytical `UnivariateStudentT.cdf`/`ppf` via `betainc`, and no clean 4-field `StudentTEta` free of the $E[Y]$ divergence at $\nu \le 2$.

#### Static-flag hybrid (rejected): `symmetric: bool = eqx.field(static=True)` on `JointNormalMixture`

Putting a static `symmetric` field on existing mixture classes breaks `ExponentialFamily` contracts and creates JAX autodiff footguns:

1. `ExponentialFamily.sufficient_statistics(x)`, `_log_partition_from_theta(theta)`, `from_natural(theta)`, and `from_expectation(eta)` (`normix/exponential_family.py`) are `@staticmethod` / `@classmethod` methods with no `self`, so they cannot inspect an instance's `self.symmetric` flag.
2. Keeping `gamma: jax.Array` as an array leaf while ignoring it when `symmetric=True` allows `jax.grad` / `eqx.apply_updates` / `replace(gamma=...)` to drift `gamma` off zero silently; making `gamma: Optional[jax.Array] = None` breaks `jax.tree.map` and every caller expecting an array.

#### Recommended Hybrid: Dedicated `StudentT` family + `symmetric: bool = False` on fit/EM for GH, NIG, VG, NInvG

This matches the mathematical boundary: **Student-$t$ is structurally different** (different parameter count, no scale gauge, zero-Bessel closed form, 4-block EF, analytical marginal entropy and 1-D CDF, PX-ECME), while **symmetric GH, NIG, VG, and NInvG** share the Bessel kernel, scale orbit, and subordinator M-steps of their skewed parents and match R `ghyp`'s `symmetric=TRUE` interface (`docs/distributions/ghyp_comparison.md`).

### 3.3 Exact class layout, hierarchy, and naming

No existing classes are renamed (no breaking changes). We add **one new distribution module**, `normix/distributions/student_t.py`, exporting four distribution classes matching the exact existing naming pattern, plus two expectation-parameter pytrees in `normix/fitting/eta.py`:

```
ExponentialFamily(eqx.Module)
├── Gamma, InverseGamma, InverseGaussian, GeneralizedInverseGaussian (GIG), MultivariateNormal
└── _JointLocationScaleMixture(ExponentialFamily)          # NEW internal base: mu, L_Sigma, d, sigma(), log_det_sigma()
    ├── JointNormalMixture                                 # adds gamma; 6-block t(x, y); unchanged public API
    │   ├── JointVarianceGamma
    │   ├── JointNormalInverseGamma
    │   ├── JointNormalInverseGaussian
    │   └── JointGeneralizedHyperbolic
    └── JointStudentT                                      # NEW: adds nu (no gamma); 4-block t(x, y)

MarginalMixture(eqx.Module)
├── _FullCovarianceMixture(MarginalMixture)                # NEW internal base: owns _joint, shared fit/replace/divergences
│   ├── NormalMixture                                      # owns JointNormalMixture; forwards gamma; unchanged public API
│   │   ├── VarianceGamma            (+ UnivariateVarianceGamma)
│   │   ├── NormalInverseGamma       (+ UnivariateNormalInverseGamma)
│   │   ├── NormalInverseGaussian    (+ UnivariateNormalInverseGaussian)
│   │   └── GeneralizedHyperbolic    (+ UnivariateGeneralizedHyperbolic)
│   └── StudentT                                           # NEW: owns JointStudentT (mu, L_Sigma, nu; NO gamma)
│       └── UnivariateStudentT                             # NEW: scalar API + analytical cdf/ppf (no PINV grid)
└── BaseFactorMixture(MarginalMixture)                     # NEW internal base: mu, F, D, Woodbury algebra
    ├── FactorNormalMixture                                # adds gamma, _subordinator; unchanged public API
    │   ├── FactorVarianceGamma
    │   ├── FactorNormalInverseGamma
    │   ├── FactorNormalInverseGaussian
    │   └── FactorGeneralizedHyperbolic
    └── FactorStudentT                                     # NEW: mu, F, D, nu (NO gamma); Woodbury + PX-ECME
```

#### Signature sketches

```python
# normix/distributions/student_t.py
class JointStudentT(_JointLocationScaleMixture):
    mu: jax.Array        # (d,)
    L_Sigma: jax.Array   # (d, d) lower Cholesky of scatter Σ
    nu: jax.Array        # scalar > 0, degrees of freedom
    # subordinator() -> InverseGamma(alpha=nu/2, beta=nu/2)
    # from_classical(cls, *, mu, sigma, nu) -> JointStudentT
    # from_natural(cls, theta) -> JointStudentT
    # from_expectation(cls, eta: StudentTEta | jax.Array, *, px: bool = False, nu_bounds=...) -> JointStudentT
    # to_joint_normal_inverse_gamma(self, *, gamma=None) -> JointNormalInverseGamma
    # to_joint_generalized_hyperbolic(self, *, boundary_eps: float = 0.0) -> JointGeneralizedHyperbolic

class StudentT(_FullCovarianceMixture):
    _joint: JointStudentT
    # Properties: mu, L_Sigma, nu, d, joint; Methods: sigma(), log_det_sigma(), subordinator()
    # log_prob(x), pdf(x), rvs(n, seed=42), project(w) -> UnivariateStudentT
    # mean(), cov(), skewness(), kurtosis()
    # entropy(), varentropy(), renyi(alpha), log_density_power(alpha)          # marginal (closed form!)
    # joint_entropy(), joint_varentropy(), joint_renyi(alpha)                  # joint (via JointStudentT)
    # e_step(X, *, backend='jax', sample_weight=None) -> EStepResult           # StudentTEta
    # m_step(eta, *, px=False, nu_bounds=..., **kw) -> StudentT
    # m_step_normal(eta, *, px=False) -> StudentT
    # m_step_subordinator(eta, *, px=False, nu_bounds=..., **kw) -> StudentT
    # m_step_ecme_subordinator(X, *, sample_weight=None, nu_bounds=...) -> StudentT
    # default_init(cls, X, *, sample_weight=None) -> StudentT
    # from_classical(cls, *, mu, sigma, nu) -> StudentT
    # from_expectation(cls, eta: StudentTEta, **kw) -> StudentT
    # to_normal_inverse_gamma(self, *, gamma=None) -> NormalInverseGamma
    # to_generalized_hyperbolic(self, *, boundary_eps: float = 0.0) -> GeneralizedHyperbolic

class UnivariateStudentT(_UnivariateStudentTMixin, StudentT):
    # from_classical(cls, *, mu, sigma, nu) -> UnivariateStudentT  # scalar sigma = variance Σ
    # cdf(x) via jax.scipy.special.betainc; ppf(q) via pure-JAX Newton/Halley

class FactorStudentT(BaseFactorMixture):
    mu: jax.Array        # (d,)
    F: jax.Array         # (d, r)
    D: jax.Array         # (d,) positive diagonal
    nu: jax.Array        # scalar > 0
    # from_classical(cls, *, mu, F, D, nu) -> FactorStudentT
    # default_init(cls, X, *, r=1, sample_weight=None) -> FactorStudentT
    # project(w) -> UnivariateStudentT
    # to_student_t(self) -> StudentT                             # materializes dense L_Sigma
    # to_factor_normal_inverse_gamma(self, *, gamma=None) -> FactorNormalInverseGamma
```

#### Conversions and skew-$t$ surface

- **Student-$t$ $\to$ Skew-$t$ / GH**:
  - `StudentT.to_normal_inverse_gamma(gamma=None)` returns `NormalInverseGamma` with `alpha = beta = nu / 2` and `gamma = zeros(d)` (or user-supplied `gamma`, making a fitted `StudentT` a 1-line warm start for skewed `NormalInverseGamma.fit`).
  - `StudentT.to_generalized_hyperbolic(boundary_eps=0.0)` lifts via `JointStudentT.to_joint_generalized_hyperbolic` to `(p=-nu/2, a=boundary_eps, b=nu, gamma=0)` (also powers `DEC-1` divergences).
- **Skew-$t$ (`NormalInverseGamma`) $\leftrightarrow$ canonical Student-$t$ gauge**:
  - `NormalInverseGamma.from_skew_t(cls, *, mu, gamma, sigma, nu)` constructs `NormalInverseGamma.from_classical(mu=mu, gamma=gamma, sigma=sigma, alpha=nu/2, beta=nu/2)` — the McNeil–Frey–Embrechts canonical gauge ($\nu/Y \sim \chi^2_\nu$).
  - `NormalInverseGamma.regularize_alpha_eq_beta()` (and `FactorNormalInverseGamma.regularize_alpha_eq_beta()`) rescales along the exact orbit $s = \alpha / \beta$, mapping $(\Sigma, \gamma, \beta) \mapsto (\frac{\beta}{\alpha}\Sigma, \frac{\beta}{\alpha}\gamma, \alpha)$, putting any fitted `NormalInverseGamma` into canonical $\nu = 2\alpha$ coordinates.
  - `NormalInverseGamma.to_student_t()`:
    - When `gamma == 0`, exact conversion to `StudentT(mu=mu, L_Sigma=sqrt(beta/alpha)*L_Sigma, nu=2*alpha)`.
    - For general $\gamma \neq 0$, performs the exact joint KL projection onto `JointStudentT` via `JointStudentT.from_expectation` on the source's ambient $(E[\log Y], E[1/Y], E[X/Y], E[XX^\top/Y])$ (matching `GeneralizedHyperbolic.to_variance_gamma()` in `normix/distributions/generalized_hyperbolic.py:439-453`; reduces identically to the exact map when $\gamma = 0$ after rescaling $\beta/\alpha$!).
- **Why no separate `SkewStudentT` class**: `NormalInverseGamma` already implements the full GH skew-$t$ across all four variants (`Joint`, full, `Univariate`, `Factor`). Adding a second 4-class `SkewStudentT` hierarchy would duplicate `NormalInverseGamma` solely to pin the scale gauge $\beta = \alpha$, and would invite confusion with the Azzalini–Capitanio skew-$t$ (Section 6.4).

### 3.4 Exponential-family and $\eta$ structure for $\gamma = 0$ and `StudentT`

1. **Symmetric constraint in `JointNormalMixture` is $\theta$-affine.**
   In `normix/mixtures/joint.py::JointNormalMixture.natural_params`, $\theta_4 = \Sigma^{-1}\gamma$. Since $\Sigma \succ 0$, $\gamma = 0 \iff \theta_4 = 0$, and then $\theta_3 = -a/2$. Setting $\theta_4 = 0$ is a **linear subspace** of natural parameters. Consequently:
   - The constrained Bregman problem $\min_{\theta:\,\theta_4=0} [\psi(\theta) - \theta^\top \eta]$ is convex with exact closed-form normal solution $\mu = s_5/s_1$, $\Sigma = s_6 - s_1\mu\mu^\top$.
   - Joint divergences (`normix/divergences.py`) via `DEC-1` (`_divergence_lift` into `JointGeneralizedHyperbolic`) remain exact for symmetric-vs-symmetric and symmetric-vs-skewed pairs.

2. **`JointStudentT` is a curved 4-block exponential family.**
   Its sufficient statistics and natural parameters are:
   $$
   t_{\text{sym}}(x, y) = \bigl[\log y,\; y^{-1},\; x y^{-1},\; \operatorname{vec}(x x^\top y^{-1})\bigr] \in \mathbb{R}^{2 + d + d^2},
   \qquad \log h(x, y) = -\frac{d}{2}\log(2\pi)\,\mathbf{1}_{y>0},
   $$
   $$
   \theta = \left[-\frac{\nu}{2} - 1 - \frac{d}{2},\;\; -\frac{\nu + \mu^\top\Lambda\mu}{2},\;\; \Lambda\mu,\;\; -\frac{1}{2}\operatorname{vec}(\Lambda)\right],
   \qquad
   \psi(\theta) = \frac{1}{2}\log|\Sigma| + \log\Gamma\!\left(\frac{\nu}{2}\right) - \frac{\nu}{2}\log\!\left(\frac{\nu}{2}\right).
   $$
   Because $\beta = \alpha = \nu/2$ ties $\theta_2 + \frac{1}{2}\mu^\top\Lambda\mu$ to $\theta_1$, `JointStudentT` follows the exact same `JEF-1` / `DEC-1` contract (see {doc}`exponential_family` § 2.4 for `JEF-1`) as `JointNormalInverseGamma`:
   - `expectation_params()` and `fisher_information()` return ambient $E[t_{\text{sym}}]$ and $\mathrm{Cov}[t_{\text{sym}}]$ in closed form from $W = 1/Y \sim \mathrm{Gamma}(\nu/2, \nu/2)$. Because $W$ has all positive moments and $\mathrm{Var}(\log W) = \psi_1(\nu/2) < \infty$, **every entry of `expectation_params()` and `fisher_information()` is finite for every $\nu > 0$**.
   - `_divergence_lift()` returns `JointGeneralizedHyperbolic(mu, gamma=0, L_Sigma, p=-nu/2, a=0, b=nu)` and `_divergence_eta()` reuses `InverseGamma(nu/2, nu/2)._gig_layout_eta()`. Because both `StudentT` operands have $\theta_3^{\mathrm{GH}} = \theta_4^{\mathrm{GH}} = 0$, the tail-split guard in `normix/divergences.py::kl_divergence_from_eta` gives **exact finite KL divergence between any two `JointStudentT` laws, even for Cauchy ($\nu = 1$)**, and exact $+\infty$ for $D_{\mathrm{KL}}(\text{JointStudentT}_{\nu \le 2} \| \text{JointGH}_{a>0})$.

3. **Dedicated `StudentTEta` and `FactorStudentTStats` pytrees.**
   In `normix/fitting/eta.py`, extract a base `_BaseMixtureEta(eqx.Module)` holding `origin` and `rebase`, with two branches:
   - `NormalMixtureEta(_BaseMixtureEta)` (6 fields) $\to$ `FactorMixtureStats(NormalMixtureEta)` (10 fields): unchanged for GH, NIG, VG, NInvG (both skewed and `symmetric=True`).
   - `StudentTEta(_BaseMixtureEta)` (4 fields: `E_inv_Y`, `E_log_Y`, `E_X_inv_Y`, `E_XXT_inv_Y`, `origin`) $\to$ `FactorStudentTStats(StudentTEta)` (7 fields: adds `E_XZT_inv_sqrtY`, `E_Z_inv_sqrtY`, `E_ZZT`).

   Why `StudentTEta` must omit `E_Y` and `E_X`: `normix/fitting/eta_rules.py::Shrinkage.__init__` rejects any non-finite leaf in `eta0`, and `normix/fitting/eta_rules.py::IdentityUpdate` multiplies `eta_prev` by `b = 0.0` inside `normix/fitting/eta.py::affine_combine` (where `0.0 * inf = nan`). Omitting `E_Y` keeps `StudentT.compute_eta_from_model()` exact and finite for every $\nu > 0$ — no E13 `EM_REFERENCE_PRODUCT` substitution is needed.

---

## 4. EM structure for $\gamma = 0$: E-step, M-step, factor models, shrinkage, and JIT

### 4.1 Fitter and model hooks

Add `symmetric: bool = False` to `BatchEMFitter.__init__` and `IncrementalEMFitter.__init__` (`normix/fitting/em.py`), plus `algorithm='ecme'` to `BatchEMFitter.__init__` (alongside `'em'` and `'mcecm'`), and `nu_bounds: tuple[float, float] | None = None` passed via `m_step_kwargs` (mirroring `alpha_min` in `normix/mixtures/marginal.py::MarginalMixture.fit`):

```python
class BatchEMFitter:
    def __init__(
        self, *,
        algorithm: str = 'em',              # 'em' | 'mcecm' | 'ecme'
        symmetric: bool = False,            # constrain γ = 0 on skewed families (no-op on StudentT)
        max_iter: int = 200,
        tol: float = 1e-3,
        ...
    ): ...
```

On `MarginalMixture` (`normix/mixtures/marginal.py`), extend the EM hooks with default `symmetric: bool = False`:

```python
def e_step(self, X, *, backend='jax', sample_weight=None, symmetric: bool = False) -> EStepResult: ...
def m_step(self, eta, *, symmetric: bool = False, **kwargs) -> MarginalMixture: ...
def m_step_normal(self, eta, *, symmetric: bool = False) -> MarginalMixture: ...
def m_step_subordinator(self, eta, **kwargs) -> MarginalMixture: ...
def m_step_ecme_subordinator(self, X, *, sample_weight=None, **kwargs) -> MarginalMixture: ...
```

**Initialization hygiene at start of `fit`:** In `BatchEMFitter._fit_validated` and `IncrementalEMFitter.fit`, if `self.symmetric` is `True` and `hasattr(model, 'gamma')`, immediately zero `gamma` via `model = model.replace(gamma=jnp.zeros_like(model.gamma))` before iteration 0. This ensures the very first E-step evaluates the exact symmetric log-likelihood and guarantees monotonic ascent from step 1 even if a user starts from a skewed model. Likewise, add `symmetric: bool = False` to `GeneralizedHyperbolic.default_init` and `FactorGeneralizedHyperbolic.default_init` (`normix/distributions/generalized_hyperbolic.py:460,714`) so their 5-iteration NIG/VG/NInvG warm-start sub-fits run with `symmetric=True`.

### 4.2 E-step paths

1. **Symmetric GH, NIG, VG (`NormalMixture.e_step` and `FactorNormalMixture.e_step` with `symmetric=True`):**
   - Hoist `w = solve_triangular(L_Sigma, gamma)` (or `_solve(gamma)` for FA) **outside** `jax.vmap` over `X` in both skewed and symmetric paths (currently `JointNormalMixture._quad_forms` and `FactorNormalMixture._quad_forms` recompute `L^{-1}\gamma` / $\Sigma^{-1}\gamma$ for every observation inside `vmap`!).
   - When `symmetric=True`, skip `w` altogether and pass `w2 = 0.0`, `zw = 0.0` into `_floored_posterior_gig_params` and `_conjugacy_mean_log_lik`.
   - VG retains its `B_POST_FLOOR` guard (`_floored_posterior_gig_params`) identically.
   - For `FactorNormalMixture._z_stats_from_six(..., symmetric=True)`, drop the `gamma` terms from $s_7, s_8, s_{10}$ and set $s_9 = \mathbf{0}_r$ (unused by the symmetric FA M-step).

2. **Student-$t$, `FactorStudentT`, and symmetric `NormalInverseGamma` / `FactorNormalInverseGamma`:**
   - **No Bessel calls in either `backend='jax'` or `backend='cpu'`**.
   - Compute $q_i = \|L_\Sigma^{-1}(x_i - \mu)\|^2$ (or Woodbury `z2` for FA), then:
     $$
     \alpha_{\mathrm{post}} = \alpha + \frac{d}{2}, \qquad
     \beta_{\mathrm{post}, i} = \beta + \frac{q_i}{2}, \qquad
     E[Y_i^{-1} \mid x_i] = \frac{\alpha_{\mathrm{post}}}{\beta_{\mathrm{post}, i}},
     $$
     $$
     E[\log Y_i \mid x_i] = \log \beta_{\mathrm{post}, i} - \psi_0(\alpha_{\mathrm{post}}), \qquad
     \psi_{\mathrm{post}, i} = \log\Gamma(\alpha_{\mathrm{post}}) - \alpha_{\mathrm{post}}\log\beta_{\mathrm{post}, i}.
     $$
     Note that $\psi_0(\alpha_{\mathrm{post}})$ and $\log\Gamma(\alpha_{\mathrm{post}})$ are scalar constants evaluated **once per batch**, not $n$ times.
   - `StudentT` / `FactorStudentT` aggregate into `StudentTEta` / `FactorStudentTStats` (no `E_Y`, no `E_X`, no `E_Z_sqrtY`).
   - Symmetric `NormalInverseGamma` / `FactorNormalInverseGamma` fill `NormalMixtureEta` / `FactorMixtureStats` with exact `E_Y = jnp.where(alpha_post > 1.0, beta_post / safe_denom, jnp.inf)` so the public `e_step` return obeys `MD1` honestly without feeding `E_Y` into the symmetric M-step.

### 4.3 M-step paths

- **`JointNormalMixture._mstep_normal_params_symmetric(eta)`** (also called by `JointStudentT.from_expectation`):
  $$
  \mu_{\mathrm{new}} = \frac{s_5}{s_1}, \qquad
  \Sigma_{\mathrm{new}} = \frac{1}{2}(\tilde\Sigma + \tilde\Sigma^\top) + \texttt{SIGMA\_REG}\, I_d, \qquad
  \tilde\Sigma = s_6 - s_1 \mu_{\mathrm{new}}\mu_{\mathrm{new}}^\top,
  $$
  returning `(_mu + eta.origin, jnp.zeros_like(_mu), cholesky(Sigma_new))` (or `(_mu + eta.origin, cholesky(Sigma_new))` for `JointStudentT`).
  - **Validator (`_checked_symmetric_normal_params`)**: checks ONLY `s_1 > 0` and finiteness of `(s_1, s_5, s_6, origin)` — **never** inspects `E_Y` or `1 - E_inv_Y * E_Y` (unlike `normix/fitting/eta.py::_checked_normal_params`).
- **`FactorNormalMixture._mstep_factor_params_symmetric(eta)`** (also called by `FactorStudentT`):
  Implements the symmetric FA formulas of Section 2.3; validator checks `s_1 > 0`, `-q1 > MSTEP_DENOM_MIN`, and finiteness of `(s_1, s_5, s_6, s_7, s_8, s_10, origin)`.
- **PX-EM vs exact EM on `StudentT` / `FactorStudentT`**:
  - Under unpenalized MLE (`eta_update is None`), divide $\Sigma_{\mathrm{new}}$ by $s_1$ (for `FactorStudentT`, $F_{\mathrm{new}} / \sqrt{s_1}$ and $D_{\mathrm{new}} / s_1$) before the $\nu$ update.
  - Under `eta_update is not None` (including `Shrinkage` and `IncrementalEMFitter`), use `px=False` (exact constrained EM on `StudentTEta`), because the joint-KL MAP penalty is **not** scale-orbit invariant (Section 6.1).

### 4.4 Shrinkage and priors

1. **Symmetric GH / NIG / VG / NInvG**:
   Because $\theta_4 = \Sigma^{-1}\gamma = 0$ is a linear constraint in $\theta$, scalar-$\tau$ `Shrinkage(IdentityUpdate(), eta0, tau)` maximizes the penalized objective $\ell_n(\theta) + \tau(\theta^\top\eta_0 - \psi(\theta))$ over $\{\gamma = 0\}$ simply by passing the shrunk `NormalMixtureEta` into `m_step(eta, symmetric=True)`. In `BatchEMFitter._penalized_objective` (`normix/fitting/em.py:505-524`), `joint.natural_params()` already has $\theta_4 = 0$ when `model.gamma == 0`, so the tracked penalized objective and Aitken stop remain exact with zero extra terms.
2. **`StudentT` and `FactorStudentT`**:
   - `eta0_from_model`, `eta0_with_sigma`, `eta0_isotropic`, and `eta0_diagonal` (`normix/fitting/shrinkage_targets.py`) work on `StudentT` by returning `StudentTEta` (update line 110 from `isinstance(model, NormalMixture)` to `isinstance(model, _FullCovarianceMixture)`).
   - `Shrinkage.__init__` (`normix/fitting/eta_rules.py:247-253`) enforces `tau.E_inv_Y == tau.E_log_Y` for per-field `StudentTEta` / `FactorStudentTStats` weights (matching the single-mixing-law invariant for `NormalMixtureEta`).
   - `BatchEMFitter._penalized_objective` packs `eta0` via a method `joint._pack_eta_for_dot(eta0)` (6 blocks for `JointNormalMixture`, 4 blocks `[E_log_Y, E_inv_Y, E_X_inv_Y, ravel(E_XXT_inv_Y)]` for `JointStudentT`).
   - Because all four fields of `StudentTEta` are finite for every $\nu > 0$, `Shrinkage(base, eta0=None, tau=...)` and `IncrementalEMFitter` work down to $\nu \le 1$ without E13 pole substitution.

### 4.5 JIT and `lax.scan` considerations

- `symmetric: bool` and `algorithm: str` are **static** fields in `config` passed to `normix/fitting/em.py::_em_core` (`@eqx.filter_jit`).
- `use_scan` in `BatchEMFitter._fit_validated` (`normix/fitting/em.py:379-385`) expands from `self.algorithm == 'em'` to `self.algorithm in ('em', 'ecme')`.
- For `StudentT` and `FactorStudentT`, `_fit_defaults()` returns `{'algorithm': 'ecme', 'e_step_backend': 'jax', 'm_step_backend': 'jax'}` (dropping back to `algorithm='em'` when `eta_update` is supplied and `algorithm` was not explicitly passed), so `StudentT.default_init(X).fit(X)` executes **entirely inside a single compiled `lax.scan`** with zero Bessel calls and zero host callbacks (`tests/test_no_host_callbacks.py` passes automatically).
- `IncrementalEMFitter._fit_incremental_scan` (`normix/fitting/em.py:967-1048`) forwards `symmetric=self.symmetric` (static bool) to `e_step` and `m_step`, keeping incremental EM scan-compiled for both `StudentT` and symmetric GH/NIG/VG/NInvG.

---

## 5. Numerics

### 5.1 Unused 192-node Bessel quadrature in `NormalInverseGamma.log_prob` at $\gamma = 0$

In `normix/distributions/normal_inverse_gamma.py::NormalInverseGamma.log_prob` (line 176) and `FactorNormalInverseGamma.log_prob` (line 295), `_log_gig_partition_ratio(-alpha, 0.0, 2*beta, d, q, w2)` calls `normix/distributions/generalized_inverse_gaussian.py::_log_gig_partition` (lines 121–145). Although `_gig_degeneracy_flags` sets `use_invg = True` when `w2 == 0`, JAX traces `jnp.where(interior, scaled, face)` by evaluating **both** arms — executing two 192-node Gauss–Legendre Bessel quadratures (`normix/utils/bessel.py::_log_kve`) per observation and throwing both results away.

`StudentT.log_prob` and `FactorStudentT.log_prob` eliminate Bessel calls completely:

$$
\log f(x \mid \mu, \Sigma, \nu) = \log\Gamma\!\left(\frac{\nu+d}{2}\right) - \log\Gamma\!\left(\frac{\nu}{2}\right) - \frac{d}{2}\log(\pi\nu) - \frac{1}{2}\log|\Sigma| - \frac{\nu+d}{2}\operatorname{log1p}\!\left(\frac{q(x)}{\nu}\right),
$$

using `jnp.log1p(q / nu)` to prevent cancellation when $q(x) \ll \nu$ (including the large-$\nu$ Gaussian regime, where $-(\nu+d)/2 \cdot \operatorname{log1p}(q/\nu) = -q/2 + O(1/\nu)$). For very large $\nu$ ($\nu > 10^8$), `gammaln((nu+d)/2) - gammaln(nu/2) - (d/2)*log(nu/2)` loses digits to subtraction of $O(\nu\log\nu)$ terms; a clean guard (Stirling asymptotic $\frac{d(d-2)}{4\nu} + O(\nu^{-2})$ when $\nu > 10^8$, or enforcing `nu_bounds` during fitting while keeping `log_prob` accurate at arbitrary user-supplied $\nu \le 10^{12}$ via the Lanczos/Stirling ratio) avoids catastrophic cancellation in the Gaussian limit.

### 5.2 Backend-divergent Bessel clamp bug in NInvG E-step at $a_{\mathrm{post}} = 0$

`normix/distributions/generalized_inverse_gaussian.py::GeneralizedInverseGaussian._eta_psi_from_pab_jax` (lines 697–716) and `_expectation_params_batch_cpu` (lines 719–744) do **not** call `_gig_degeneracy_flags`. When `NormalInverseGamma` has $\gamma = 0$, $a_{\mathrm{post}} = 0$ and $p_{\mathrm{post}} = -\alpha - d/2 < 0$, and the two backends clamp $a_{\mathrm{post}}$ to different floors:

- JAX path: `a_safe = LOG_EPS = 1e-30` (`normix/utils/constants.py`).
- CPU path: `a_safe = TINY = 1e-300` (`normix/utils/constants.py`).

When $\alpha + d/2 \le 1$ (which occurs for **$d = 1$ and $\nu = 2\alpha \le 1$**, including univariate Cauchy $\nu = 1$), the true posterior moment $E[Y \mid x] = +\infty$. The Bessel ratio at clamped $a_{\mathrm{safe}}$ diverges with the floor:
- At $d = 1, \nu = 1$ ($p_{\mathrm{post}} = -1$): $E[Y \mid x] \sim b_{\mathrm{post}}(-\log\sqrt{a_{\mathrm{safe}} b_{\mathrm{post}}})$, yielding $\approx 35\, b_{\mathrm{post}}$ on JAX vs $\approx 345\, b_{\mathrm{post}}$ on CPU ($10\times$ backend disagreement).
- At $d = 1, \nu = 0.4$ ($\alpha_{\mathrm{post}} = 0.7$): $E[Y \mid x] \propto b_{\mathrm{post}}^{0.7}\, a_{\mathrm{safe}}^{-0.3}$, yielding $O(10^{9})$ on JAX vs $O(10^{90})$ on CPU ($10^{81}\times$ disagreement), which then corrupts $D = 1 - s_1 s_2$ in `JointNormalMixture._mstep_normal_params`.

The dedicated closed-form InverseGamma E-step for `StudentT` and symmetric `NormalInverseGamma` eliminates this bug completely.

### 5.3 VG inverse-moment singularity persists at $\gamma = 0$

For `VarianceGamma` with $\gamma = 0$, $p_{\mathrm{post}} = \alpha - d/2$, $a_{\mathrm{post}} = 2\beta > 0$, and $b_{\mathrm{post}} = q(x) \ge 0$. As $x \to \mu$, $q(x) \to 0$ still causes $E[Y^{-1} \mid x] \to \infty$ for $\alpha \le d/2 + 1$ and $f(\mu) \to \infty$ for $\alpha \le d/2$ (see {doc}`../theory/em_algorithm` § Variance-gamma). Therefore, symmetric VG must retain both `B_POST_FLOOR = 1e-6` (`_floored_posterior_gig_params`) and the opt-in `fit(alpha_min='density' | 'inverse_moment')` control unchanged.

### 5.4 Gaussian-limit stability and $\psi_0(\alpha) - \log\alpha = \text{target}$

1. **M-step denominator**: Dropping $\gamma$ removes $D = 1 - s_1 s_2$ (and FA $q_2^2 - q_1 q_3$), leaving only $s_1 > 0$ (and FA $-q_1 > 0$). Near the Gaussian limit ($\nu \to \infty$, $\alpha \to \infty$, $\lambda \to \infty$), the symmetric normal/FA M-step stays well-conditioned with condition number $O(1)$.
2. **Digamma inversion guard**: `normix/distributions/gamma.py::_newton_digamma` initializes $\alpha_0 = 0.5 / (-\text{target})$. When $\text{target} \to 0^-$ (Gaussian data) or $\text{target} \ge 0$ (rounding at the boundary), $\alpha_0$ overflows or flips sign. Also note that `normix/distributions/inverse_gamma.py::InverseGamma.from_expectation` currently omits the host Jensen check that `Gamma.from_expectation` performs via `_reject_inadmissible_gamma_eta` (`docs/design/exponential_family.md` §2.5). For `StudentT`, bounding $\nu \in [\nu_{\min}, \nu_{\max}]$ (and checking endpoints before Newton) prevents $\alpha_0$ overflow; adding the matching Jensen check to `InverseGamma.from_expectation` closes the existing gap for NInvG too.

### 5.5 Moment existence and existing skewness inconsistency at $\nu \le 3$

In `normix/mixtures/marginal.py::_normal_mixture_skew_kurt` (lines 140–144):

```python
skew = jnp.where(jnp.isfinite(m3), skew_val, jnp.where(g_zero, 0.0, jnp.inf))
```

When $\gamma_i = 0$ and $\nu \le 3$ ($E[Y^{3/2}] = +\infty$, e.g. Cauchy $t_1$, $t_2$, $t_3$), the third central moment does not exist (its absolute integral diverges), yet `_normal_mixture_skew_kurt` returns `0.0` (pinned by `tests/test_mixture_moments.py::test_symmetric_ninvg_t3_kurtosis_is_inf`). This conflicts with `MD1` (see {doc}`../theory/gh` § Moments), where `cauchy.mean()` explicitly returns `+\infty` rather than $\mu$.

- **Recommendation**: For `StudentT.skewness()` (and as a deliberate cleanup of `_normal_mixture_skew_kurt` in PR 3), return `0.0` only when $\nu > 3$ ($E[Y^{3/2}] < \infty$) and `+\infty` (or `jnp.nan` — `+\infty` matches `MD1`'s uniform sentinel across `mean`/`cov`/`kurtosis`, though `nan` matches `scipy.stats.t(3).stats('s')`; pick **`jnp.inf`** for strict `MD1` consistency or document the single `nan` exception for signed odd moments) for $\nu \le 3$. Update `tests/test_mixture_moments.py::test_symmetric_ninvg_t3_kurtosis_is_inf` in the same PR.

### 5.6 Large-location centering

`StudentTEta` inherits `_moment_origin` (`normix/fitting/eta.py:35-39`) and `rebase(origin)` (`E16`). Because $E[1/Y] = 1$ at the model prior, cancellation in $s_6 - s_1\mu\mu^\top$ is triggered identically when $\varepsilon \|\mu\|^2 s_1 > \texttt{MOMENT\_CANCEL\_ATOL}$, and `BatchEMFitter._fit_validated` / `IncrementalEMFitter.fit` center $X$ at its sample mean before EM and restore it to `mu` afterward.

---

## 6. Student-$t$ specifics

### 6.1 The $\nu$ update: EM vs PX-EM vs ECME

For $X \sim t_\nu(\mu, \Sigma)$ ($Y \sim \mathrm{InvGamma}(\nu/2, \nu/2)$), three monotone updates exist:

1. **Constrained EM** (exact Bregman / curved-EF maximizer on `StudentTEta`, used by `StudentT.from_expectation` and under `Shrinkage` / `IncrementalEMFitter`):
   $$
   \mu_{\mathrm{new}} = \frac{s_5}{s_1}, \qquad
   \Sigma_{\mathrm{new}} = s_6 - s_1 \mu_{\mathrm{new}}\mu_{\mathrm{new}}^\top, \qquad
   \psi_0\!\left(\frac{\nu_{\mathrm{new}}}{2}\right) - \log\!\left(\frac{\nu_{\mathrm{new}}}{2}\right) = 1 - s_1 - s_3.
   $$
   Since $1/y + \log y \ge 1$ for all $y > 0$, $1 - s_1 - s_3 < 0$ strictly, so this reuses `normix/distributions/gamma.py::_newton_digamma` directly with `target = 1.0 - s1 - s3`. Drawback for unpenalized MLE: the scale eigenvalue of $\Sigma$ converges at rate $(d+2)/(\nu+d+2)$ (0.945 at $d=50, \nu=3$), and $\nu$ converges slowly when $\nu \gtrsim 15$.

2. **PX-EM** (Liu, Rubin & Wu 1998 — identical to 2-parameter `InverseGamma` M-step followed by canonical gauge reduction $s = \alpha_{\mathrm{new}}/\beta_{\mathrm{new}} = s_1$):
   $$
   \mu_{\mathrm{new}} = \frac{s_5}{s_1}, \qquad
   \Sigma_{\mathrm{PX}} = \frac{s_6 - s_1 \mu_{\mathrm{new}}\mu_{\mathrm{new}}^\top}{s_1}, \qquad
   \psi_0\!\left(\frac{\nu_{\mathrm{new}}}{2}\right) - \log\!\left(\frac{\nu_{\mathrm{new}}}{2}\right) = -s_3 - \log s_1.
   $$
   (For `FactorStudentT`: $F_{\mathrm{PX}} = F_{\mathrm{new}} / \sqrt{s_1}$, $D_{\mathrm{PX}} = D_{\mathrm{new}} / s_1$.)
   At any unpenalized MLE, taking $\operatorname{tr}(\Sigma^{-1} \nabla_{\Sigma^{-1}}\ell) = 0$ forces $s_1 = 1$, so PX-EM has the **exact same fixed points** as EM, is strictly monotone in $\ell_n$, and accelerates the $\Sigma$-scale convergence rate from $\frac{d+2}{\nu+d+2}$ to $\frac{2}{\nu+d+2}$ (matching the shape-eigenvalue rate; $25\times$ faster at $d=50, \nu=3$). However, under joint-KL `Shrinkage` ($\tau > 0$), $s_1^{\mathrm{sh}} \neq 1$ at the MAP fixed point, so PX-EM must **only** run when `eta_update is None`.

3. **PX-ECME** (Liu & Rubin 1995 + Liu, Rubin & Wu 1998 — **recommended default** `algorithm='ecme'` for `StudentT` and `FactorStudentT`):
   - **CM-step 1**: Update $(\mu, \Sigma)$ (or $(\mu, F, D)$) via PX-EM above.
   - **CM-step 2**: Recompute $q_i = (x_i - \mu_{\mathrm{new}})^\top \Sigma_{\mathrm{new}}^{-1} (x_i - \mu_{\mathrm{new}})$ (one Cholesky `solve_triangular` or Woodbury `_solve`) and maximize the **observed marginal log-likelihood** $\ell(\nu \mid \mu_{\mathrm{new}}, \Sigma_{\mathrm{new}})$ over $\nu \in [\nu_{\min}, \nu_{\max}]$.

   Differentiating $\ell(\nu)$ and simplifying $1 - \frac{\nu+d}{\nu+q_i} = \frac{q_i - d}{\nu + q_i}$ gives the cancellation-free 1-D score and its exact derivative:

   $$
   g(\nu) := 2\frac{\partial \ell}{\partial \nu}
   = \psi_0\!\left(\frac{\nu+d}{2}\right) - \psi_0\!\left(\frac{\nu}{2}\right)
   - \sum_{i=1}^n \bar{w}_i \left[\operatorname{log1p}\!\left(\frac{q_i}{\nu}\right) - \frac{q_i - d}{\nu + q_i}\right] = 0,
   $$

   $$
   g'(\nu) = \frac{1}{2}\psi_1\!\left(\frac{\nu+d}{2}\right) - \frac{1}{2}\psi_1\!\left(\frac{\nu}{2}\right)
   + \sum_{i=1}^n \bar{w}_i \frac{q_i^2 + d\nu}{\nu(\nu + q_i)^2}.
   $$

   **Endpoint behavior and bounds:**
   - As $\nu \to 0^+$: if no observation coincides with $\mu$, $g(\nu) \sim 2/\nu \to +\infty$. If a weight fraction $p_0 = \sum_{i: q_i = 0}\bar{w}_i > 2/d$ sits at $\mu$, the likelihood is unbounded as $\nu \to 0^+$.
   - As $\nu \to \infty$ (with $\bar{q} = d$): the $O(1)$ and $O(\nu^{-1})$ terms cancel identically, leaving
     $$
     g(\nu) = \frac{d(d+2) - \overline{q^2}}{2\nu^2} + O(\nu^{-3}).
     $$
     For heavier-than-Gaussian data ($\overline{q^2} > d(d+2)$), $g(\nu) < 0$ for large $\nu$, guaranteeing an interior root. For Gaussian or platykurtic data ($\overline{q^2} \le d(d+2)$), $g(\nu) > 0$ for all large $\nu$ and the MLE is $\nu^* = +\infty$.
   - **Bounds**: default `nu_bounds = (NU_MIN, NU_MAX)` in `normix/utils/constants.py` with `NU_MIN = 0.05` (allows Cauchy $\nu = 1$ and heavy $\nu < 1$ while preventing degenerate spikes at $q_i = 0$) and `NU_MAX = 1000.0` (indistinguishable from Gaussian to $< 10^{-4}$ nats/obs; avoids chasing $\infty$ on platykurtic samples). User-overridable via `fit(X, nu_bounds=(...))` (matching `alpha_min` threading through static `m_step_kwargs`).
   - **Root solver**: Pure-JAX safeguarded Newton–bisection in $u = \log\nu \in [\log\nu_{\min}, \log\nu_{\max}]$ (`lax.while_loop`, max 30 steps, `tol = 1e-12`). First evaluate endpoints: if $g(\nu_{\max}) \ge 0$, return $\nu_{\max}$; if $g(\nu_{\min}) \le 0$, return $\nu_{\min}$. Otherwise $g(\nu_{\min}) > 0 > g(\nu_{\max})$ brackets a root; each step tries $u_{\text{new}} = u - g(\nu)/(\nu g'(\nu))$ and falls back to the bracket midpoint if $u_{\text{new}} \notin (u_{\mathrm{lo}}, u_{\mathrm{hi}})$. Reuses no Bregman solver (1-D bracketed root-finding is simpler, faster, and guaranteed to converge inside `lax.scan`, analogous to `normix/utils/gammainc.py::gammaincinv`).

### 6.2 Closed-form marginal entropy, varentropy, Rényi, and univariate CDF/PPF

Unlike general Bessel mixtures, `StudentT` admits exact closed-form marginal information measures:

- **Density-power integral** ($q > \frac{d}{\nu+d}$; $+\infty$ otherwise):
  $$
  R(q) = \log\int_{\mathbb{R}^d} f(x)^q\,dx
  = (1 - q)\left[\frac{1}{2}\log|\Sigma| + \frac{d}{2}\log(\pi\nu)\right]
  + q\log\frac{\Gamma((\nu+d)/2)}{\Gamma(\nu/2)}
  + \log\frac{\Gamma((q(\nu+d)-d)/2)}{\Gamma(q(\nu+d)/2)}.
  $$
- **Differential entropy** $H(X) = -R'(1)$:
  $$
  H(X) = \frac{1}{2}\log|\Sigma| + \frac{d}{2}\log(\pi\nu) + \log\Gamma\!\left(\frac{\nu}{2}\right) - \log\Gamma\!\left(\frac{\nu+d}{2}\right)
  + \frac{\nu+d}{2}\left[\psi_0\!\left(\frac{\nu+d}{2}\right) - \psi_0\!\left(\frac{\nu}{2}\right)\right].
  $$
- **Varentropy** $V_H(X) = R''(1)$:
  $$
  V_H(X) = \left(\frac{\nu+d}{2}\right)^2 \left[\psi_1\!\left(\frac{\nu}{2}\right) - \psi_1\!\left(\frac{\nu+d}{2}\right)\right],
  $$
  matching $\pi^2/3$ at $d=1, \nu=1$ (Cauchy) and $d/2$ as $\nu \to \infty$ (Gaussian).
- **Univariate CDF** (`UnivariateStudentT.cdf`): with $t = (x - \mu)/\sigma$, use a cancellation-free body/tail split via `jax.scipy.special.betainc`:
  $$
  F(x) = \begin{cases}
  \tfrac{1}{2} + \tfrac{1}{2}\operatorname{sign}(t)\,I_{\frac{t^2}{\nu+t^2}}\!\left(\tfrac{1}{2},\,\tfrac{\nu}{2}\right), & t^2 \le \nu, \\[1ex]
  \mathbf{1}_{t \ge 0} + (1 - 2\cdot\mathbf{1}_{t \ge 0})\,\tfrac{1}{2}\,I_{\frac{\nu}{\nu+t^2}}\!\left(\tfrac{\nu}{2},\,\tfrac{1}{2}\right), & t^2 > \nu.
  \end{cases}
  $$
- **Univariate PPF** (`UnivariateStudentT.ppf`): pure-JAX Newton–bisection on `cdf(t) = q` using the exact $t$ density as derivative, seeded from $\tan(\pi(q - 1/2))$ for $\nu \le 1$ and the Cornish–Fisher expansion in `ndtri(q)` for $\nu > 1$ (no 4000-point PINV table build).

### 6.3 Moment existence table

| Quantity | `StudentT` ($\gamma = 0$) | `NormalInverseGamma` (GH skew-$t$, $\gamma \neq 0$, $\nu = 2\alpha$) |
|---|---|---|
| Density $f(x)$ | Finite for all $\nu > 0$ | Finite for all $\nu > 0$ |
| Posterior $E[Y^{-1} \mid x]$, $E[\log Y \mid x]$ | Finite for all $\nu > 0, d \ge 1$ | Finite for all $\nu > 0, d \ge 1$ |
| Posterior $E[Y \mid x]$ | Finite iff $\nu + d > 2$ (diverges at $d=1, \nu \le 1$; unused by `StudentT`) | Finite for all $\nu > 0$ ($a_{\mathrm{post}} = \tilde{q} > 0$) |
| Marginal `mean()` | $\mu$ iff $\nu > 1$; $+\infty$ for $\nu \le 1$ | $\mu + \gamma E[Y]$ iff $\nu > 2$; $+\infty$ for $\nu \le 2$ |
| Marginal `cov()` | $\frac{\nu}{\nu-2}\Sigma$ iff $\nu > 2$; $+\infty$ for $\nu \le 2$ | $E[Y]\Sigma + \mathrm{Var}[Y]\gamma\gamma^\top$ iff $\nu > 4$; $+\infty$ for $\nu \le 4$ |
| Marginal `skewness()` | $0$ iff $\nu > 3$; $+\infty$ for $\nu \le 3$ (Section 5.5) | Finite iff $\nu > 6$ |
| Marginal `kurtosis()` (excess) | $\frac{6}{\nu - 4}$ iff $\nu > 4$; $+\infty$ for $\nu \le 4$ | Finite iff $\nu > 8$ |
| Marginal `entropy()`, `varentropy()` | Finite for all $\nu > 0$ | No closed form (`joint_entropy()` only) |
| `CVaR(alpha)` | Finite iff $\nu > 1$; $+\infty$ for $\nu \le 1$ | Finite iff $\nu > 2$ ($\tilde\gamma < 0$) or $\nu > 1$ ($\tilde\gamma \ge 0$) |

### 6.4 Parameter conversions and skew-$t$ conventions in the literature

| Package / Reference | Parameters | Conversion to `normix` |
|---|---|---|
| **SciPy `multivariate_t`** | `loc`, `shape`, `df` | `StudentT.from_classical(mu=loc, sigma=shape, nu=df)` (exact) |
| **TFP `MultivariateStudentTLinearOperator`** | `loc`, `scale` ($L$), `df` | `StudentT(JointStudentT(mu=loc, L_Sigma=L, nu=df))` (exact) |
| **NumPyro `MultivariateStudentT`** | `loc`, `scale_tril`, `df` | `StudentT(JointStudentT(mu=loc, L_Sigma=scale_tril, nu=df))` (exact) |
| **R `QRM::fit.mst`** / **MFE (2005)** | `mu`, `Sigma`, `df` ($\nu$); skew `gamma` | Symmetric: `StudentT(mu, Sigma, nu)`. Skewed: `NormalInverseGamma.from_skew_t(mu=mu, gamma=gamma, sigma=Sigma, nu=nu)` ($\alpha = \beta = \nu/2$) |
| **R `fitHeavyTail::fit_mvt`** | `mu`, `scatter`, `nu` (and factor `B`, `psi`) | `StudentT.from_classical(mu=mu, sigma=scatter, nu=nu)` (factor: `F = B`, `D = psi`) |
| **R `ghyp::student.t`** (default $\chi = \nu - 2$, $\nu > 2$) | `mu`, `sigma` ($\Sigma_g$), `gamma`, `nu`, `chi` | Symmetric: `StudentT.from_classical(mu=mu, sigma=(chi/nu)*Sigma_g, nu=nu)` (square scalar `sigma` if $d=1$). Skewed: `NormalInverseGamma.from_classical(mu=mu, gamma=gamma, sigma=Sigma_g, alpha=nu/2, beta=chi/2)` |
| **Aas & Haff (2006)** (GH skew-$t$) | $\mu, \beta_{\mathrm{AH}}, \delta, \nu, \Delta$ ($\|\Delta\| = 1$) | `NormalInverseGamma.from_classical(mu=mu, gamma=Delta @ beta_AH, sigma=Delta, alpha=nu/2, beta=delta**2/2)`. One polynomial tail (along $+\gamma$), one exponentially damped tail (along $-\gamma$). |
| **Azzalini & Capitanio (2003)** (`sn::mst`) | $\xi, \Omega, \alpha_{\mathrm{AC}}, \nu$ | **Different family (not convertible).** Uses $X = \xi + \sqrt{Y}\,W$ with Azzalini skew-normal $W$ (density involves $T_{\nu+d}$ CDF, polynomial tails in *both* directions). Not a normal variance–mean mixture; out of scope for `normix` and explicitly contrasted in docs. |

---

## 7. Validation and ecosystem comparison

### 7.1 Accuracy validation matrix

1. **SciPy (`scipy.stats.multivariate_t`, `scipy.stats.t`) — unit tests in CI (no R required):**
   - `StudentT.log_prob` / `pdf` vs `multivariate_t.logpdf`: grid $d \in \{1, 2, 5, 20\}$, $\nu \in \{0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 30.0, 500.0\}$, correlated $\Sigma$, $q(x) \in \{0, 10^{-15}, 1, 10^4\}$ — assert `rtol=1e-12, atol=1e-12`.
   - `UnivariateStudentT.cdf` / `ppf` vs `scipy.stats.t.cdf` / `ppf` across $q \in [10^{-12}, 1 - 10^{-12}]$, $\nu \in \{0.5, 1, 2, 5, 100\}$ — assert `rtol=1e-11, atol=1e-12`.
   - `StudentT.entropy()` vs `multivariate_t.entropy()` and numerical quadrature for `varentropy()` / `renyi(q)` across valid $q > d/(\nu+d)$ and $+\infty$ outside the domain.
   - `UnivariateStudentT.fit` vs `scipy.stats.t.fit` ($d=1$) on heavy-tailed ($\nu = 1, 2, 4$) and near-Gaussian ($\nu = 30$) draws.
   - `StudentT.log_prob` == `NormalInverseGamma(gamma=0, alpha=nu/2, beta=nu/2).log_prob` and `FactorStudentT.log_prob` == `StudentT(sigma=F@F.T+diag(D)).log_prob` to `1e-12`.
   - `StudentT` / `FactorStudentT` / symmetric GH, NIG, VG, NInvG: JAX-vs-CPU parity, `lax.scan` vs Python-loop parity, monotone $\ell_n$ (unpenalized) and monotone penalized objective (scalar-$\tau$ `Shrinkage`), weighted EM (`sample_weight`), `d=1, nu <= 1` (Cauchy) finite fitting, `jax.grad` through `log_prob` and `from_expectation`, and zero host callbacks (`tests/test_no_host_callbacks.py`).

2. **R packages (`ghyp`, `QRM`, `fitHeavyTail`) — benchmark harness + saved JSON fixtures for R-free CI:**
   Extend `benchmarks/ghyp_comparison/` (`compare.R`, `compare.py`, `generate_fixture.R`, `tests/data/ghyp_logpdf.json`) with:
   - **`ghyp`**: `fit.ghypmv`, `fit.NIGmv`, `fit.VGmv`, `fit.tmv` (and univariate `*uv`) with `symmetric=TRUE` on `smi.stocks` ($d = 1, 3, 6$) and synthetic samples; cross-score total log-likelihood both ways (assert cross-scored LL agreement $\le 10^{-11}$ at identical parameters and fitted LL within $10^{-5}$ / exceeding R at tight tolerance, matching the existing protocol in `docs/distributions/ghyp_comparison.md`).
   - **`QRM::fit.mst`**: fit canonical $t_\nu$ on `smi.stocks` ($d = 1, 3, 6$) and synthetic $t_\nu$ ($\nu \in \{1.5, 3, 5, 10, 30\}$, $d \in \{2, 5, 20\}$); compare total LL, $(\mu, \Sigma, \nu)$, and iterations.
   - **`fitHeavyTail::fit_mvt`**:
     - Full-covariance: validate `StudentT.fit` including Cauchy ($\nu = 1$) and $\nu \in \{1.5, 3, 5, 20\}$, plus weighted/shrinkage comparison.
     - Factor model: validate `FactorStudentT.fit` against `fitHeavyTail::fit_mvt(X, factors=r)` on $d \in \{10, 30, 50\}$, $r \in \{1, 3\}$ (compare maximized marginal LL and reconstructed $\Sigma = FF^\top + \operatorname{diag}(D)$ to sidestep $F$'s orthogonal gauge).
   - Export frozen JSON fixtures under `tests/data/` so `uv run pytest tests/` verifies R agreement without requiring R in CI.

3. **TFP on JAX and NumPyro — isolated benchmark environment:**
   Because TFP 0.25.0 is incompatible with `jax == 0.9.1` (decisions `S8`, `C6`; see {doc}`solvers_and_bessel` § 3.1), keep TFP and NumPyro **out of `pyproject.toml`** and run comparisons in a standalone script (`benchmarks/bench_student_t_ecosystem.py`) with its own `uv` environment:
   - **Agreement**: `log_prob` max absolute error $\le 10^{-12}$ vs `numpyro.distributions.MultivariateStudentT` and `tfd.MultivariateStudentTLinearOperator` in float64 across $(d, \nu)$; sampling moment / energy-distance checks.

### 7.2 Speed benchmark plan

Measure cold (compile + run) and warm (steady-state, `jax.block_until_ready`, median of 10 runs) wall-clock time on CPU and GPU (NVIDIA CUDA):

| Benchmark | Grid | Competitors |
|---|---|---|
| **Batched `log_prob`** | $n \in \{10^3, 10^4, 10^5\}$, $d \in \{2, 10, 50, 200\}$ | `normix.StudentT` (`jit(vmap(log_prob))`), `normix.NormalInverseGamma(gamma=0)` (quantifies Bessel speedup), NumPyro `MultivariateStudentT`, TFP `MultivariateStudentTLinearOperator`, SciPy `multivariate_t` |
| **Sampling `rvs`** | $n \in \{10^4, 10^5\}$, $d \in \{2, 10, 50, 200\}$ | `normix.StudentT`, NumPyro, TFP, SciPy |
| **Full-$\Sigma$ fitting** | $n \in \{500, 2000, 20000\}$, $d \in \{2, 10, 50, 100\}$, $\nu \in \{1.5, 4, 25\}$ | `normix.StudentT` (ECME vs PX-EM vs EM, CPU & GPU), R `fitHeavyTail::fit_mvt`, R `QRM::fit.mst`, R `ghyp::fit.tmv(symmetric=TRUE)`, plus a JAXopt L-BFGS NLL baseline |
| **Factor fitting** | $n \in \{1000, 5000\}$, $d \in \{50, 200, 500\}$, $r \in \{3, 10\}$ | `normix.FactorStudentT` (CPU & GPU) vs R `fitHeavyTail::fit_mvt(factors=r)` |
| **Symmetric GH/NIG/VG fitting** | `smi.stocks` $d = 3$ and $n = 2500, d = 10$ | `normix` (`symmetric=True` vs `False`) vs R `ghyp` (`symmetric=TRUE`) |

Add micro-benchmarks for `StudentT` `log_prob`, `rvs`, and `fit` (ECME) to `asv_bench/` for regression tracking.

---

## 8. Risks and PR plan

### 8.1 Key risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| **Platykurtic / Gaussian data drives $\nu \to \infty$** | Unbounded $\nu$ stalls EM or causes cancellation in `gammaln((nu+d)/2) - gammaln(nu/2)` | Default `nu_bounds = (0.05, 1000.0)` with explicit endpoint short-circuit in the ECME solver; asymptotic guard in `StudentT.log_prob` for user-supplied $\nu > 10^8$. |
| **Discrete spikes ($q_i = 0$) drive $\nu \to 0^+$** | When weight fraction $p_0 > 2/d$ sits at $\mu$, observed LL diverges as $\nu \to 0^+$ | `NU_MIN = 0.05` lower bound in `nu_bounds`, plus explicit test with duplicated observations at $\mu$. |
| **PX-EM bias under MAP `Shrinkage`** | Dividing $\Sigma$ by $s_1$ breaks monotonicity of the joint-KL penalized objective when $\tau > 0$ | Enforce `px=False` whenever `eta_update is not None`; gate with a contract test checking non-decreasing penalized objective under `Shrinkage` on `StudentT`. |
| **Finance modules assume `.gamma` and `NormalMixture`** | Passing `StudentT` to `CVaR`, `MeanRiskProblem`, `GeneralizedENB`, or `TransactionCostProblem` raises `AttributeError` or `TypeError` | Introduce `_FullCovarianceMixture` base and a `_model_gamma(model)` helper in `normix/finance/` (PR 4), keeping `StudentT` free of a fake `gamma` field. |
| **Breaking `test_symmetric_ninvg_t3_kurtosis_is_inf`** | Changing symmetric skewness at $\nu \le 3$ from `0.0` to `+\infty` alters an existing pinned test | Treat as an explicit, documented decision in PR 3 with `MD1` rationale, or keep `StudentT.skewness()` strictly consistent with `MD1` and align `_normal_mixture_skew_kurt` in the same PR. |
| **Scale-gauge confusion when comparing `StudentT` vs `ghyp::student.t`** | `ghyp` default $\chi = \nu - 2$ returns $\mathrm{Cov}(X)$ instead of scatter $\Sigma$ | Document prominently in `docs/distributions/student_t.md` and `ghyp_comparison.md`; test both `chi = nu` and `chi = nu - 2` conversions explicitly. |
| **TFP / JAX 0.9.1 incompatibility** | Installing TFP breaks `normix`'s pinned `jax==0.9.1` environment | Keep TFP and NumPyro strictly outside `pyproject.toml`; run ecosystem benchmarks in an isolated environment. |

### 8.2 Phased PR plan (Student-$t$ ships first)

| PR | Scope | Key files | Effort (working days) |
|---|---|---|---|
| **PR 1: Core `StudentT` + PX-ECME** | `_JointLocationScaleMixture` & `_FullCovarianceMixture` bases; `JointStudentT`, `StudentT`, `UnivariateStudentT` (zero-Bessel `log_prob`, `rvs`, moments, marginal `entropy`/`varentropy`/`renyi`, analytical `cdf`/`ppf`, `project`, conversions, `DEC-1` divergences); `StudentTEta` (`_BaseMixtureEta`); PX-EM + pure-JAX `algorithm='ecme'` in `BatchEMFitter` (`lax.scan`-compatible); `Shrinkage` & `IncrementalEMFitter` support; `NU_MIN`/`NU_MAX` constants; comprehensive SciPy/Cauchy/JIT/AD/no-host-callback tests. | `normix/distributions/student_t.py`, `normix/mixtures/{joint,marginal}.py`, `normix/fitting/{eta,eta_rules,shrinkage_targets,em}.py`, `normix/divergences.py`, `normix/utils/constants.py`, `normix/__init__.py`, `tests/test_student_t.py` | **4–5** |
| **PR 2: `FactorStudentT`** | Extract `BaseFactorMixture` Woodbury core from `FactorNormalMixture`; add `FactorStudentT` (`project`, `to_student_t`, `to_factor_normal_inverse_gamma`, Woodbury PX-EM + ECME) and `FactorStudentTStats`; high-$d$ ($d=50, r=3$), dense-equivalence, shrinkage, and scan tests. | `normix/mixtures/factor.py`, `normix/distributions/student_t.py`, `normix/fitting/eta.py`, `normix/__init__.py`, `tests/test_factor_student_t.py` | **2.5–3** |
| **PR 3: Symmetric EM (`symmetric=True`) for GH, NIG, VG, NInvG** | Add `symmetric: bool = False` across `BatchEMFitter`, `IncrementalEMFitter`, `NormalMixture`, `FactorNormalMixture`, `JointNormalMixture.from_expectation`, and `GH`/`FactorGH` `default_init`; closed-form InverseGamma E-step for symmetric `NormalInverseGamma` / `FactorNormalInverseGamma`; hoist `w = L^{-1}\gamma` outside `vmap`; add `NormalInverseGamma.from_skew_t`, `regularize_alpha_eq_beta`, `to_student_t`; add Jensen check to `InverseGamma.from_expectation`; align $\nu \le 3$ skewness in `_normal_mixture_skew_kurt`; full + factor + univariate + shrinkage symmetric tests. | `normix/mixtures/{joint,marginal,factor}.py`, `normix/distributions/{generalized_hyperbolic,normal_inverse_gamma,inverse_gamma}.py`, `normix/fitting/{em,eta}.py`, `tests/test_symmetric_em.py` | **3–3.5** |
| **PR 4: Finance integration & documentation** | Support `StudentT` in `normix/finance/{risk,optimization,diversification,functional,transaction_costs}.py` (plus optional closed-form `CVaR` fast path for `UnivariateStudentT`); write `docs/distributions/student_t.md`; update gallery, `scipy_conversion.md`, `ghyp_comparison.md`, `factor_variants.md`, `normal_inverse_gamma.md`, theory pages (`gh.md`, `em_algorithm.md`, `factor_analysis.md`), design docs (`mixtures.md`, `em_framework.md`), and the internal architecture and design decision notes. | `normix/finance/*.py`, `docs/distributions/*.md`, `docs/theory/*.md`, `docs/design/*.md`, internal notes | **2–2.5** |
| **PR 5: Ecosystem validation & benchmarks** | Extend `benchmarks/ghyp_comparison/` with `symmetric=TRUE`, `fit.tmv`, `QRM::fit.mst`, and `fitHeavyTail::fit_mvt` (full + factor); freeze R JSON fixtures in `tests/data/` for R-free CI; add `benchmarks/bench_student_t_ecosystem.py` (SciPy, NumPyro, isolated TFP-on-JAX, R) and `asv_bench/` Student-$t$ benchmarks. | `benchmarks/ghyp_comparison/*`, `benchmarks/bench_student_t_ecosystem.py`, `asv_bench/`, `tests/data/`, `tests/test_ghyp_conversion.py` | **2–3** |

**Total estimated effort: 13.5–17 working days.** PR 1 delivers a complete, standalone, pure-JAX multivariate and univariate `StudentT` with compiled PX-ECME fitting after the first week.
