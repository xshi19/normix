# Student-t distributions and symmetric mixture fitting in normix

> **Provenance.** Independent design produced by `gpt-6.3-astra` (Codex CLI 0.177.1, `max` reasoning effort) from master `5454860`, using the same brief as the other two designs. The model did not see `symmetric_and_student_t.md` (`gpt-6.2-astra`) or `symmetric_and_student_t_agy.md` (`gemini-4-neon-xhigh`). Kept close to verbatim; formatting only.

**Design proposal · Revision `545486024e13` · Read-only review**

Preliminary review by one model, ready for independent technical review. The review covers the distribution implementations, mixture hierarchies, fitting machinery, numerical utilities, design documentation and external ecosystem. I checked the central derivations with independent numerical calculations. The JAX and R comparisons below are a validation plan, without claimed benchmark results.

All repository source paths below are relative to `normix/` unless they begin with `tests/`, `docs/` or `benchmarks/`.

## 1. Summary of recommendations

| Decision | Recommendation | Reason |
|---|---|---|
| Multivariate Student-t | Introduce `StudentT` as a first-class distribution | Discoverable API, identifiable parameters, elementary density and posterior, dedicated fitting |
| Scalar and factor Student-t | Add `UnivariateStudentT` and `FactorStudentT` | Consistent scalar API and a useful high-dimensional estimator |
| Skewed Student-t | Expose through `NormalInverseGamma` and its variants | Exactly the same family after a scale transformation |
| Other symmetric mixtures | Add `symmetric=True` to fitting and `from_symmetric` constructors | Preserve existing distribution types and avoid duplicating the hierarchy |
| Existing names | Keep all four family names | They already describe families containing both symmetric and skewed members |
| E-step | Share posterior geometry, specialize exact boundaries and requested statistics | Symmetry eliminates Bessel functions only in particular families |
| M-step | Implement separate constrained normal and factor updates | The unrestricted optimum followed by setting skew to zero is mathematically incorrect |
| Expectation parameters | Introduce reduced symmetric statistics alongside existing ambient statistics | Avoid computing undefined moments and preserve exponential-family semantics |
| Student-t degrees of freedom | Bounded scalar ECM update by default, optional ECME | Cheap, monotone conditional maximization with a clear acceleration path |
| Numerical policy | Distinguish exact boundaries, small positive parameters and deliberate EM regularization | The three cases have different mathematical behavior |
| Delivery | Ship dense Student-t first | The highest-value feature has the fewest dependencies on the general GIG machinery |

The central recommendation is a **hybrid of Options A and B**.

Student-t deserves its own distribution because it introduces a useful parameterization and substantial computational simplifications. Symmetry in the other families deserves a first-class fitting constraint because their distributions, conversions and most of their numerical machinery remain unchanged.

The important architectural change is inside fitting. A symmetric fit must be able to run without constructing every sufficient statistic of the unrestricted model.

---

## 2. Mathematical structure

### 2.1 Parameterization and posterior derivation

Write the mixture as

$$
Y\sim\operatorname{GIG}(p,a,b),
\qquad
X\mid Y=y\sim N_d(\mu+\gamma y,\;y\Sigma),
$$

where $\Sigma$ is positive definite. Use the GIG convention

$$
f_Y(y)=
\frac{1}{Z(p,a,b)}
y^{p-1}\exp\left[-\frac12\left(ay+\frac{b}{y}\right)\right],
\qquad y>0.
$$

Here $a=\psi$ and $b=\chi$ in the common GH notation. For $a,b>0$,

$$
Z(p,a,b)=2\left(\frac ba\right)^{p/2}K_p(\sqrt{ab}).
$$

The two proper boundary families are

$$
\begin{aligned}
b=0,\quad p>0 &: \quad \operatorname{Gamma}(p,a/2),\\
a=0,\quad p<0 &: \quad \operatorname{InverseGamma}(-p,b/2).
\end{aligned}
$$

Gamma uses a rate parameter. InverseGamma uses the coefficient of $1/y$ in its exponential.

These are the conventions implemented by `distributions/gamma.py::Gamma.to_gig`, `distributions/inverse_gamma.py::InverseGamma.to_gig`, `distributions/inverse_gaussian.py::InverseGaussian.to_gig` and `distributions/generalized_inverse_gaussian.py::GeneralizedInverseGaussian.to_gig`.

Define

$$
\Lambda=\Sigma^{-1},
\qquad r=x-\mu,
\qquad q=r^\top\Lambda r,
\qquad s=\gamma^\top\Lambda\gamma,
\qquad c=\gamma^\top\Lambda r.
$$

Expanding the conditional Gaussian exponent gives

$$
\frac{(r-\gamma y)^\top\Lambda(r-\gamma y)}{y}
=
\frac qy-2c+sy.
$$

Consequently,

$$
f(x,y)\propto
e^c y^{p-1-d/2}
\exp\left[-\frac12\left((a+s)y+\frac{b+q}{y}\right)\right].
$$

The cross term $c$ is independent of $y$. Therefore

$$
\boxed{
Y\mid X=x\sim\operatorname{GIG}(k,A,B),
\quad
k=p-\frac d2,\quad A=a+s,\quad B=b+q.
}
$$

The marginal log-density follows from the same calculation,

$$
\log f_X(x)=
-\frac d2\log(2\pi)
-\frac12\log|\Sigma|
+c+\log Z(k,A,B)-\log Z(p,a,b).
$$

This is already the organizing identity in `mixtures/joint.py::JointNormalMixture._posterior_gig_params`, `mixtures/factor.py::FactorNormalMixture._posterior_gig_params` and `mixtures/marginal.py::MarginalMixture._conjugacy_mean_log_lik`.

### 2.2 What symmetry changes for each family

Setting $\gamma=0$ gives $s=c=0$. The posterior order $k$ and inverse scale $B$ remain unchanged.

| Family | Prior $(p,a,b)$ | General posterior $(k,A,B)$ | Symmetric posterior |
|---|---|---|---|
| GH | $(p,a,b)$ | $(p-d/2,a+s,b+q)$ | GIG$(p-d/2,a,b+q)$ |
| VG | $(\alpha,2\beta,0)$ | $(\alpha-d/2,2\beta+s,q)$ | GIG$(\alpha-d/2,2\beta,q)$ |
| NIG | $(-1/2,\lambda/m^2,\lambda)$ | $(-(d+1)/2,\lambda/m^2+s,\lambda+q)$ | GIG$(-(d+1)/2,\lambda/m^2,\lambda+q)$ |
| NInvG | $(-\alpha,0,2\beta)$ | $(-\alpha-d/2,s,2\beta+q)$ | InverseGamma$(\alpha+d/2,\beta+q/2)$ |
| Student-t | $(-\nu/2,0,\nu)$ | $(-(\nu+d)/2,s,\nu+q)$ | InverseGamma$((\nu+d)/2,(\nu+q)/2)$ |

Here $m$ denotes the inverse Gaussian mean parameter `mu_ig`.

The four existing marginal implementations use these embeddings in `distributions/generalized_hyperbolic.py::GeneralizedHyperbolic.log_prob`, `distributions/variance_gamma.py::VarianceGamma.log_prob`, `distributions/normal_inverse_gaussian.py::NormalInverseGaussian.log_prob` and `distributions/normal_inverse_gamma.py::NormalInverseGamma.log_prob`.

**The main simplification occurs for NInvG and Student-t.** Symmetry puts the posterior exactly on the inverse-gamma boundary.

For GH, VG and NIG, a generic observation still gives an interior GIG posterior. Symmetry eliminates the skew quadratic form and cross term, and reduces the number of required statistics. It generally leaves the Bessel calculation in place.

### 2.3 Posterior moments

Define

$$
u=E[Y^{-1}\mid x],\qquad
v=E[Y\mid x],\qquad
\ell=E[\log Y\mid x].
$$

In the interior,

$$
E[Y^j\mid x]
=
\frac{Z(k+j,A,B)}{Z(k,A,B)}
=
\left(\frac BA\right)^{j/2}
\frac{K_{k+j}(\sqrt{AB})}{K_k(\sqrt{AB})}.
$$

Hence, with $z=\sqrt{AB}$,

$$
\begin{aligned}
u&=\sqrt{\frac AB}\frac{K_{k-1}(z)}{K_k(z)},\\
v&=\sqrt{\frac BA}\frac{K_{k+1}(z)}{K_k(z)},\\
\ell&=\frac12\log\frac BA+\partial_k\log K_k(z).
\end{aligned}
$$

Equivalently,

$$
u=-2\partial_B\log Z,\qquad
v=-2\partial_A\log Z,\qquad
\ell=\partial_k\log Z.
$$

The Bessel identities follow from the [integral representation of $K_\nu$](https://dlmf.nist.gov/10.32#E9).

#### Inverse-gamma boundary

For $A=0$, $B>0$ and $k=-h<0$,

$$
\log Z=\log\Gamma(h)-h\log(B/2).
$$

Thus

$$
\boxed{
u=\frac{2h}{B},\qquad
\ell=\log(B/2)-\psi_0(h),\qquad
v=
\begin{cases}
B/[2(h-1)] & h>1,\\
+\infty & h\le1.
\end{cases}
}
$$

Here $\psi_0$ is the digamma function.

For Student-t this becomes

$$
\boxed{
u_i=\frac{\nu+d}{\nu+q_i},
\qquad
\ell_i=\log\frac{\nu+q_i}{2}
-\psi_0\left(\frac{\nu+d}{2}\right).
}
$$

The forward moment exists exactly when $\nu+d>2$.

#### Gamma boundary

For $B=0$, $A>0$ and $k>0$,

$$
\boxed{
v=\frac{2k}{A},\qquad
\ell=\psi_0(k)-\log(A/2),\qquad
u=
\begin{cases}
A/[2(k-1)] & k>1,\\
+\infty & 0<k\le1.
\end{cases}
}
$$

This occurs in VG at $x=\mu$. If $k\le0$, the integral defining the posterior diverges. There is no proper conditional distribution at that point.

#### NIG and other special orders

The NIG posterior has order $-(d+1)/2$. For even $d$, this is a half-integer, so $u$ and $v$ can be evaluated through finite recurrences without a general Bessel kernel. The identity

$$
K_{1/2}(z)=\sqrt{\frac{\pi}{2z}}e^{-z}
$$

and the Bessel recurrence suffice. See [DLMF §10.39](https://dlmf.nist.gov/10.39#E2) and [§10.29](https://dlmf.nist.gov/10.29).

For odd $d$, the order is an integer. In particular, the univariate NIG posterior has order $-1$ and generally requires Bessel functions.

The half-integer opportunity is independent of symmetry. It becomes especially attractive for NIG because fitting its mixer does not require $\ell$.

### 2.4 Which sufficient statistics are actually needed?

Use normalized nonnegative observation weights $w_i$ with $\sum_i w_i=1$. Write $t_i=x_i-o$, where $o$ is the numerical origin used for location statistics.

The six existing statistics are

$$
\begin{aligned}
s_1&=\sum_i w_i u_i,
&
s_2&=\sum_i w_i v_i,
&
s_3&=\sum_i w_i\ell_i,\\
s_4&=\sum_i w_i t_i,
&
s_5&=\sum_i w_i u_i t_i,
&
s_6&=\sum_i w_i u_i t_i t_i^\top.
\end{aligned}
$$

This is the theory order used by `fitting/eta.py::NormalMixtureEta.rebase` and `mixtures/marginal.py::NormalMixture._aggregate_eta`.

The minimum requirements differ by update.

| Update | Required statistics | Required posterior moments |
|---|---|---|
| Unrestricted dense normal block | $s_1,s_2,s_4,s_5,s_6$ | $u,v$ |
| Symmetric dense normal block | $s_1,s_5,s_6$ | $u$ |
| Unrestricted factor normal block | $s_1,s_2,s_4,s_5,s_6,s_7,s_8,s_9,s_{10}$ | $u,v$ and latent-factor moments |
| Symmetric factor normal block | $s_1,s_5,s_6,s_7,s_8,s_{10}$ | $u$ and reduced latent-factor moments |
| GH mixer | $s_1,s_2,s_3$ | $u,v,\ell$ |
| VG mixer | $s_2,s_3$ | $v,\ell$ |
| NIG mixer | $s_1,s_2$ | $u,v$ |
| NInvG mixer | $s_1,s_3$ | $u,\ell$ |
| Student-t with estimated $\nu$ | $s_1,s_3$ | $u,\ell$ |
| Student-t with fixed $\nu$ | None for mixer | None beyond normal update |

The existing mixer adapters already encode these distinctions in `distributions/generalized_hyperbolic.py::JointGeneralizedHyperbolic._subordinator_from_eta`, `distributions/variance_gamma.py::JointVarianceGamma._subordinator_from_eta`, `distributions/normal_inverse_gaussian.py::JointNormalInverseGaussian._subordinator_from_eta` and `distributions/normal_inverse_gamma.py::JointNormalInverseGamma._subordinator_from_eta`.

An important consequence is that **a symmetric Student-t fit never needs $E[Y\mid X]$**.

The same holds for symmetric NInvG with free $\alpha,\beta$. For symmetric VG and GH, all three mixing moments remain necessary when estimating every mixer parameter.

### 2.5 The constrained dense M-step

Let $m=\mu-o$. Holding the posterior expectations fixed, the normal contribution to the expected complete-data log-likelihood is

$$
Q_N=
-\frac12\log|\Sigma|
-\frac12\operatorname{tr}(\Sigma^{-1}R),
$$

up to parameter-independent terms, where

$$
\begin{aligned}
R={}&s_6-ms_5^\top-s_5m^\top+s_1mm^\top\\
&-(s_4-m)\gamma^\top-\gamma(s_4-m)^\top
+s_2\gamma\gamma^\top.
\end{aligned}
$$

Differentiating with respect to $m$ and $\gamma$ gives the unrestricted normal equations

$$
s_1m+\gamma=s_5,\qquad
m+s_2\gamma=s_4.
$$

Their solution is

$$
m=\frac{s_4-s_2s_5}{1-s_1s_2},
\qquad
\gamma=\frac{s_5-s_1s_4}{1-s_1s_2}.
$$

This is the calculation in `mixtures/joint.py::JointNormalMixture._mstep_normal_params`.

Under the constraint $\gamma=0$, only the first equation remains. Therefore

$$
\boxed{
\mu_{\mathrm{new}}=o+\frac{s_5}{s_1},
\qquad
\Sigma_{\mathrm{new}}=s_6-\frac{s_5s_5^\top}{s_1}.
}
$$

Equivalently,

$$
\Sigma_{\mathrm{new}}
=
\sum_i w_i u_i
(x_i-\mu_{\mathrm{new}})
(x_i-\mu_{\mathrm{new}})^\top.
$$

For equal weights the denominator is $n$. Dividing scatter by $\sum_i u_i$ would implement a different update.

The constrained solution has three advantages.

1. It maximizes the correct objective.
2. It avoids the potentially ill-conditioned denominator $1-s_1s_2$.
3. It remains well-defined when $s_2$ is infinite.

#### Exact counterexample

Consider the univariate observations $(0,1,3)$ with equal weights, initialized at $\mu=\gamma=0$, $\Sigma=1$ and $\nu=3$.

The posterior moments are

$$
u=(4/3,1,1/3),\qquad v=(3/4,1,3).
$$

Direct substitution yields the following updates before numerical regularization.

| Update | $\mu$ | $\gamma$ | $\Sigma$ |
|---|---:|---:|---:|
| Unrestricted | $-15/22$ | $14/11$ | $1/11$ |
| Unrestricted followed by clearing $\gamma$ | $-15/22$ | $0$ | $1/11$ |
| Correct symmetric update | $3/4$ | $0$ | $5/6$ |

I verified these values with exact rational arithmetic.

Initializing at zero skew does not preserve symmetry. Clearing skew after the unrestricted update also produces the wrong location and scatter.

### 2.6 Explicit answer to the E-step and M-step question

**E-step:** share the posterior derivation and interior numerical kernel. Add exact boundary evaluation and a static choice of required statistics. Provide a Bessel-free E-step for symmetric NInvG and Student-t.

**M-step:** implement a dedicated constrained normal update. Factor models also need a dedicated constrained regression. Existing mixer inversions remain valid for the four existing families.

**Fitter:** retain one EM framework. No separate symmetric fitter or family-specific copy of the iteration loop is necessary.

---

## 3. Class layout and public API

### 3.1 The existing architecture

The package separates joint exponential families from marginal distributions. Dense marginals own a joint object. Factor distributions form a sibling hierarchy with their own covariance representation.

The relevant boundaries are `exponential_family.py::ExponentialFamily.from_expectation`, `mixtures/joint.py::JointNormalMixture.from_expectation`, `mixtures/marginal.py::NormalMixture.__init__` and `mixtures/factor.py::FactorNormalMixture.subordinator`.

The four existing distribution families each have dense, univariate, joint and factor implementations. Their special-case mixer inversions and conversions justify retaining those types. Examples include `distributions/normal_inverse_gamma.py::NormalInverseGamma.to_generalized_hyperbolic`, `distributions/variance_gamma.py::JointVarianceGamma._subordinator_from_eta` and `distributions/normal_inverse_gaussian.py::FactorNormalInverseGaussian._subordinator_from_eta`.

The proposed design preserves the separation described in `docs/design/mixtures.md` and mixture design decisions M1–M8 (see also {doc}`exponential_family` § 4.1 and {doc}`em_framework` § 2.2).

### 3.2 Evaluation of the alternatives

| Criterion | Option A — symmetric classes | Option B — fit constraint | Recommended hybrid |
|---|---|---|---|
| Type-level symmetry | Strong | Absent | Strong for Student-t |
| Simplified density | Natural | Requires internal specialization | Direct Student-t density |
| Existing API compatibility | Additional conversion surface | Excellent | Excellent |
| JIT specialization | Through class identity | Through static fit configuration | Both where useful |
| Expectation parameters | New restricted layouts per hierarchy | Can preserve existing public layouts | Shared reduced fitting layouts |
| Number of public types | Up to 16 additional existing-family types | None | Three Student-t types |
| Maintenance | High | Low if implemented carefully | Moderate |
| Discoverability of Student-t | Good | Poor if hidden under NInvG | Excellent |

#### Option A

A symmetric class can omit $\gamma$ from its pytree and make accidental skew impossible. It naturally supports specialized density expressions and gradient calculations.

The cost is substantial. Applying the same pattern consistently would introduce dense, scalar, factor and potentially joint variants for every family. Constructors, replacements, projections, conversions, documentation and test coverage would all expand.

The mathematical benefit is also uneven. Symmetric GH still has a general GIG mixer. Symmetric VG still has a GIG posterior for ordinary observations. Symmetric NIG still has the same posterior order as unrestricted NIG.

These families differ from the existing GH specializations. NIG, VG and NInvG change the parameterization and inversion problem of the mixing distribution. Symmetry chiefly removes a regression coefficient.

#### Option B

A static fit-time constraint preserves the existing parameter representation and requires little public API growth.

Its main weakness is that the returned model can subsequently be modified to have nonzero skew. A later unrestricted fit can also estimate skew again.

This is acceptable for a fitting constraint, provided that the contract is explicit. The model represents the fitted distribution. The fit configuration represents the estimand.

A simplistic implementation that only initializes $\gamma$ to zero, clears it after each update or reuses every ambient sufficient statistic would fail the mathematical and numerical requirements in Section 2.

#### Recommended hybrid

Use Option B for all existing mixture families and Option A for Student-t.

Reconsider additional symmetric classes only if profiling demonstrates a substantial inference-time advantage or users need persistent type-level symmetry outside fitting.

### 3.3 Exact class names

Keep the following names unchanged.

| Family | Dense | Scalar | Factor | Joint |
|---|---|---|---|---|
| GH | `GeneralizedHyperbolic` | `UnivariateGeneralizedHyperbolic` | `FactorGeneralizedHyperbolic` | `JointGeneralizedHyperbolic` |
| NIG | `NormalInverseGaussian` | `UnivariateNormalInverseGaussian` | `FactorNormalInverseGaussian` | `JointNormalInverseGaussian` |
| NInvG | `NormalInverseGamma` | `UnivariateNormalInverseGamma` | `FactorNormalInverseGamma` | `JointNormalInverseGamma` |
| VG | `VarianceGamma` | `UnivariateVarianceGamma` | `FactorVarianceGamma` | `JointVarianceGamma` |

The current public catalog is defined in `__init__.py::__all__`. The corresponding constructors are in each family's `distributions/*.py::Class.from_classical`.

Add three public classes.

| Class | Stored parameters | Purpose |
|---|---|---|
| `StudentT` | $\mu,L_\Sigma,\nu$ | Multivariate Student-t |
| `UnivariateStudentT` | Scalar-compatible representation of the same parameters | Scalar density, distribution function, quantiles and sampling |
| `FactorStudentT` | $\mu,F,D,\nu$ | Low-rank-plus-diagonal Student-t |

Do not introduce `SkewedGeneralizedHyperbolic`, `SymmetricGeneralizedHyperbolic` or an ambiguous `SkewStudentT` alias.

The GH family already includes symmetric members. Renaming it would introduce a misleading distinction and break existing imports without improving the mathematical model.

### 3.4 Remaining distributions

The symmetry feature should cover the entire catalog according to the meaning of each distribution.

| Distribution | Treatment |
|---|---|
| `MultivariateNormal` | Already centrally symmetric around $\mu$. Keep its analytical fit. |
| `Gamma` | Positive-support mixer. No mixture skew coefficient to constrain. |
| `InverseGamma` | Same. |
| `InverseGaussian` | Same. |
| `GeneralizedInverseGaussian` and `GIG` | Same. |
| Four joint mixture classes | Support the fixed-zero regression constraint when fitting observed $(X,Y)$. |
| Four dense and four univariate mixture classes | Support constrained marginal EM. |
| Four factor mixture classes | Support constrained factor EM. |

The relevant existing contracts are `distributions/normal.py::MultivariateNormal.from_expectation`, the four mixer `to_gig` methods cited in Section 2, and `mixtures/joint.py::JointNormalMixture.sufficient_statistics`.

For a joint mixture, symmetry means conditional symmetry of $X\mid Y$ about a common $\mu$. The positive coordinate $Y$ has no central-symmetry requirement.

### 3.5 Proposed construction and fitting API

Short signature sketches follow.

```python
StudentT.from_classical(*, mu, sigma, nu)
StudentT.default_init(X, *, nu=8.0, sample_weight=None)
StudentT.fit(X, *, fit_nu=True, nu_bounds=(1.0, 200.0), ...)
FactorStudentT.from_classical(*, mu, F, D, nu)
UnivariateStudentT.from_classical(*, mu, sigma, nu)
```

For existing mixtures,

```python
GeneralizedHyperbolic.from_symmetric(*, mu, sigma, p, a, b)
GeneralizedHyperbolic.default_init(X, *, symmetric=False, ...)
model.fit(X, *, symmetric=False, ...)
```

Apply the same pattern to the remaining families and factor variants.

For complete-data joint fitting,

```python
JointGeneralizedHyperbolic.fit_symmetric(XY, *, sample_weight=None, ...)
JointGeneralizedHyperbolic.from_expectation(eta, *, symmetric=False, ...)
```

The explicit joint entry point avoids routing a constrained fit through the generic flat exponential-family optimizer. That optimizer currently assumes an ambient natural-parameter problem in `exponential_family.py::ExponentialFamily.fit_mle` and `exponential_family.py::ExponentialFamily.from_expectation`.

The proposed behavioral contracts are as follows.

- `from_symmetric` constructs an ordinary existing-family instance with exact zero skew.
- `symmetric=True` fixes skew throughout fitting, including initialization.
- Existing fit calls retain unrestricted behavior.
- Student-t is intrinsically symmetric. An explicit request for unrestricted skew on `StudentT` should direct the caller to NInvG.
- A symmetric fit of an existing family returns that same concrete family.
- A subsequent unrestricted fit remains possible.

### 3.6 Student-t storage and implementation boundary

Implement `StudentT` as a concrete `MarginalMixture` with its own immutable fields. `FactorStudentT` should use the same fitting interface and share factor geometry through private functions.

The current dense `NormalMixture` stores `_joint` and forwards `gamma`, while the factor hierarchy stores normal and mixing parameters directly. See `mixtures/marginal.py::NormalMixture.__init__`, `mixtures/marginal.py::NormalMixture.replace` and `mixtures/factor.py::FactorNormalMixture.replace`.

Subclassing `NormalInverseGamma` while retaining its complete storage would expose redundant $\alpha,\beta,\gamma$ parameters. Users could then construct an object whose type says Student-t while its fields specify another distribution.

Instead:

- Store $\nu$ exactly once.
- Construct `InverseGamma(nu/2, nu/2)` through `subordinator()`.
- Provide an explicit conversion to `JointNormalInverseGamma`.
- Reuse internal Cholesky, Woodbury, fitting and scalar utilities.
- Avoid an additional `JointStudentT` class initially.

The joint representation is useful for exponential-family operations. Refitting the converted joint as unrestricted NInvG loses the Student-t constraint, which should be documented.

Match the existing single-observation `log_prob` convention and `rvs(n, seed)` interface. Add a key-based sampling entry point for JAX workflows.

Dense and factor Student-t should project to `UnivariateStudentT` with location $w^\top\mu$ and scatter $w^\top\Sigma w$. The existing projection convention is implemented in `mixtures/marginal.py::NormalMixture.project`.

For scalar Student-t, use the incomplete-beta CDF and a reliable inverse rather than constructing a general mixture quantile grid for every call. Keep reusable quantile tables available where appropriate, following `mixtures/marginal.py::_UnivariateNormalMixtureMixin.quantile_table` and `utils/rvs.py::QuantileTable.ppf`.

---

## 4. EM architecture and expectation parameters

### 4.1 Keep the current model–fitter separation

The existing framework has the right top-level interfaces.

`mixtures/marginal.py::MarginalMixture.fit` merges distribution-specific defaults into `fitting/em.py::BatchEMFitter`. The model supplies E-step, M-step, partial M-step and expectation-reconstruction hooks.

`fitting/em.py::BatchEMFitter._em_step` performs one E-step followed by a full M-step. `fitting/em.py::BatchEMFitter._mcecm_step` performs a normal update, re-evaluates the posterior and then updates the mixer.

Preserve these loops. Introduce one static fitting configuration describing the symmetry constraint and any family-specific fixed parameters.

The configuration must reach:

1. Initialization and candidate selection.
2. E-step posterior evaluation and aggregation.
3. Full and partial M-steps.
4. Running-statistic reconstruction.
5. Shrinkage targets and penalty evaluation.
6. Regularization and rescaling.
7. Both batch and incremental fitting paths.

Passing `symmetric` only through the existing `m_step_kwargs` channel is insufficient. That channel reaches the mixer and full M-step, while the constraint also changes earlier operations.

### 4.2 Initialization

Before computing any posterior or model-derived reference statistic, replace the starting skew by an exact zero vector when symmetry is requested.

This also applies to a supplied warm start with nonzero skew. Document that the initial model is projected into the constrained parameter space.

The current dense and factor initializers already construct zero-skew starting values in `mixtures/marginal.py::NormalMixture.default_init` and `mixtures/factor.py::FactorNormalMixture.default_init`.

GH requires additional attention. `distributions/generalized_hyperbolic.py::GeneralizedHyperbolic.default_init` and `distributions/generalized_hyperbolic.py::FactorGeneralizedHyperbolic.default_init` fit special-case candidates for several EM iterations and rank them by likelihood.

Every candidate in a symmetric GH initialization must itself be fitted symmetrically. Otherwise the selected mixer and scatter reflect skewed candidate fits.

For Student-t, start with $\nu=8$ and a regularized empirical scatter, converted from empirical covariance where appropriate. Provide a robust initialization option later if contamination experiments justify it.

### 4.3 Reduced symmetric statistics

The existing `NormalMixtureEta` carries six statistics. `FactorMixtureStats` extends it with four latent-factor statistics. Both include explicit origins and support coordinate rebasing in `fitting/eta.py::NormalMixtureEta.rebase` and `fitting/eta.py::FactorMixtureStats.rebase`.

The unrestricted M-step guard in `fitting/eta.py::_checked_normal_params` requires finite leaves, positive forward and reciprocal moments and a feasible mixing-moment product.

That guard is correct for its intended unrestricted regression. It excludes valid symmetric Student-t fits when $v$ is undefined.

Introduce two reduced fitting types:

| Proposed type | Fields |
|---|---|
| `SymmetricMixtureStats` | $s_1,s_5,s_6$, origin, and the mixer-specific subset of $s_2,s_3$ |
| `SymmetricFactorStats` | Same fields plus $s_7,s_8,s_{10}$ |

Unused mixer fields should be structurally absent or static `None` leaves. The choice is determined by the family and fixed-parameter configuration before tracing.

Preserve the existing field names for shared statistics and preserve theory order.

This design avoids three failure modes.

- Replacing an undefined $v$ with an arbitrary finite value.
- Propagating infinity through affine updates and shrinkage.
- Evaluating products such as $0\cdot\infty$ in factor reductions.

A reduced representation also prevents the accidental use of $s_4$ or $s_9$ in a symmetric update.

Keep the existing public ambient expectation-parameter methods unchanged. Expose reduced statistics explicitly for constrained E-steps and fitting. Student-t may use the reduced representation as its native fitting representation.

This is a targeted extension of decision E9 on sufficient statistics (see {doc}`mixtures` § 7).

### 4.4 Mixer updates

The symmetric constraint leaves the following mixer updates intact.

#### Gamma, used by VG

$$
\psi_0(\alpha)-\log\alpha=s_3-\log s_2,
\qquad
\beta=\frac{\alpha}{s_2}.
$$

Reuse `distributions/gamma.py::Gamma.from_expectation`, including the optional lower shape bound.

#### InverseGamma, used by NInvG

$$
\psi_0(\alpha)-\log\alpha=-s_3-\log s_1,
\qquad
\beta=\frac{\alpha}{s_1}.
$$

Reuse `distributions/inverse_gamma.py::InverseGamma.from_expectation`.

#### InverseGaussian, used by NIG

$$
m=s_2,\qquad
\lambda=\frac{1}{s_1-1/s_2}.
$$

Reuse `distributions/inverse_gaussian.py::InverseGaussian.from_expectation`.

The denominator must be positive. Equality represents a deterministic mixer limit.

#### GIG, used by GH

Reuse the expectation inversion in `distributions/generalized_inverse_gaussian.py::GeneralizedInverseGaussian.from_expectation`.

Its target order is

$$
(s_3,s_1,s_2),
$$

as established by `fitting/eta.py::_pack_gig_eta`.

Retain the necessary interior checks

$$
s_1s_2>1,\qquad
-\log s_1<s_3<\log s_2.
$$

These inequalities do not guarantee the existence of an interior GIG solution. Preserve the warm-start, solver-status and fallback behavior in `distributions/generalized_hyperbolic.py::GeneralizedHyperbolic.m_step_subordinator` and `distributions/generalized_hyperbolic.py::FactorGeneralizedHyperbolic.m_step_subordinator`.

#### Student-t

The constraint $\alpha=\beta=\nu/2$ changes the optimization problem. Its scalar update is derived in Section 6.

### 4.5 Factor models

Write

$$
X=\mu+\gamma Y+\sqrt{Y}(FZ+\varepsilon),
$$

with independent

$$
Z\sim N_r(0,I),\qquad
\varepsilon\sim N_d(0,D),
$$

where $D$ is diagonal and positive. Then

$$
\Sigma=FF^\top+D.
$$

The existing factor implementation uses Woodbury solves and low-dimensional matrix factorizations in `mixtures/factor.py::FactorNormalMixture._solve`, `mixtures/factor.py::FactorNormalMixture._beta` and `mixtures/factor.py::FactorNormalMixture._log_det_sigma`.

The posterior of $Y$ is unchanged after integrating out $Z$. In particular, its order depends on the observed dimension $d$, independent of factor rank $r$.

For symmetry, define

$$
C=(I+F^\top D^{-1}F)^{-1},
\qquad
H=CF^\top D^{-1}.
$$

At the old parameters,

$$
Z\mid x,y\sim
N_r\left(H\frac{x-\mu}{\sqrt y},C\right).
$$

Let $m=\mu_{\mathrm{old}}-o$. The required latent statistics become

$$
\begin{aligned}
s_7&=E[(X-o)Z^\top/\sqrt Y]
=(s_6-s_5m^\top)H^\top,\\
s_8&=E[Z/\sqrt Y]
=H(s_5-s_1m),\\
s_{10}&=E[ZZ^\top]\\
&=C+H(s_6-s_5m^\top-ms_5^\top+s_1mm^\top)H^\top.
\end{aligned}
$$

The unrestricted reduction additionally computes $s_9=E[Z\sqrt Y]$ and uses $s_2$ in skew-dependent products. See `mixtures/factor.py::FactorNormalMixture._z_stats_from_six`.

Those expressions should be removed algebraically in the symmetric specialization. Multiplying their values by zero can produce NaNs if $s_2$ diverges.

#### Constrained factor M-step

Define

$$
G=
\begin{bmatrix}
s_1&s_8^\top\\
s_8&s_{10}
\end{bmatrix},
\qquad
T=
\begin{bmatrix}
s_5&s_7
\end{bmatrix}.
$$

The conditional Gaussian regression has normal equations

$$
\boxed{
\begin{bmatrix}
m_{\mathrm{new}}&F_{\mathrm{new}}
\end{bmatrix}G=T.
}
$$

Solve the positive-definite system using Cholesky or a Schur complement. The corresponding scalar Schur condition is

$$
s_1-s_8^\top s_{10}^{-1}s_8>0.
$$

At the optimum,

$$
\boxed{
D_{\mathrm{new}}=
\operatorname{diag}
\left(
s_6-
\begin{bmatrix}
m_{\mathrm{new}}&F_{\mathrm{new}}
\end{bmatrix}
T^\top
\right).
}
$$

Restore $\mu_{\mathrm{new}}=o+m_{\mathrm{new}}$.

Use the same positive diagonal floor as the current factor normal update in `mixtures/factor.py::FactorNormalMixture._mstep_factor_params`.

The factor location update generally differs from the dense expression $s_5/s_1$ because $m$ and $F$ are fitted jointly against the latent-factor posterior.

I checked these reduced statistics against direct observation-by-observation conditional expectations on a weighted three-dimensional, rank-two example. The largest discrepancy was below $2\times10^{-16}$. The diagonal residual calculation agreed within $6\times10^{-16}$.

#### Factor performance

Initially retain the existing full $s_6$ representation to minimize implementation risk.

A later optimization can accumulate $\operatorname{diag}(s_6)$, $s_7$, $s_8$ and $s_{10}$ directly from observation-level projections. This can remove the $O(nd^2)$ scatter accumulation from the factor E-step.

The current implementation forms a full scatter in `mixtures/factor.py::FactorNormalMixture._aggregate_stats` and materializes $\Sigma$ in `mixtures/factor.py::FactorNormalMixture.em_convergence_params`. Both must be addressed before claiming end-to-end low-rank complexity.

Keep convergence comparisons invariant to factor rotations.

### 4.6 Shrinkage, priors and incremental fitting

The existing rules operate on expectation pytrees. `fitting/eta.py::affine_combine` rebases statistics before combining them, and `fitting/eta_rules.py::Shrinkage.__call__` implements

$$
\eta_{\mathrm{new}}
=
\frac{\eta_{\mathrm{base}}+\tau\eta_0}{1+\tau}
$$

for scalar $\tau$.

Extend this mechanism to reduced symmetric statistics.

#### Exact Student-t model-based targets

For the canonical Student-t mixer,

$$
E[Y^{-1}]=1,\qquad
E[\log Y]=\log(\nu/2)-\psi_0(\nu/2).
$$

With $m=\mu-o$,

$$
s_5=m,\qquad s_6=\Sigma+mm^\top.
$$

The corresponding factor prior has

$$
s_7=F,\qquad s_8=0,\qquad s_{10}=I.
$$

Every one of these statistics is finite for every $\nu>0$.

This is particularly valuable for Cauchy and other infinite-variance distributions. A symmetric Student-t fit can use exact model-derived expectation targets even when the ambient NInvG expectation vector contains infinities.

The current EM-only reconstruction policy substitutes a finite value for a divergent VG or NInvG mixing moment through `fitting/eta.py::_finite_em_moment`, `fitting/shrinkage_targets.py::_em_reference_eta` and `mixtures/marginal.py::MarginalMixture._prior_eta`.

Preserve that policy for existing unrestricted fitting. In the symmetric path, omit unnecessary divergent moments. Apply the existing substitution policy only where a required reference statistic genuinely lacks a finite value, such as VG with $\alpha\le1$.

#### Required integration changes

- Generalize origin handling in `fitting/eta.py::affine_combine`.
- Extend `fitting/eta_rules.py::Shrinkage.__init__` to accept reduced layouts and require common weights across retained mixer statistics.
- Extend `fitting/shrinkage_targets.py::eta0_from_model`, `eta0_with_sigma`, `eta0_diagonal` and `eta0_isotropic` to construct reduced targets directly.
- Project explicit ambient targets into the required coordinates before validating the retained values.
- Extend `fitting/em.py::_recenter_eta_update` to reconstruct the reduced latent-factor statistics.
- Validate the constrained regression system separately from the unrestricted mixing-moment determinant.

For a scalar shrinkage rule with an identity base, the constrained complete-data penalty can be evaluated directly in the retained coordinates. The current implementation relies on the dense `_joint` representation and a full flattened target in `fitting/em.py::BatchEMFitter._map_penalty_applies` and `fitting/em.py::BatchEMFitter._penalized_objective`.

Introduce a model-level penalty hook for Student-t and symmetric fits. Only claim MAP monotonicity when the fitted objective and the statistic updates correspond to the same fixed penalty. Per-field shrinkage and adaptive rules need their own convergence interpretation.

The current MCECM path applies the rule to the first E-step and takes fresh unmodified statistics for the mixer update in `fitting/em.py::BatchEMFitter._mcecm_step`. For new penalized fits, apply the same fixed prior to both conditional maximizations or explicitly exclude that combination until supported.

Incremental EM must carry the reduced state throughout initialization, minibatch updates and inner reconstruction. The relevant paths are `fitting/em.py::IncrementalEMFitter._fit_incremental_scan`, `IncrementalEMFitter._fit_incremental_python` and `IncrementalEMFitter._incremental_inner_step_jax`.

### 4.7 Exponential-family interpretation

The joint GH sufficient-statistic vector is

$$
T(x,y)=
\left(
\log y,\frac1y,y,x,\frac{x}{y},
\operatorname{vec}\frac{xx^\top}{y}
\right).
$$

Its natural parameters are

$$
\theta=
\left(
p-1-\frac d2,
-\frac{b+\mu^\top\Lambda\mu}{2},
-\frac{a+\gamma^\top\Lambda\gamma}{2},
\Lambda\gamma,
\Lambda\mu,
-\frac12\operatorname{vec}\Lambda
\right).
$$

These layouts are implemented by `mixtures/joint.py::JointNormalMixture.sufficient_statistics`, `mixtures/joint.py::JointNormalMixture._assemble_natural_params` and `distributions/generalized_hyperbolic.py::JointGeneralizedHyperbolic.natural_params`.

Symmetry fixes the natural coefficient of $X$ to zero,

$$
\theta_X=\Lambda\gamma=0.
$$

The coefficient of $Y$ becomes $-a/2$.

This is an affine restriction within the ambient GH natural-parameter space. The moment $E[X]$ is no longer a matching condition for estimating a free natural coefficient. It can remain nonzero because the location remains free.

For a general restricted parameterization $\theta(\xi)$, the estimating equations are

$$
J_\theta(\xi)^\top
\left(\widehat\eta-\nabla\psi(\theta(\xi))\right)=0.
$$

Only the directions permitted by the restriction need to match.

The existing architecture already accommodates related restrictions. Special-case joints expose ambient expectation and Fisher-information contracts in `mixtures/joint.py::JointNormalMixture.expectation_params`, `mixtures/joint.py::JointNormalMixture.fisher_information` and `distributions/normal_inverse_gamma.py::JointNormalInverseGamma._ambient_moment_contract`.

For canonical Student-t, the mixer contribution depending on $t=\nu/2$ is

$$
t\log t-\log\Gamma(t)-t(\log Y+Y^{-1}),
$$

apart from a parameter-independent $-\log Y$ term.

The natural statistic for the tied mixer parameter is therefore the combination $\log Y+Y^{-1}$. Its expectation can exist even when $E[Y]$ diverges.

The implementation should preserve four distinctions.

1. The marginal Student-t with unknown parameters remains a mixture distribution.
2. The joint NInvG representation provides its ambient exponential-family operations.
3. Constrained fitting uses the sufficient coordinates required by the restricted objective.
4. Generic ambient expectation inversion, Fisher information and divergence calculations retain their existing mathematical meanings.

In particular, avoid introducing an artificial finite ambient $\eta$ for Student-t just to satisfy an unrestricted solver.

The generic inversion and derivative machinery in `exponential_family.py::ExponentialFamily.from_expectation`, `ExponentialFamily._implicit_natural_params` and `fitting/solvers.py::solve_bregman` should remain available for their existing domains.

### 4.8 JIT and backend behavior

Resolve the constraint as static configuration before tracing.

- Specialize on family, symmetry, fixed versus fitted $\nu$, and factor rank.
- Keep numerical parameters as array leaves.
- Avoid Python decisions on traced values of $\gamma$.
- Keep reduced-statistics pytree structure fixed for every iteration.
- Reuse the current explicit CPU and JAX backend selection.
- Keep the Student-t numerical path entirely in JAX when the JAX backend is selected.

The existing batch fast path uses `lax.scan` when both backends are JAX, the algorithm is EM, verbosity is low and there is no custom expectation update. See `fitting/em.py::BatchEMFitter._fit_validated` and `fitting/em.py::_em_core`.

The public fit wrapper also handles timing, diagnostics and host conversion in `fitting/em.py::BatchEMFitter._fit_scan`. Consequently, the first release should promise JIT-compatible density, sampling, E-step, M-step and numerical iteration kernels. End-to-end transformation of the public fit result is a separate API commitment.

For `StudentT`, choose JAX E-step and M-step defaults through the existing `_fit_defaults` mechanism. Preserve existing family defaults until benchmarks justify changing them.

---

## 5. Numerical design

### 5.1 Current GIG evaluation deserves preservation

The mathematical Bessel-ratio formulas in Section 2 are useful for derivations and reference tests. Direct evaluation of those ratios is often a poor numerical implementation.

The current package already has a stronger approach.

`utils/bessel.py::log_kv_moments`, `utils/bessel.py::_eval_quad` and `utils/bessel.py::_moments_from_weights` use centered quadrature to evaluate the log integral and moments together.

`distributions/generalized_inverse_gaussian.py::GeneralizedInverseGaussian._eta_H_from_moments` transforms the centered quadrature moments into GIG expectation parameters and covariance information without separately evaluating $K_{k-1}$ and $K_{k+1}$.

Preserve this interior kernel. Its shared quadrature, derivative consistency and explicit JAX/CPU behavior are valuable.

The fitting change should sit above it.

### 5.2 The current density and E-step treat boundaries differently

The density implementation already contains explicit Gamma and InverseGamma limits in `distributions/generalized_inverse_gaussian.py::_gig_degeneracy_flags` and `distributions/generalized_inverse_gaussian.py::_log_gig_partition`.

For small positive arguments, the density selects its leading boundary approximation when

$$
z<10^{-10},
\qquad
|k|\log(2/z)>40.
$$

It also uses scaled Bessel evaluation and a stable difference of decay terms in `distributions/generalized_inverse_gaussian.py::_log_gig_partition_ratio`.

The E-step takes a different path.

| Path | Current numerical behavior |
|---|---|
| JAX | Both rates are floored at `LOG_EPS = 1e-30` |
| CPU | Both rates are floored at `TINY = 1e-300` |
| VG-specific posterior | If the prior has exactly $b=0$, posterior $B$ is floored at `B_POST_FLOOR = 1e-6` |

The first two behaviors are in `distributions/generalized_inverse_gaussian.py::GeneralizedInverseGaussian._eta_psi_from_pab_jax` and `GeneralizedInverseGaussian._expectation_params_batch_cpu`.

The third is in `mixtures/joint.py::JointNormalMixture._floored_posterior_gig_params` and `mixtures/factor.py::FactorNormalMixture._floored_posterior_gig_params`. The numerical constants are defined in `utils/constants.py`.

Consequently, symmetric NInvG can already have an exact Student-t density while its conditional-moment calculation is evaluated at a small positive approximation to the inverse-gamma boundary.

This distinction matters even when the log-density agrees to machine precision.

### 5.3 The Cauchy counterexample

Take

$$
d=\nu=1,\qquad \mu=x=0,\qquad \Sigma=1,\qquad\gamma=0.
$$

Then

$$
Y\mid x\sim\operatorname{InverseGamma}(1,1/2).
$$

The exact moments are

$$
u=2,\qquad
\ell=\gamma_E-\log2\approx-0.1159315157,
\qquad
v=+\infty,
$$

where $\gamma_E$ is Euler's constant.

For $k=-1$, $B=1$ and small positive $A$,

$$
v=
\frac{1}{\sqrt A}
\frac{K_0(\sqrt A)}{K_1(\sqrt A)}
\sim
\log\frac{2}{\sqrt A}-\gamma_E.
$$

The relevant asymptotic formulas are given in [DLMF §10.30](https://dlmf.nist.gov/10.30).

I evaluated the repository's quadrature nodes and weights in isolation using NumPy, at the two floor values used by the E-step. This was a read-only numerical probe of `utils/bessel.py::_eval_quad`, rather than execution of the full JAX or CPU fitter.

| Effective $A$ | $E[Y^{-1}\mid x]$ | $E[\log Y\mid x]$ | $E[Y\mid x]$ |
|---:|---:|---:|---:|
| Exact zero | 2 | −0.115931516 | $+\infty$ |
| $10^{-30}$ | 2 | −0.115931516 | 34.654708 |
| $10^{-300}$ | 2 | −0.115931516 | 345.503695 |

The quadrature results agree with the asymptotic calculation. The divergent statistic is effectively determined by the numerical floor.

The solution is straightforward for symmetric fitting. Evaluate $u$ and $\ell$ exactly and omit $v$.

An unrestricted skew fit started at this point presents a genuinely different problem. With an infinite posterior forward moment, every nonzero candidate skew incurs an infinite quadratic term in the expected complete-data loss. A free EM update cannot legitimately move away from that initialization using the ordinary finite-moment equations.

Detect this condition explicitly. Require a suitable nonzero-skew initialization for unrestricted fitting or return an informative failure. Do not silently interpret the requested fit as symmetric.

### 5.4 Exact boundaries and small positive parameters

The proposed posterior evaluator should distinguish three regimes.

| Regime | Evaluation |
|---|---|
| Exact proper Gamma or InverseGamma boundary | Analytical log partition and required moments |
| Strictly positive interior rates | Existing GIG kernel, with stable small-argument treatment |
| Invalid boundary or deliberately regularized EM input | Explicit domain or regularization policy |

A positive parameter can be very small while every moment remains finite. Replacing it by zero changes the distribution and can change moment existence.

For $A\downarrow0$ at fixed $B>0$ and $k=-h<0$,

$$
v\to
\begin{cases}
B/[2(h-1)] & h>1,\\
+\infty\text{ logarithmically} & h=1,\\
+\infty\text{ proportionally to }A^{h-1} & 0<h<1.
\end{cases}
$$

The reciprocal statement holds for $B\downarrow0$ with $k>0$.

A leading-term approximation that is accurate for $\log Z$ can be inaccurate for its derivatives. The current density degeneracy predicate therefore cannot be copied unchanged into the moment evaluator.

Recommended safeguards:

- Evaluate $\sqrt{AB}$ and $\log(B/A)$ without unnecessary product underflow or ratio overflow.
- Handle exact zeros before introducing numerical floors.
- Use separate error criteria for values and moments.
- Preserve the interior quadrature for difficult transition regions near $k=0,\pm1$.
- Keep analytical boundary handling JAX-safe by supplying valid inactive-branch arguments.
- Test small positive skew separately from exact symmetry.

For structural symmetry, static specialization should remove the unused computation entirely. A `where` expression around a general Bessel calculation can still trace or execute both branches.

### 5.5 VG requires its own boundary policy

The symmetric VG posterior has

$$
k=\alpha-\frac d2,\qquad
A=2\beta,\qquad B=q.
$$

At $x=\mu$ there are three distinct regimes.

| Shape | Density at $\mu$ | Posterior inverse moment |
|---|---|---|
| $\alpha\le d/2$ | Infinite | No proper posterior at the point |
| $d/2<\alpha\le d/2+1$ | Finite | Infinite |
| $\alpha>d/2+1$ | Finite | Finite |

Symmetry leaves this singularity intact.

The current `B_POST_FLOOR` protects the E-step, including observations sufficiently close to the center. The existing optional `alpha_min` policies resolve to $d/2+0.1$ and $d/2+1.1$ in `mixtures/marginal.py::MarginalMixture._resolve_alpha_min`, with the Gamma update applying the bound through `distributions/gamma.py::Gamma.from_expectation`.

Preserve the current opt-in policies for compatibility.

For both symmetric and unrestricted VG:

- Document that posterior flooring gives a regularized E-step.
- Report when the floor is active.
- Keep the public density mathematically exact.
- Distinguish the regularized convergence objective from the exact likelihood.
- Recommend the inverse-moment bound for users requiring an everywhere-finite posterior update.

The existing shape bound addresses the singularity at the location. It does not solve every possible sample-scatter degeneracy.

### 5.6 Stable normal updates and support validation

The existing dense normal update uses a denominator safeguard and adds `SIGMA_REG` before Cholesky. The factor update uses `FACTOR_FIT_D_MIN`. See `mixtures/joint.py::JointNormalMixture._mstep_normal_params`, `mixtures/factor.py::FactorNormalMixture._mstep_factor_params` and `utils/constants.py`.

For the constrained update:

1. Require finite retained statistics and $s_1>0$.
2. Accumulate scatter about an appropriate origin.
3. Prefer a centered residual calculation when cancellation is material.
4. Symmetrize roundoff-level asymmetry before factorization.
5. Preserve the established numerical regularization policy.
6. Distinguish an unsupported or degenerate estimator from a successful fit stabilized by a tiny ridge.

The explicit origin mechanism already exists in `fitting/eta.py::_moment_origin`, `NormalMixtureEta.rebase` and `fitting/em.py::BatchEMFitter._fit_validated`.

Extend it to the reduced layouts. A tiny diagonal correction cannot recover precision already lost when subtracting two large raw second moments.

### 5.7 Autodiff

Separate derivatives within a symmetric model from derivatives of an unrestricted model evaluated at zero skew.

For fixed $\gamma=0$, the symmetric density requires derivatives with respect to $\mu,\Sigma$ and mixer parameters only.

For an unrestricted distribution,

$$
\nabla_\gamma\log f_X(x)
=
\Lambda(x-\mu)-v\Lambda\gamma
$$

where differentiation is justified.

For a regular inverse-gamma boundary, the skew Hessian at zero is $-v\Lambda$. It diverges or ceases to exist in the heavy-tail regimes where $v$ fails to exist.

The exact zero-skew specialization should therefore be selected through the model or fit configuration. A dynamic equality test on $\gamma$ inside a general-purpose density risks removing valid skew derivatives or assigning derivatives at a singularity.

The existing package already distinguishes finite and divergent contributions in `mixtures/marginal.py::_normal_mixture_cov` and `mixtures/marginal.py::_normal_mixture_skew_kurt`. Apply the same mathematical discipline to the new kernels.

### 5.8 Mixing-scale identifiability

The marginal mixture is invariant under the transformation $Y'=cY$, with $c>0$, when

$$
\begin{aligned}
\gamma'&=\gamma/c,
&
\Sigma'&=\Sigma/c,\\
F'&=F/\sqrt c,
&
D'&=D/c,\\
a'&=a/c,
&
b'&=cb.
\end{aligned}
$$

This is implemented in `mixtures/marginal.py::NormalMixture._rescale`, `mixtures/factor.py::FactorNormalMixture._rescale` and the family-specific `_build_rescaled` methods.

The transformation preserves the distribution of $X$. The joint density transforms with the Jacobian of the latent-coordinate change.

Consequences for the design:

- Ordinary symmetric GH still needs a scale convention.
- Symmetric NInvG with free $\alpha,\beta$ remains scale-redundant.
- Canonical Student-t fixes the scale through $\alpha=\beta=\nu/2$.
- Reject determinant and mixer-scale normalizations on canonical Student-t.
- Preserve the concrete univariate type during rescaling and mixer updates.
- Keep running statistics and shrinkage targets in a consistent latent scale.

If a rescaling occurs during an expectation update, the corresponding transformations include

$$
s_1'=s_1/c,\quad
s_2'=cs_2,\quad
s_3'=s_3+\log c,\quad
s_5'=s_5/c,\quad
s_6'=s_6/c.
$$

The retained factor cross statistics $s_7,s_8$ scale by $1/\sqrt c$, while $s_{10}$ remains unchanged.

For the initial constrained implementation, require a fixed latent-scale convention when using a persistent prior or running state. Add coordinated state rescaling only if supported by explicit invariance tests.

There is also a documentation correction worth including. `docs/design/em_framework.md` §5.2 reverses the zero-rate descriptions of VG and NInvG. The implementations in `distributions/gamma.py::Gamma.to_gig` and `distributions/inverse_gamma.py::InverseGamma.to_gig` establish that VG has $b=0$ and NInvG has $a=0$.

---

## 6. Student-t specifics

### 6.1 Distribution and density

Adopt the standard multivariate Student-t parameterization

$$
Y\sim\operatorname{InverseGamma}(\nu/2,\nu/2),
\qquad
X=\mu+\sqrt Y\,L_\Sigma Z,
\qquad Z\sim N_d(0,I).
$$

The parameters satisfy $\nu>0$ and $\Sigma=L_\Sigma L_\Sigma^\top\succ0$.

Integrating the inverse-gamma posterior gives

$$
\boxed{
\begin{aligned}
\log f_X(x)={}&
\log\Gamma\left(\frac{\nu+d}{2}\right)
-\log\Gamma\left(\frac{\nu}{2}\right)\\
&-\frac d2\log(\nu\pi)
-\frac12\log|\Sigma|\\
&-\frac{\nu+d}{2}
\log\left(1+\frac{q}{\nu}\right).
\end{aligned}
}
$$

Use a triangular solve for $q$, the Cholesky diagonal for $\log|\Sigma|$, and `log1p` for the final term.

For very large $\nu$, evaluate the log-gamma difference using an accurate ratio or asymptotic expansion where ordinary subtraction loses precision. Test convergence to the multivariate normal.

The existing NInvG density already represents this distribution at zero skew. The correspondence is tested in `tests/test_normal_inverse_gamma.py::TestNormalInverseGammaEdgeCases.test_symmetric_multivariate_matches_multivariate_t`.

A direct Student-t density removes general GIG dispatch and quadrature from the computational graph.

### 6.2 Sampling

Generate one independent chi-squared scalar per observation,

$$
U\sim\chi_\nu^2,\qquad
X=\mu+L_\Sigma Z\sqrt{\frac{\nu}{U}}.
$$

For factor models,

$$
X=\mu+
\sqrt{\frac{\nu}{U}}
\left(FZ_r+D^{1/2}Z_d\right).
$$

The same scalar must multiply every coordinate of an observation. Independent univariate Student-t draws do not produce the elliptical multivariate Student-t distribution.

The proposed implementation can reuse the inverse-gamma sampling identity in `distributions/inverse_gamma.py::InverseGamma.rvs` and the normal-mixture sampling structure in `mixtures/joint.py::JointNormalMixture.rvs`.

Expose a key-based sampling method with explicit sample shape, while preserving a seed-based convenience interface.

For very small degrees of freedom, account for representability of extreme draws. Silent clipping of the mixing variable biases the tails.

### 6.3 Exact conversion to and from NInvG

Consider

$$
Y\sim\operatorname{InverseGamma}(\alpha,\beta).
$$

Let

$$
\nu=2\alpha,\qquad
c=\frac{\beta}{\alpha},\qquad
Y_t=\frac{Y}{c}.
$$

Then

$$
Y_t\sim\operatorname{InverseGamma}(\nu/2,\nu/2).
$$

Substituting into the mixture gives

$$
X=\mu+c\gamma Y_t+\sqrt{Y_t}\sqrt c\,L_\Sigma Z.
$$

Therefore the canonical Student-t or GH skew-t parameters are

$$
\boxed{
\nu=2\alpha,\qquad
\Sigma_t=\frac{\beta}{\alpha}\Sigma,\qquad
\gamma_t=\frac{\beta}{\alpha}\gamma.
}
$$

For factors,

$$
F_t=\sqrt{\frac{\beta}{\alpha}}F,\qquad
D_t=\frac{\beta}{\alpha}D.
$$

The inverse conversion chooses $\alpha=\beta=\nu/2$.

Proposed public conversions:

```python
StudentT.to_normal_inverse_gamma()
NormalInverseGamma.to_student_t()
NormalInverseGamma.from_skew_student_t(*, mu, sigma, gamma, nu)
NormalInverseGamma.as_skew_student_t_params()
```

Provide corresponding scalar and factor conversions.

`to_student_t()` must require exact zero skew. Dropping a nonzero skew vector changes the distribution.

The existing GH embedding should continue to work through `distributions/normal_inverse_gamma.py::NormalInverseGamma.to_generalized_hyperbolic` and `distributions/generalized_hyperbolic.py::GeneralizedHyperbolic.to_normal_inverse_gamma`.

### 6.4 Why Student-t fitting differs from symmetric NInvG fitting

This distinction is central to the class decision.

A free inverse-gamma M-step estimates

$$
\beta_{\mathrm{new}}=\frac{\alpha_{\mathrm{new}}}{s_1}.
$$

Converting the resulting distribution to the canonical Student-t scale multiplies scatter by

$$
\frac{\beta_{\mathrm{new}}}{\alpha_{\mathrm{new}}}
=\frac1{s_1}.
$$

The canonical Student-t EM update derived in Section 2 uses the unscaled weighted residual scatter.

The two procedures optimize equivalent marginal families with different latent-coordinate conventions and different iteration maps. Their identical representational power does not imply identical EM trajectories.

The free-scale version is related to parameter-expanded EM. It may have useful acceleration properties, but should be evaluated as a named algorithmic option.

### 6.5 Estimating $\nu$ by ECM

Let $t=\nu/2$. The mixing log-density is

$$
\log f_Y(y)
=
t\log t-\log\Gamma(t)
-(t+1)\log y-\frac ty.
$$

Taking posterior expectations,

$$
Q_\nu(t)
=
t\log t-\log\Gamma(t)
-(t+1)s_3-ts_1.
$$

Its derivative is

$$
Q_\nu'(t)=
\log t+1-\psi_0(t)-s_3-s_1.
$$

The conditional maximizer solves

$$
\boxed{
\log t-\psi_0(t)=s_1+s_3-1,
\qquad \nu_{\mathrm{new}}=2t.
}
$$

The second derivative is

$$
Q_\nu''(t)=\frac1t-\psi_1(t)<0,
$$

because the trigamma series implies $\psi_1(t)>1/t$. See [DLMF §5.15](https://dlmf.nist.gov/5.15#E1).

The right-hand side is nonnegative because

$$
\frac1y+\log y-1\ge0
$$

for every $y>0$.

For positive targets, the unconstrained equation has a unique finite solution. A zero target corresponds to the Gaussian limit.

The normal and mixer blocks separate in this augmentation. One E-step followed by both conditional maximizations is sufficient.

#### Stable target calculation

For posterior shape $h=(\nu_{\mathrm{old}}+d)/2$,

$$
\ell_i=\log h-\psi_0(h)-\log u_i.
$$

Therefore

$$
s_1+s_3-1
=
\log h-\psi_0(h)
+
\sum_i w_i(u_i-1-\log u_i).
$$

This form avoids cancellation between large nearly equal terms and makes nonnegativity explicit.

Evaluate $u-1-\log u$ with `log1p` and a local series near $u=1$.

After arbitrary shrinkage or expectation combination, calculate the target from the combined statistics and validate feasibility.

#### Solver recommendation

The package already solves equations involving $\psi_0(t)-\log t$ in `distributions/gamma.py::_newton_digamma` and `distributions/gamma.py::_newton_digamma_cpu`, reused by `distributions/inverse_gamma.py::InverseGamma.from_expectation`.

Reuse the scalar mathematics and extract a safeguarded shared solver.

For Student-t:

1. Validate the target and the positive bounds.
2. Evaluate the score at both endpoints.
3. Select an endpoint when the constrained optimum lies there.
4. Otherwise maintain a bracket and take Newton steps inside it.
5. Fall back to bisection when a Newton step is unsafe.
6. Return convergence, residual and bound-activity status.

For large $t$ use

$$
\log t-\psi_0(t)
=
\frac1{2t}
+\frac1{12t^2}
-\frac1{120t^4}
+O(t^{-6}).
$$

See [DLMF §5.11](https://dlmf.nist.gov/5.11#E2).

The existing scalar Newton helpers have fixed iteration caps and return estimates. The new fit should detect failure explicitly, following the broader solver-status contract in `fitting/solvers.py::_require_solved_theta` and `fitting/em.py::_em_core`.

A general multidimensional Bregman solve would add unnecessary work for this one-dimensional strictly concave problem.

#### Proposed bounds

Use $(1,200)$ as the initial default pair of inclusive bounds for estimated $\nu$. Expose both bounds and report when either is active.

This is a proposed numerical and statistical default, subject to validation.

- Fixed $\nu$ should support every representable $\nu>0$.
- Users fitting extremely heavy tails should be able to lower the bound.
- Users requiring finite covariance should explicitly choose a lower bound above 2.
- A fit reaching the upper bound should be described as approaching the Gaussian limit.

Avoid silently requiring $\nu>2$ throughout the distribution API.

#### Likelihood degeneracy

Small $\nu$ can create a genuine maximum-likelihood existence problem.

Suppose a weighted fraction $\rho$ of observations equals a candidate location $\mu$. Let $\Sigma=\varepsilon^2I$ and let $\varepsilon\downarrow0$.

The observations at $\mu$ contribute approximately $d\log(1/\varepsilon)$ each. Other observations contribute approximately $-\nu\log(1/\varepsilon)$ each.

Thus

$$
\ell(\mu,\varepsilon^2I,\nu)
=
[d\rho-\nu(1-\rho)]\log(1/\varepsilon)+O(1).
$$

The likelihood is unbounded along this path whenever

$$
\rho>\frac{\nu}{\nu+d}.
$$

Concentration on lower-dimensional subspaces introduces related degeneracies. A positive lower bound on $\nu$ alone cannot guarantee existence for every dataset.

See [Fernández and Steel, *Multivariate Student-t regression models: Pitfalls and inference*](https://doi.org/10.1093/biomet/86.1.153).

Extend the current sample-support diagnostics in `fitting/em.py::_validate_fit_data` to Student-t. Detect obvious concentration failures, report near-singular scatter, and recommend positive scatter shrinkage for difficult samples.

Numerical regularization and existence of an unpenalized MLE are separate issues.

### 6.6 ECME as an acceleration option

ECME updates $\nu$ by maximizing the observed-data likelihood after updating $\mu$ and $\Sigma$.

At the new normal parameters, recompute $q_i$ and maximize

$$
\begin{aligned}
L(\nu)={}&
\log\Gamma\left(\frac{\nu+d}{2}\right)
-\log\Gamma\left(\frac{\nu}{2}\right)
-\frac d2\log\nu\\
&-\frac{\nu+d}{2}
\sum_i w_i\log\left(1+\frac{q_i}{\nu}\right).
\end{aligned}
$$

The derivative is

$$
\begin{aligned}
2L'(\nu)={}&
\psi_0\left(\frac{\nu+d}{2}\right)
-\psi_0\left(\frac{\nu}{2}\right)
-\frac d\nu\\
&-\sum_iw_i\log\left(1+\frac{q_i}{\nu}\right)\\
&+\frac{\nu+d}{\nu}
\sum_iw_i\frac{q_i}{\nu+q_i}.
\end{aligned}
$$

A bounded scalar search can reuse the Mahalanobis distances. Each trial costs $O(n)$ after those distances have been computed.

The observed likelihood lacks the simple global concavity argument available for the ECM subproblem. Include the previous $\nu$ and both endpoints among candidates. Accept a numerically verified nondecreasing result, with the ECM update as a fallback.

[Liu and Rubin's work on EM, ECM and ECME for Student-t estimation](https://www3.stat.sinica.edu.tw/statistica/j5n1/j5n12/j5n12.htm) motivates benchmarking this alternative, particularly near the Gaussian limit.

| Method | Cost per mixer update | Expected use |
|---|---|---|
| Fixed $\nu$ | None | Fast robust location and scatter estimation |
| ECM | Scalar special functions after aggregation | Default |
| ECME | Repeated observation-level likelihood evaluation | Difficult or slowly converging fits |
| Parameter-expanded EM | Additional scale normalization | Future benchmark candidate |

The existing `mcecm` mode is a different algorithm. It refreshes the E-step before the mixer update in `fitting/em.py::BatchEMFitter._mcecm_step`. It should retain that meaning.

Expose Student-t's choice through a `nu_method` option. Initially restrict ECME to ordinary batch likelihood fits. Penalized and incremental ECME need separate objective definitions.

### 6.7 Moment existence

For canonical symmetric Student-t:

| Quantity | Value | Existence |
|---|---|---|
| Location | $\mu$ | Every $\nu>0$ |
| Mean | $\mu$ | $\nu>1$ |
| Covariance | $\nu\Sigma/(\nu-2)$ | $\nu>2$ |
| Third standardized moment | $0$ | $\nu>3$ |
| Excess kurtosis | $6/(\nu-4)$ | $\nu>4$ |
| Posterior $E[Y^{-1}\mid x]$ | $(\nu+d)/(\nu+q)$ | Every $\nu>0$ |
| Posterior $E[\log Y\mid x]$ | Analytical | Every $\nu>0$ |
| Posterior $E[Y\mid x]$ | $(\nu+q)/(\nu+d-2)$ | $\nu+d>2$ |

Use `sigma()` for scatter and `cov()` for covariance.

Follow the package's positive-infinity sentinel for nonexistent mean, covariance and higher moments. The existing behavior is implemented in `mixtures/marginal.py::_normal_mixture_mean`, `_normal_mixture_cov` and `_normal_mixture_skew_kurt`.

One convention needs explicit documentation. The existing symmetric mixture skewness helper returns zero by symmetry even where the third absolute moment does not exist. The test `tests/test_mixture_moments.py::test_symmetric_ninvg_t3_kurtosis_is_inf` exercises the symmetric heavy-tail convention.

For Student-t, retain zero as the structural skewness convention for consistency, and provide a documented moment-existence check. A user requiring a mathematically defined standardized third moment must check $\nu>3$.

For a skewed inverse-gamma mixture, the moment conditions are stricter. In any direction with nonzero projected skew,

$$
E[X]=\mu+\frac{\nu}{\nu-2}\gamma
$$

requires $\nu>2$, and

$$
\operatorname{Cov}(X)
=
\frac{\nu}{\nu-2}\Sigma+
\frac{2\nu^2}{(\nu-2)^2(\nu-4)}
\gamma\gamma^\top
$$

requires $\nu>4$ for the full covariance when $\gamma\ne0$.

More generally, the drift term causes a nonzero-skew projection to require $\nu>2j$ for its absolute moment of order $j$. A projection orthogonal to $\gamma$ has the symmetric condition $\nu>j$.

### 6.8 Skew-t terminology

The recommended skew-t convention is the GH skew Student-t used in the normal variance-mean mixture literature, including McNeil–Frey–Embrechts and Aas–Hobæk Haff.

Its stochastic representation is

$$
X=\mu+\gamma Y+\sqrt Y\,L_\Sigma Z,
\qquad
Y\sim\operatorname{InverseGamma}(\nu/2,\nu/2).
$$

This representation appears in [Dias and Embrechts, p. 16](https://people.math.ethz.ch/~embrecht/ftp/quebec.pdf#page=16). The distribution and its asymmetric tail behavior are discussed in [Aas and Hobæk Haff, *The Generalised Hyperbolic Skew Student's t-distribution*](https://nr.no/en/publication/957542/).

In the univariate classical GH parameterization, the skew-t boundary has $\alpha_{\mathrm{GH}}=|\beta_{\mathrm{GH}}|$. With scalar scatter $\Sigma_t$, the corresponding parameters include

$$
\beta_{\mathrm{GH}}=\frac{\gamma_t}{\Sigma_t},
\qquad
\delta^2=\nu\Sigma_t,
\qquad
\lambda=-\nu/2.
$$

The Azzalini–Capitanio skew-t uses a different construction based on skew-normal variables and scale mixing. Its density, skew parameter and conditional expectations differ. See [Azzalini and Capitanio, *Distributions generated by perturbation of symmetry with emphasis on a multivariate skew t distribution*](https://arxiv.org/pdf/0911.2342).

Documentation should consistently call the supported form **GH skew Student-t**. Avoid suggesting interoperability with the Azzalini–Capitanio family.

---

## 7. Ecosystem comparison and validation

### 7.1 JAX ecosystem survey

A first-class multivariate Student-t is a useful exposure opportunity. The strongest differentiator is the combination of density, sampling, fitting, factor structure and explicit numerical behavior.

| Library | Multivariate density | Sampling | Dedicated fitting | Implication |
|---|---|---|---|---|
| JAX core | Scalar Student-t in the public statistics API | Scalar and broadcast Student-t draws | No multivariate t fitter in the inspected API | Opportunity for a compact native multivariate API |
| NumPyro | `MultivariateStudentT` | Yes | No specialized class-level EM estimator | Strong density and sampling reference |
| TFP JAX | `MultivariateStudentTLinearOperator` | Yes | No implemented specialized MLE in the inspected distribution | Strong reference for structured scale operators |
| CopulAX | `MvtStudentT` | Yes | Low-dimensional maximum-likelihood fitting | Existing JAX fitting competitor |
| SciPy | `multivariate_t` | Yes | No dedicated fit method on this distribution | Primary CPU density reference |

Sources include the [JAX statistics catalog](https://docs.jax.dev/en/latest/jax.scipy.html), [`jax.random.t`](https://docs.jax.dev/en/latest/_autosummary/jax.random.t.html), [NumPyro's implementation](https://num.pyro.ai/en/stable/_modules/numpyro/distributions/continuous.html#MultivariateStudentT), [TFP's JAX distribution](https://www.tensorflow.org/probability/api_docs/python/tfp/distributions/MultivariateStudentTLinearOperator), [CopulAX's multivariate Student-t source](https://copulax.readthedocs.io/en/latest/_modules/copulax/_src/multivariate/mvt_student_t.html) and [SciPy's multivariate t documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.multivariate_t.html).

TFP exposes a generic `experimental_fit` API. Its [base distribution implementation](https://github.com/tensorflow/probability/blob/v0.25.0/tensorflow_probability/python/distributions/distribution.py#L1849-L1870) requires a distribution-specific maximum-likelihood implementation, which is absent from the inspected [multivariate Student-t class](https://github.com/tensorflow/probability/blob/v0.25.0/tensorflow_probability/python/distributions/multivariate_student_t.py).

CopulAX deserves particular attention. Its documented implementation supports `ldmle`, optimizing the degrees-of-freedom parameter conditional on its location and shape construction. It also rescales the estimated shape according to the moment convention when $\nu>2$.

A joint iterative estimator of $\mu,\Sigma,\nu$, with weighted fitting, factors, shrinkage and explicit convergence diagnostics, remains a meaningful point of differentiation.

Avoid claims that normix would be the first JAX package with a multivariate Student-t distribution or any fitting capability.

### 7.2 Parameter conversion reference

Use canonical Student-t scatter $\Sigma_t$ as the comparison coordinate.

| Library | Input corresponding to $\Sigma_t$ |
|---|---|
| Proposed normix `StudentT` | `sigma=Σ_t` |
| SciPy | `shape=Σ_t` |
| NumPyro | `scale_tril=chol(Σ_t)` |
| TFP JAX | `scale` operator $L$ with $LL^\top=\Sigma_t$ |
| QRM | Returned `Sigma` |
| fitHeavyTail | Returned `scatter` |
| ghyp | $\Sigma_t=(\chi/\nu)\Sigma_{\mathrm{ghyp}}$ for its inverse-gamma t representation |

For $\nu>2$, covariance is $\nu\Sigma_t/(\nu-2)$.

Keep scatter and covariance separate in every benchmark fixture.

### 7.3 R validation

#### ghyp

Use `fit.tmv(..., symmetric=TRUE)` for Student-t and `fit.ghypmv(..., symmetric=TRUE)` for general GH. Add `fit.NIGmv` and `fit.VGmv` for the two other specializations.

The [ghyp fitting documentation](https://rdrr.io/cran/ghyp/man/fit.ghypmv.html) and [fitting source](https://github.com/cran/ghyp/blob/master/R/ghypFitting.R#L1-L170) describe the conditional maximization procedure and symmetry option.

Extract fitted parameters in the $\chi,\psi$ representation and convert with

$$
p=\lambda,\qquad a=\psi,\qquad b=\chi.
$$

For Student-t, ghyp's standard constructor uses $\chi=\nu-2$ under its unit-mean mixing convention. See the [ghyp constructors](https://rdrr.io/cran/ghyp/man/ghyp-constructors.html).

Thus

$$
\Sigma_t=\frac{\nu-2}{\nu}\Sigma_{\mathrm{ghyp}}
$$

in that convention.

For $\nu\le2$, the unit-mean representation is unavailable. Validate through direct canonical distributions and independent analytical calculations.

For general GH, compare both parameterizations after a common scale normalization, then compare each fitted density on the same data.

#### QRM

Use `QRM::fit.mst`.

The [QRM implementation](https://github.com/cran/QRM/blob/master/R/Student.R#L46-L95) initializes at $\nu=8$ and follows a symmetric MCECM procedure using $\chi=\nu$.

Compare the returned `df`, `mu`, `Sigma` and independently recomputed log-likelihood.

This is a particularly suitable reference for the canonical parameterization.

#### fitHeavyTail

Use `fitHeavyTail::fit_mvt`.

First compare fixed-$\nu$ fits. Then compare joint estimation with iterative ECM and ECME options.

The [fitHeavyTail source](https://github.com/cran/fitHeavyTail/blob/master/R/fit_mvt.R#L137-L329) includes parameter expansion, alternative degrees-of-freedom estimators, covariance scaling and factor fitting.

For controlled comparisons:

- Disable parameter expansion initially.
- Disable covariance rescaling.
- Use explicit iterative $\nu$ methods.
- Match bounds and update schedules where possible.
- Extract `scatter`.
- Compare weighted fits separately.

The inspected dense $\nu$ updates use a partially diagonalized scatter for their distance calculations, and the source identifies limitations in weighted $\nu$ estimation. Consequently, exact equality of final parameters is an inappropriate universal acceptance condition.

Use cross-scored likelihoods and matched fixed-parameter tests as the primary evidence.

### 7.4 Validation datasets

Extend the existing comparison framework in `benchmarks/ghyp_comparison/compare.py::fit_case`, `compare` and `unit_mean_params`.

Use both deterministic synthetic fixtures and real observations.

| Dataset | Purpose |
|---|---|
| Small hand-computable examples | Verify sufficient statistics and one-step updates |
| Symmetric multivariate t samples | Parameter recovery and likelihood agreement |
| Skewed NInvG samples | Verify constrained versus unrestricted fitting |
| GH, NIG and VG samples | Validate generic symmetric fitting |
| Factor-generated samples | Validate rank-constrained scatter and latent moments |
| Existing Swiss equity return fixtures | Cross-language comparison on real data |
| Repeated observations, near-collinear samples | Degeneracy and support diagnostics |
| Large translated samples | Origin and cancellation safeguards |

Suggested dimensions are $d\in\{1,2,5,20,100\}$, with factor ranks $r\in\{1,3,10\}$ where admissible.

Student-t tests should span

$$
\nu\in\{0.5,1,1.5,2,2.01,3,4,5,8,30,200,10^4\}.
$$

Include both sides of each moment-existence boundary.

### 7.5 Numerical acceptance criteria

The following are proposed initial float64 targets. Adjust them only against independent reference precision and conditioning evidence.

| Test | Proposed acceptance |
|---|---|
| Student-t log-density, ordinary inputs | $10^{-11}$ scaled error against SciPy |
| Scalar Student-t CDF | $10^{-10}$ absolute error away from extreme underflow |
| Inverse-gamma posterior $u,\ell$ | $10^{-12}$ scaled error |
| Dense symmetric one-step update | $10^{-11}$ scaled error before regularization |
| Factor reduced statistics | $10^{-10}$ scaled error against direct conditional integration |
| CPU/JAX ordinary-parameter agreement | $10^{-10}$ scaled error |
| Scalar $\nu$ solve | Score residual below $10^{-10}$ or verified endpoint optimality |
| Exact unregularized EM | No likelihood decrease beyond justified roundoff |
| Matched converged Student-t fits | Initial target of $10^{-7}$ nats per observation at equivalent solutions |
| Symmetric invariant | Exactly zero skew at every iteration and in all returned models |

Use high-precision quadrature or arbitrary-precision Bessel calculations for extreme cases. Ordinary SciPy comparisons alone are insufficient near singular limits.

The following tests should be mandatory.

- $d=\nu=1$ with an explicitly infinite forward posterior moment.
- $\nu+d=2$ and neighboring values.
- VG observations at and near the fitted location.
- Exact $a=0$, exact $b=0$ and tiny positive rates.
- Nonzero skew approaching zero.
- Observation weights containing zeros, extreme ratios and repeated samples.
- Translation and latent-scale invariance.
- Factor rotation invariance.
- Fixed-$\nu$ fits containing no unnecessary $\nu$ solve.
- Symmetric Student-t execution containing no Bessel evaluation.
- Both unrestricted and constrained second-derivative behavior where mathematically defined.

Include regression tests demonstrating that an unrestricted fit starting at $\gamma=0$ can move away from zero.

### 7.6 Sampling validation

Density agreement cannot validate the dependence structure of a sampler.

For canonical Student-t,

$$
\frac{(X-\mu)^\top\Sigma^{-1}(X-\mu)}{d}
\sim F_{d,\nu}.
$$

Use this identity alongside univariate projections,

$$
w^\top X\sim t_\nu(w^\top\mu,w^\top\Sigma w).
$$

Validate sampling through:

- Radial quantiles and calibrated goodness-of-fit tests.
- Random linear projections.
- Tail probabilities and symmetry.
- Means and covariance only where they exist.
- Empirical covariance comparisons using Monte Carlo uncertainty.
- Agreement between factor sampling and equivalent dense scatter.

Compare distributions across libraries using independent random draws. Identical random streams are unnecessary.

### 7.7 Gradient and fitting validation

Use analytical Student-t scores as independent references. For example,

$$
\nabla_x\log f_X(x)
=
-\frac{\nu+d}{\nu+q}\Sigma^{-1}(x-\mu).
$$

Check gradients with respect to observations, location, scatter factors and $\nu$ against analytical derivatives and finite differences away from boundaries.

Verify `jit`, `vmap` and first-order autodiff. Test second derivatives where they are part of the advertised numerical contract.

For the scalar expectation inversion, use implicit differentiation at an interior solution,

$$
\frac{dt}{dc}
=
\frac{1}{1/t-\psi_1(t)},
\qquad c=s_1+s_3-1.
$$

Document the derivative convention at active constraints and failed solves. The existing natural-coordinate solver derivative policy is represented by `exponential_family.py::ExponentialFamily._implicit_natural_params` and `fitting/solvers.py::_kkt_residual`.

For iterative fitting, separately test convergence and the returned model's likelihood. The current batch objective is evaluated at the E-step parameters in `fitting/em.py::BatchEMFitter._em_step`, and the scan records those values in `fitting/em.py::_em_core`. Re-evaluate the final accepted model before cross-library comparison.

### 7.8 Speed benchmarks

Use SciPy as the CPU reference and NumPyro and TFP JAX as the main JAX distribution references. Include CopulAX for fitting comparisons.

Benchmark these operations separately.

| Workload | Measurements |
|---|---|
| Single-observation density | Dispatch and compiled latency |
| Batched density | Samples per second |
| Batched log-density gradients | Throughput and peak memory |
| Sampling | Samples per second and peak memory |
| E-step | Time per iteration and temporary memory |
| Fixed-$\nu$ fitting | Iteration time and time to solution |
| Estimated-$\nu$ fitting | ECM versus ECME time to matched likelihood |
| Factor fitting | Scaling with $n,d,r$ |
| General symmetric mixtures | Incremental savings from reduced statistics |

Use sample counts such as $1$, $256$, $4096$ and $65536$, with multiple dimensions and tail parameters.

Report:

- Compilation time separately from steady-state execution.
- Device, library versions and precision.
- Median and dispersion across repeated runs.
- Synchronized JAX execution using `block_until_ready`.
- Identical precomputed Cholesky factors where appropriate.
- Separate constructor-inclusive and kernel-only timings.
- Number of iterations, objective values and convergence status.

The existing scan runs a fixed number of slots while freezing the accepted state after convergence in `fitting/em.py::_em_core`. Report both executed scan budget and accepted iteration count.

The repository's uv constraints pin JAX and jaxlib to 0.9.1 in `pyproject.toml::tool.uv.constraint-dependencies`. TFP has documented compatibility problems with recent JAX releases, including [TFP issue 2009](https://github.com/tensorflow/probability/issues/2009).

Use an isolated compatible environment for TFP if necessary, and run matched normix benchmarks in that environment as well. Do not weaken the package's main dependency constraints to accommodate a benchmark.

The performance hypothesis is that direct Student-t evaluation will remove substantial unnecessary work relative to the current general NInvG E-step. The magnitude must be measured.

---

## 8. Risks, implementation sequence and effort

### 8.1 Principal risks

| Risk | Consequence | Mitigation |
|---|---|---|
| Reusing unrestricted normal updates | Incorrect constrained estimator | Dedicated normal and factor equations |
| Requiring an ambient forward moment | Invalid Cauchy and heavy-tail fitting | Reduced sufficient statistics |
| Confusing scatter with covariance | Incorrect cross-library comparisons | Canonical conversion fixtures |
| Treating near-zero skew as exact symmetry | Incorrect tail behavior and gradients | Static specialization and exact boundary dispatch |
| Ignoring VG singularities | Apparent convergence to a singular solution | Preserve floor policy, expose diagnostics and shape restrictions |
| Redundant Student-t storage | Invalid parameter combinations | Store only $\mu,L_\Sigma,\nu$ or factor equivalents |
| Moving latent scale under a fixed prior | Changing the fitted objective | Consistent scale convention and state transformation |
| Factor rotational ambiguity | Misleading convergence tests | Compare induced scatter |
| Near-Gaussian $\nu$ optimization | Cancellation and slow convergence | Stable scalar root, bounds and optional ECME |
| Unbounded likelihood on concentrated samples | Misreported successful MLE | Support diagnostics and shrinkage |
| Excessive class proliferation | Larger test matrix and maintenance cost | Restrict new distribution classes to Student-t |

### 8.2 Proposed PR sequence

Estimates assume one experienced developer familiar with JAX and the repository. They include implementation, focused tests and relevant documentation. They exclude external review queue time and hardware procurement.

| PR | Scope | Working days |
|---|---|---:|
| **1. Dense Student-t distribution** | `StudentT`, canonical parameters, direct density, sampling, moments, projection foundation, NInvG conversions, SciPy and NumPyro reference tests | **3–4** |
| **2. Student-t fitting** | Reduced dense statistics, analytical posterior, fixed and estimated $\nu$, safeguarded ECM solver, weighted batch EM, convergence and failure diagnostics | **4–6** |
| **3. Student-t release validation** | `UnivariateStudentT`, scalar CDF and quantiles, R comparison fixtures, introductory documentation, TFP and NumPyro benchmarks | **3–4** |
| **4. Symmetric dense and joint fitting** | Static constraint, four existing families, complete-data joint fitting, constrained initialization, normal M-step, concrete-type preservation | **4–6** |
| **5. Exact posterior boundaries** | Shared analytical face evaluation, nonexistence handling, CPU/JAX parity, VG floor diagnostics and small-rate regression tests | **4–6** |
| **6. Symmetric factor fitting** | Reduced factor statistics, constrained regression, `FactorStudentT`, all four existing factor families, rotation and dense-equivalence tests | **5–7** |
| **7. Shrinkage and incremental integration** | Reduced targets, origins, affine rules, scalar penalties, incremental reconstruction, MCECM and scale consistency | **4–6** |
| **8. Skew-t conversions and documentation** | Canonical GH skew-t constructors, conversions, conventions, moment domains and interoperability tests | **2–3** |
| **9. Algorithm and performance improvements** | Optional ECME, matched R fitting comparisons, half-integer NIG evaluation experiments, factor memory benchmarks | **4–6** |

**Estimated total: 33–48 working days.**

The first public Student-t release should follow PR 3, approximately **10–14 working days** into the project.

PRs 4–8 complete the general symmetry feature. PR 9 contains improvements whose adoption should depend on measured accuracy and performance.

### 8.3 Decisions to record before implementation

The design decisions worth recording are:

1. `StudentT` is the canonical symmetric inverse-gamma normal mixture with tied shape and scale.
2. Existing GH-family names remain unchanged.
3. Symmetry is an explicit fitting constraint for existing mixture classes.
4. Constrained fitting may use reduced expectation pytrees, extending E9.
5. Exact posterior boundaries have analytical moment and existence semantics, extending E12 while preserving deliberate VG regularization.
6. The default Student-t degrees-of-freedom update is bounded ECM.
7. Existing ambient exponential-family and divergence contracts remain intact.
8. CPU/JAX execution selection and public transformation guarantees remain explicit.

These decisions fit the existing model–fitter separation, analytical special-case preference and numerical priorities documented in the project design decisions and in `docs/design/exponential_family.md`, `docs/design/em_framework.md` and `docs/design/solvers_and_bessel.md`.

## Conclusion

Ship `StudentT` first, with a direct density, shared-scale sampler, analytical posterior and dedicated degrees-of-freedom update.

Then generalize the constrained normal update across GH, NIG, NInvG, VG and their factor variants. Keep the existing distribution classes and expose symmetry through their constructors and fit configuration.

The decisive mathematical observation is that **symmetry changes the sufficient statistics required for fitting**. In particular, the symmetric inverse-gamma mixture remains perfectly estimable in cases where the unrestricted E-step requires a nonexistent forward moment.

A reduced-statistics design addresses that issue directly. It also removes unnecessary computation, improves conditioning and gives Student-t a clean place within normix's existing exponential-family architecture.