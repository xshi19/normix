# Symmetric normal mixtures and the multivariate Student-t

## Recommendations

| Decision | Proposed choice | Reason |
|---|---|---|
| First release | `StudentT` with a weighted fit for location, scatter and degrees of freedom | Its normal and shape updates remain defined at Cauchy degrees of freedom. |
| Other mixtures | `fit(..., symmetric=True)` on the existing families | A single constraint removes drift from every normal block. Each mixer keeps its own M-step. |
| Factors and skew t | Add `FactorStudentT`. Give dense and factor normal–inverse-gamma models Student-parameter constructors and conversions. | Factor scatter needs its own regression. The unrestricted inverse-gamma mixture already spans the generalized hyperbolic (GH) skew-t family.[^ninvg] |
| EM | Share posterior construction and iteration. Evaluate exact boundary laws and solve the normal M-step under the constraint. | A moment can be infinite even when every statistic needed for the fit is finite. |

These are proposed interfaces. Source references describe revision `d2cfb4c`. The current marginal M-steps estimate $\gamma$, including when initialization sets it to zero. The multivariate normal already fits a symmetric law.[^normalfit][^gauss]

## 1. Conditional law and sufficient statistics

Let $Z\sim N_d(0,I)$ independently of $Y>0$ and let $\Sigma=AA^\top$ be positive definite. Write $X=\mu+\gamma Y+\sqrt Y\,AZ$. In normix the generalized inverse Gaussian (GIG) parameters are ordered as $(p,a,b)=(p,\psi,\chi)$, where $\psi$ multiplies $y$ and $\chi$ multiplies $1/y$. Write $Z_p(a,b)$ for the integral of $y^{p-1}\exp[-(ay+b/y)/2]$ over $y>0$. The GIG prior has $a,b>0$, or $a=0,b>0,p<0$, or $b=0,a>0,p>0$. The Gamma, inverse-gamma and inverse-Gaussian parameters below are positive.[^prior]

Put $r=x-\mu$, $Q=r^\top\Sigma^{-1}r$ and $G=\gamma^\top\Sigma^{-1}\gamma$. At every $x$ of finite, positive density, the posterior parameters are

$$
(p_*,a_*,b_*)=(p-d/2,\ \psi+G,\ \chi+Q).
$$

Indeed, the conditional Gaussian contributes $y^{-d/2}$ and its exponent contains

$$
-\frac{(r-y\gamma)^\top\Sigma^{-1}(r-y\gamma)}{2y}
=-\frac{Q}{2y}+\gamma^\top\Sigma^{-1}r-\frac{yG}{2}.
$$

Multiplication by the prior gives the stated GIG kernel. Integration gives the marginal density

$$
f(x)=\frac{\exp(\gamma^\top\Sigma^{-1}r)}
              {(2\pi)^{d/2}\sqrt{\det\Sigma}}\,
      \frac{Z_{p_*}(a_*,b_*)}{Z_p(\psi,\chi)} .
$$

Thus setting $\gamma=0$ removes only $G$ **from the posterior parameters**. It also removes the linear tilt from the marginal. The same derivation applies to factor scatter.[^posterior][^factor]

| Marginal and mixer | $(p_*,a_*,b_*)$ for any $\gamma$ | At $\gamma=0$ |
|---|---|---|
| GH, interior GIG | $(p-d/2,\psi+G,\chi+Q)$ | Interior GIG for every $x$ if $\psi,\chi>0$. A GH prior on a proper face follows the corresponding row below.[^gh] |
| NIG, inverse Gaussian of mean $m$ and shape $\lambda$ | $(-(d+1)/2,\lambda/m^2+G,\lambda+Q)$ | Both rates stay positive. The posterior is an interior GIG of order $-(d+1)/2$.[^nig] |
| VG, Gamma of shape $\alpha$ and rate $\beta$ | $(\alpha-d/2,2\beta+G,Q)$ | Interior GIG for $Q>0$. At $x=\mu$ the Gamma integral exists exactly when $\alpha>d/2$.[^vg] |
| NInvG, inverse Gamma of shape $\alpha$ and scale $\beta$ | $(-\alpha-d/2,G,2\beta+Q)$ | Inverse Gamma at **every** $x$. This includes Student-t and GH on its inverse-gamma face.[^ninvg] |

The prior $\psi$ is independent of drift. The posterior $a_*$ vanishes only on the inverse-gamma prior face with $\gamma=0$. The posterior $b_*$ vanishes only on the Gamma prior face at $x=\mu$, for any drift.

For $a_*,b_*>0$, $Z_p(a,b)=2(b/a)^{p/2}K_p(\sqrt{ab})$. Multiplying the kernel by $y^k$ shifts its order by $k$. Differentiation in $p$ inserts $\log y$. Hence, with $z=\sqrt{a_*b_*}$,

$$
E[Y^k\mid x]=\left(\frac{b_*}{a_*}\right)^{k/2}
\frac{K_{p_*+k}(z)}{K_{p_*}(z)},\qquad
E[\log Y\mid x]=\tfrac12\log(b_*/a_*)+\partial_{p_*}\log K_{p_*}(z).
$$

All three moments exist in the interior. Only NInvG and the same GH face become inverse gamma for every observation in every dimension at zero drift. VG also has an analytic Gamma posterior at a regular center. Special orders simplify the interior ratios independently of symmetry. For NIG with even $d$, the adjacent $K$ orders are half-integers, so both power moments are elementary, even with skew. The log moment still requires an order derivative if requested. [DLMF, explicit formulas for half-integer orders](https://dlmf.nist.gov/10.49)

### Which M-step needs which moments?

For weights $w_i\ge0$ summing to one, let $u_i=E[1/Y\mid x_i]$, $v_i=E[Y\mid x_i]$, and $\ell_i=E[\log Y\mid x_i]$. Write $U,V,L$ for their respective weighted averages. All conditional expectations here use the previous model. Up to terms constant in the mixing parameters, the expected log prior is

$$
(p-1)L-\tfrac12(\psi V+\chi U)-\log Z_p(\psi,\chi).
$$

On a face, omit the zero-rate term before taking expectations. For Gamma and inverse Gamma the expected log priors are respectively

$$
\alpha\log\beta-\log\Gamma(\alpha)+(\alpha-1)L-\beta V,\qquad
\alpha\log\beta-\log\Gamma(\alpha)-(\alpha+1)L-\beta U .
$$

Setting the $\beta$ derivative to zero and substituting into the shape score gives the two scalar equations below. Write $\psi_0$ for digamma and assume an interior maximizer.[^gh][^nig][^vg][^ninvg]

| Free mixer parameters | Needed by mixer | Equation from maximizing the expected log prior |
|---|---|---|
| GH $(p,\psi,\chi)$ | $L,V,U$ | Match $\partial_p\log Z=L$, $-2\partial_\psi\log Z=V$, $-2\partial_\chi\log Z=U$. With fixed $p$, the rate updates omit $L$. |
| VG $(\alpha,\beta)$ | $V,L$ | $\beta=\alpha/V$, then $\log\alpha-\psi_0(\alpha)=\log V-L$. |
| NIG $(m,\lambda)$ | $V,U$ | The variable terms are $\frac12\log\lambda-\frac{\lambda}{2}(V/m^2-2/m+U)$. Thus $m=V$ and $\lambda=1/(U-1/V)$. |
| NInvG $(\alpha,\beta)$ | $U,L$ | $\beta=\alpha/U$, then $\log\alpha-\psi_0(\alpha)=L+\log U$. |
| Student $\alpha=\beta=\nu/2$ | $U,L$ through $U+L$ | One scalar equation in section 6. Fixed $\nu$ removes the mixer update entirely. |

For the normal block, the same Gaussian expansion gives the free-drift normal equations

$$
U\mu+\gamma=\sum_i w_i u_i x_i,\qquad
\mu+V\gamma=\sum_i w_i x_i .
$$

With $\gamma$ fixed at zero, the first equation suffices. The expected normal log likelihood in $(\mu,\Sigma)$ reduces, up to a constant, to

$$
-\tfrac12\log\det\Sigma
-\tfrac12\operatorname{tr}\!\left(\Sigma^{-1}
             \sum_i w_i u_i(x_i-\mu)(x_i-\mu)^\top\right).
$$

Setting its location and precision derivatives to zero gives

$$
\mu^+=\frac{\sum_i w_i u_i x_i}{U},\qquad
\Sigma^+=\sum_i w_i u_i(x_i-\mu^+)(x_i-\mu^+)^\top .
$$

Only location divides by $U$. The scatter's log-determinant coefficient is $\sum_i w_i=1$. The required normal statistics are $U$, the $u_i$-weighted first moment and the $u_i$-weighted second moment. The Gaussian term $-dL/2$ is constant in this update. Scoring the observed likelihood needs the normalizer, even for a mixer whose update omits $L$. The free normal solve also uses $V$ and the ordinary sample mean. Zeroing its fitted $\gamma$ afterwards generally yields the wrong location and scatter.[^normalfit][^posterior]

**Only the unrestricted GIG mixer needs all three moments for its own M-step.** For a complete symmetric iteration, free GH and VG need all three, NIG needs $U,V$, and NInvG and Student-t need $U,L$. With fixed Student $\nu$, only the $u_i$ are needed. An unrestricted skew-t normal update also needs $V$.

## 2. Class layout and naming

Define `StudentT` and `FactorStudentT` in a proposed `normix/distributions/student_t.py` as immutable `MarginalMixture` implementations. `StudentT` stores $(\mu,L_S,\nu)$, where $S=L_SL_S^\top$ is positive-definite Student scatter. Its `joint` property constructs a `JointNormalInverseGamma` in Student units. `FactorStudentT` stores $(\mu,F,D,\nu)$ with $S=FF^\top+\operatorname{diag}(D)$ and $D_j>0$. Its complete data include latent factors. Reuse the factor solves and sampler with these fields. Both types derive the mixer from $\nu$ and omit drift from their leaves.[^views][^factor]

| Existing family | Dense marginal | Scalar marginal | Factor marginal | Observed $(X,Y)$ joint |
|---|---|---|---|---|
| GH | `GeneralizedHyperbolic` | `UnivariateGeneralizedHyperbolic` | `FactorGeneralizedHyperbolic` | `JointGeneralizedHyperbolic`[^gh] |
| NIG | `NormalInverseGaussian` | `UnivariateNormalInverseGaussian` | `FactorNormalInverseGaussian` | `JointNormalInverseGaussian`[^nig] |
| NInvG / GH skew t | `NormalInverseGamma` | `UnivariateNormalInverseGamma` | `FactorNormalInverseGamma` | `JointNormalInverseGamma`[^ninvg] |
| VG | `VarianceGamma` | `UnivariateVarianceGamma` | `FactorVarianceGamma` | `JointVarianceGamma`[^vg] |

For every marginal column, accept `model.fit(X, symmetric=True)` and the same keyword on `BatchEMFitter.fit` and `IncrementalEMFitter.fit`. The default for these existing families is `False`. Return the same concrete type with exact zero drift. To refit that value under the constraint, pass the option again. A caller can already construct a zero-drift law with `from_classical(..., gamma=zeros(d))` or change drift with `replace`.[^views][^driver]

On a joint, symmetry refers to reflection of $X$ about $\mu$ at each $y$. Support `fit` and `fit_mle` with observed positive $y_i$ by aggregating $u_i=1/y_i$, $v_i=y_i$, $\ell_i=\log y_i$ directly and using the same constrained M-step. The current joint fitter averages flat sufficient statistics. Latent-scale rescaling is appropriate only when $Y$ is unobserved.[^jointfit]

`Gamma`, `InverseGamma`, `InverseGaussian` and `GeneralizedInverseGaussian` (alias `GIG`) are positive mixing laws with no drift parameter. `MultivariateNormal` is symmetric about $\mu$ throughout its parameter space. These five need no additional fit mode. `JointNormalMixture`, `MarginalMixture`, `NormalMixture` and `FactorNormalMixture` supply shared methods for the concrete families. The scalar mixture mixin supplies scalar scores, draws and quantiles.[^prior][^gauss][^views][^factor]

**Option A** would make symmetry survive arbitrary refits and remove a length-$d$ leaf from each model. It would also duplicate four families across dense, scalar, joint and factor interfaces, including conversions, parameter reconstruction, documentation and transformation tests. Specializing a mixer already buys a different statistic set, sampler or inversion. Fixing drift leaves the interior GIG integral and the mixer inversion in place.[^prior][^gh][^nig][^vg][^ninvg]

**Option B** gives all four families a constrained estimator through one static fit option. Ordinary density and sampling still carry $\gamma$ on the returned general models. The name `SkewedGeneralizedHyperbolic` would also describe distributions with zero skew. Keep the current names. Give Student-t its own classes because an identified scatter, one $\nu$, symmetry-preserving `replace` and a Bessel-free density are part of the distribution's contract.

In the proposed Student API, `sigma` denotes $S$ and `nu` is a positive finite scalar.

- `StudentT.from_classical(*, mu, sigma, nu)` and `FactorStudentT.from_classical(*, mu, F, D, nu)`. Supply `default_init(X, ..., nu=8)` from weighted sample location and scatter, with a requested rank for factors. Expose `log_prob`, `pdf`, `rvs`, moments, `replace` and `fit`. Each draw shares one mixing value across coordinates. A dense event has shape $(d,)$ at $d=1$ too.[^views]
- `StudentT.to_normal_inverse_gamma()` and `StudentT.from_normal_inverse_gamma(model)` convert a symmetric law exactly. Give `FactorStudentT` the same method names for factor models. Reject nonzero drift on import. A scalar projection can use `UnivariateNormalInverseGamma` at zero drift, with scatter $v^\top S v$ and location $v^\top\mu$ for $v\ne0$.[^views]
- `NormalInverseGamma.from_skew_student_t(*, mu, sigma, gamma, nu)` and `to_skew_student_t_params()` import and export the GH skew t. Give `FactorNormalInverseGamma` the corresponding methods with `F,D`, and the scalar class its scalar form. Use the existing unrestricted fit between import and export. The conversion in section 6 absorbs any change of latent units. A separate `SkewStudentT` class would cover exactly the same marginal laws.[^ninvg]

## 3. EM, expectation parameters and factors

**Fit dispatch.** Resolve symmetry before centering, constructing a prior or taking the first E-step. For a constrained fit, set even a skewed starting model's drift to zero. Run dense and factor GH initialization candidates under the same constraint when `default_init(..., symmetric=True)` is requested. Both initializers currently fit NIG, VG and NInvG candidates. Thread a static mode through batch EM, both conditional updates of multi-cycle ECM (MCECM), and incremental minibatches including inner iterations. Keep the choice of moments and both normal solves on the model. Preserve the scalar concrete type through rescaling. Intrinsic Student models always use the constrained path.[^init][^driver]

**Expectation parameters.** The complete-data sufficient statistic in ambient GH coordinates is

$$
t(x,y)=(\log y,\ 1/y,\ y,\ x,\ x/y,\ \operatorname{vec}(xx^\top)/y).
$$

The natural coefficient of $x$ is $\Sigma^{-1}\gamma$, hence zero under symmetry. The coefficient of $y$ becomes $-\psi/2$, which can still be nonzero. In expectation coordinates the constraint gives $E[X]=\mu$ and $E[X/Y]=\mu E[1/Y]$ whenever the respective moments exist. Only the second relation supplies a location estimating equation for empirical statistics. The observed Student family with unknown $(\mu,S,\nu)$ has no such finite-dimensional exponential-family representation in $x$ alone. In the joint Student model the tied shape multiplies $-(\log y+1/y)$, explaining the single mixer statistic $L+U$.[^eta][^ninvg]

The existing joint special cases expose ambient $E[t]$. A gradient of their restricted log partition need not equal those moments. The named `NormalMixtureEta` stores $(U,V,L)$ followed by location statistics measured from an explicit origin $o$. Its normal M-step checks every leaf for finiteness and uses $1-UV$. Passing it an infinite, unused $V$ would reject a valid Student fit. See {doc}`exponential_family` and {doc}`mixtures`.[^eta][^normalfit]

For constrained EM, use an internal statistic pytree with `E_inv_Y`, `E_X_inv_Y`, `E_XXT_inv_Y` and `origin`. Include `E_Y` or `E_log_Y` only when the chosen mixer update uses them. Fix the presence of each leaf at trace time. Keep the public joint moment queries exact, including divergent entries. Compute spatial moments about $o$, solve for $\mu^+-o$ and restore $o$. Rebase priors and running statistics before blending them. Adapt the existing rebase and finite-statistic checks to the reduced layout. This avoids $0\cdot\infty$ and cancellation at large locations.[^eta][^shrink]

**Factor regression.** In the symmetric model let

$$
X=\mu+\sqrt Y(FZ_f+\operatorname{diag}(\sqrt D)\,\varepsilon),
$$

where $Z_f\sim N_k(0,I)$ and $\varepsilon\sim N_d(0,I)$ are independent of each other and of $Y$. Use the old $F,D,\mu$ in the E-step. Gaussian conditioning gives $Z_f\mid x,y\sim N(B(x-\mu)/\sqrt y,C)$, with $B=F^\top\Sigma^{-1}$ and $C=I-BF$. Thus

$$
h_i=E[Z_f/\sqrt Y\mid x_i]=u_i B(x_i-\mu),\qquad
H_i=E[Z_f Z_f^\top\mid x_i]=C+u_i B(x_i-\mu)(x_i-\mu)^\top B^\top .
$$

Regress $(x_i-o)/\sqrt Y$ on $(1/\sqrt Y,Z_f)$ in the expected Gaussian residual sum of squares. With $s_i=x_i-o$, the normal equations for $P=[\mu^+-o,\ F^+]$ and the diagonal residual are

$$
N=\sum_i w_i\begin{pmatrix}u_i&h_i^\top\\ h_i&H_i\end{pmatrix},\qquad
M=\sum_i w_i[\,u_i s_i,\ s_i h_i^\top\,],\qquad PN=M,
$$

$$
D^+=\operatorname{diag}\!\left(\sum_i w_i u_i s_i s_i^\top-MP^\top\right).
$$

Here $\operatorname{diag}$ extracts the diagonal. Solve the positive-definite system and check residual variances. This removes the drift regressor $\sqrt Y$ and its statistic $E[Z_f\sqrt Y]$. The surviving factor fields are `E_XZT_inv_sqrtY`, `E_Z_inv_sqrtY` and `E_ZZT`. Reuse the Woodbury solve and determinant. The current factor E-step builds a dense $d\times d$ second moment, and its convergence diagnostic reconstructs $\Sigma$. Accumulating the diagonal and the $d\times k$ cross term directly is possible here. Measure peak memory across the whole fit before promising factor-scale storage. See {doc}`../distributions/factor_variants`.[^factor]

**Priors and shrinkage.** Apply a scalar prior of strength $\tau$ through $(\hat\eta+\tau\eta_0)/(1+\tau)$ in the same origin, mixer units and retained fields. For a symmetric dense target at origin $\mu_0$, its inverse-$Y$-weighted first spatial moment is zero and its second is the prior dispersion $\Sigma_0$, provided these moments exist. The restricted joint penalty uses only active natural coordinates. Project targets and per-field weights before validating or blending. Keep tied mixer weights consistent and build factor targets in the factor statistic layout. A prior with nonzero drift contributes through its projected moments. Preserve the effective batch size $1/\sum_i w_i^2$ for update rules. A post-fit scatter blend is a different estimator.[^shrink][^driver]

Today `Shrinkage` requires finite targets, model-based initialization can use a finite substitute for a divergent mixing moment, and the dense scatter-substitution helper rejects factor models. The tracked MAP objective requires a dense joint, scalar shrinkage and an identity base update. Carry this objective to the reduced dense layout explicitly. For factor or per-field shrinkage report the observed likelihood and the rule used. MCECM currently applies the rule before the normal update and refreshes the E-step for the mixer. A penalized mixer step needs the same prior contribution on that refresh to claim a common MAP objective.[^shrink][^driver]

## 4. Compiled fitting

Keep one iteration driver. Select the normal update, factor rank, mixer family and requested statistics from the model type and static fit configuration. The parameter arrays, sample and observation weights remain dynamic. An unrestricted fit can start with $\gamma=0$ and leave it on the first update. Its **numerical** boundary branch must therefore work at runtime, independently of the static symmetry constraint.

Currently batch EM selects the compiled scan for plain EM with both backends set to `'jax'`, verbosity at most one and no expectation-update rule. The public result trims its history and converts flags on the host. Dense NInvG defaults to a host E-step. The planned `fit(trim=False)` with padded histories and a mask is a separate milestone. Ship the Student fit on the available driver, then exercise that public contract when it lands. Keep the explicit CPU backend eager and the JAX path on the input device. Check compilation, batching and differentiation separately. Differentiate an interior, converged shape root implicitly when supporting differentiable fits. See {doc}`em_framework`.[^jit]

## 5. Exact boundaries and current numerical behavior

At $a_*=0$, $b_*>0$, set $h=-p_*$ and $c=b_*/2$. Substituting $t=c/y$ gives $Z_{p_*}(0,b_*)=\Gamma(h)c^{-h}$ for $h>0$. Then $1/Y\mid x$ is Gamma with shape $h$ and rate $c$. The moments are

$$
u=h/c,\qquad \ell=\log c-\psi_0(h),\qquad
v=\begin{cases}c/(h-1)&h>1,\\+\infty&0<h\le1.\end{cases}
$$

This is the symmetric NInvG branch for all $x$. At $d=\nu=1$, $h=1$ for **every** observation. For an unrestricted NInvG fit starting at zero drift with $h\le1$, the normal equations lack a finite $V$. Require a nonzero drift start for that update, or return a diagnostic. The constrained fit can proceed.

At $b_*=0$, $a_*>0$, let $s=p_*$ and $c=a_*/2$. The kernel becomes $y^{s-1}e^{-cy}$. For $s>0$ its integral is $\Gamma(s)c^{-s}$, giving

$$
v=s/c,\qquad \ell=\psi_0(s)-\log c,\qquad
u=\begin{cases}c/(s-1)&s>1,\\+\infty&0<s\le1.\end{cases}
$$

For VG this occurs precisely at $x=\mu$, with or without drift. If $\alpha\le d/2$, the density at the center is infinite and the posterior kernel there cannot be normalized. Equality gives a logarithmic divergence. If $d/2<\alpha\le d/2+1$, the density is finite and the inverse moment needed for a free location update diverges. Diagnose either case for a positive-weight center observation in an exact fit. For regular center updates one can choose `alpha_min="inverse_moment"` and start inside that restriction. The existing `"density"` option alone guarantees only a finite center density. Mask zero-weight rows **before** evaluating a singular posterior or multiplying its moments by a weight.[^vg][^floors]

**One-observation check.** With $d=1$, $x=\mu=\gamma=0$ and $\Sigma=1$, the following are float64 results from `log_prob` and `e_step` at the cited revision. Each E-step value below is the statistic itself, before an M-step.[^ninvg][^vg][^floors][^kernel]

| Model | Exact result | Current JAX E-step | Current CPU E-step |
|---|---|---|---|
| NInvG, $\alpha=\beta=1/2$ (Cauchy) | $v=+\infty$, $u=2$, $\log f(0)=-\log\pi$ | $v=34.654708$ | $v=345.503695$ |
| VG, $\alpha=\beta=1$ | Proper Gamma posterior, $u=+\infty$, $\log f(0)=-0.346574$ | $u=1414.213562$ | $u=1414.213562$ |
| VG, $\alpha=1/2,\ \beta=1$ | `log_prob` gives $+\infty$, no normalized posterior | E-step log likelihood $1.100530$ | E-step log likelihood $1.100530$ |

The current density uses a log-partition ratio with analytic Gamma and inverse-gamma faces. Even for positive rates, the normalizer of order $q$ uses its face limit when $z<10^{-10}$ and $|q|\log(2/z)>40$. The dense and factor E-steps floor $b_*$ at $10^{-6}$ when the prior $\chi=0$. The interior moment routines then floor rates at $10^{-30}$ on JAX and $10^{-300}$ on CPU. They obtain the adjacent-order moments and log moment from one centered Bessel quadrature. At $p_*=-1$, the numerator for $v$ contains $K_0(z)$, which grows logarithmically as $z\downarrow0$. A finite floor produces a finite answer that depends on the floor. The fitted objective can also disagree with direct density evaluation, as in the last row.[^floors][^kernel] [DLMF, small-argument limits](https://dlmf.nist.gov/10.30)

Use one posterior evaluator for scalar queries, dense and factor batches, both backends and the E-step log normalizer. Select the exact face on structural zeros. As $a_*\downarrow0$ at fixed $b_*>0$, $v$ diverges for $-1\le p_*<0$. As $b_*\downarrow0$ at fixed $a_*>0$, $u$ diverges for $0<p_*\le1$. At the respective endpoints $p_*=-1$ and $p_*=1$ the divergence is logarithmic. For positive rates, form $\log z=(\log a_*+\log b_*)/2$ to avoid underflow in the product. Use scaled or log-domain Bessel evaluation and the cancellation-aware partition ratio. A density limit alone cannot certify a moment. Keep inactive inputs safe under batching and autodiff. Reserve the current VG floor for an explicitly approximate fit.[^posterior][^kernel]

## 6. Student parameters and the degrees-of-freedom update

For $Y\sim\operatorname{InvGamma}(\alpha,\beta)$ set $\nu=2\alpha$, $c=\beta/\alpha$, $W=Y/c$, $S=c\Sigma$ and $g=c\gamma$. A change of variable in the mixing density gives $W\sim\operatorname{InvGamma}(\nu/2,\nu/2)$ and

$$
X\mid W=w\sim N_d(\mu+wg,wS).
$$

Conversely choose $\alpha=\beta=\nu/2$, $\gamma=g$, $\Sigma=S$. A factor export uses $\sqrt c\,F$ and $cD$. Dense NInvG can already export the exact GH face with `to_generalized_hyperbolic()`. Scaling $Y$ changes the joint law but gives the same marginal after this conversion. Student units fix that ambiguity even for $\nu\le2$, where a unit-mean mixer is impossible. Use `regularization="none"` for the identified Student fits. Reject determinant rescaling there since it would change Student scatter at fixed $\nu$. In all four general families, replacing $Y$ by $kY$ sends $(\psi,\chi,\gamma,\Sigma)$ to $(\psi/k,k\chi,\gamma/k,\Sigma/k)$. Symmetry preserves this ambiguity. Existing fits can choose a representative by fixing the determinant. See {doc}`../distributions/ghyp_comparison`.[^ninvg][^scale]

At $g=0$, the posterior has $h=(\nu+d)/2$, $c_i=(\nu+Q_i)/2$, where $Q_i=(x_i-\mu)^\top S^{-1}(x_i-\mu)$. Thus $u_i=h/c_i$ and $\ell_i=\log c_i-\psi_0(h)$. Inserting the inverse-gamma integrals of section 5 into the marginal density gives

$$
\log f(x_i)=\log\Gamma(h)-\log\Gamma(\nu/2)
-\tfrac12\{\log\det S+d\log(\nu\pi)\}-h\log(1+Q_i/\nu).
$$

Score with a triangular or Woodbury solve and `log1p`, and use the same score for convergence. At $g\ne0$ use the interior posterior with $a_*=g^\top S^{-1}g$ and $b_*=\nu+Q_i$.[^posterior][^factor]

**ECM first.** After the normal update, keep the E-step averages $U,L$ fixed. For $t=\nu/2$ the tied inverse-gamma expected log likelihood per observation is

$$
t\log t-\log\Gamma(t)-(t+1)L-tU.
$$

Its derivative $s(t)=\log t-\psi_0(t)+1-L-U$ decreases strictly because $\psi_1(t)>1/t$ for trigamma $\psi_1$ (compare its series with the integral of $(t+x)^{-2}$ on $x\ge0$). Also $L+U\ge1$ since $\log w+1/w\ge1$. For $L+U>1$ the score changes sign from positive to negative and has one root. In the symmetric case compute the small target as

$$
L+U-1=\log h-\psi_0(h)+\sum_i w_i\{u_i-1-\log u_i\}.
$$

Use a stable log-minus-digamma difference at large $h$ and a series or `log1p` near $u_i=1$. Equality is the infinite-shape limit of this conditional objective.

Reuse the scalar Newton equation for $\psi_0(t)-\log t$ with target $1-L-U$. Add a positive bracket, bisection fallback and residual check to the existing scalar routines. The free inverse-gamma solver profiles $\beta=t/U$ and feeds a **different** target, $-L-\log U$, to that same primitive. Calling its two-parameter inverse directly would break the Student tie. For skew NInvG in free latent units, the profiled equation is appropriate. There `fixed_nu` fixes $\alpha$ and still updates $\beta$.[^root][^ninvg]

Expose `model.fit(X, fixed_nu=...)` or `model.fit(X, nu_bounds=(lo, hi))`, allowing any finite $0<\mathrm{lo}<\mathrm{hi}$, with the full positive domain by default. The options are mutually exclusive. Apply the fixed value or bounds from initialization. Return the lower endpoint when $s(\mathrm{lo}/2)\le0$, the upper when $s(\mathrm{hi}/2)\ge0$, otherwise twice the interior root. Distinguish an active bound, a flat observed likelihood toward the Gaussian limit and failure to solve. At a regular interior root, $dt=(dL+dU)/(1/t-\psi_1(t))$.

**ECME** holds the updated $\mu,S$ fixed and maximizes the *observed* weighted log likelihood over $\nu$. Differentiate the symmetric log density above, reusing the $Q_i$ at that updated normal block. The score is

$$
2\ell_{\rm obs}'(\nu)=\psi_0((\nu+d)/2)-\psi_0(\nu/2)-d/\nu
+\sum_i w_i\left[\frac{(\nu+d)Q_i}{\nu(\nu+Q_i)}-\log(1+Q_i/\nu)\right].
$$

Compare bounded observed-likelihood maximization with ECM on flat profiles using likelihood evaluations and elapsed time to the same accuracy. MCECM refreshes conditional expectations between the normal and mixer updates and still maximizes an expected complete likelihood.[^driver] [Liu and Rubin (1995)](https://www3.stat.sinica.edu.tw/statistica/j5n1/j5n12/j5n12.htm)

**Moment and skew conventions.** For a projection $v^\top X$, $v\ne0$, inverse-gamma integration gives $E[W^a]=(\nu/2)^a\Gamma(\nu/2-a)/\Gamma(\nu/2)$ for $a<\nu/2$. When $v^\top g=0$, $E[|v^\top(X-\mu)|^j]$ is proportional to $E[W^{j/2}]$ and is finite exactly when $\nu>j$, for $j>0$. When $v^\top g\ne0$, the conditional drift dominates as $W$ grows and the condition is $\nu>2j$. Equality diverges. For the symmetric law the mean is $\mu$ for $\nu>1$, covariance is $\nu S/(\nu-2)$ for $\nu>2$, and excess kurtosis is $6/(\nu-4)$ for $\nu>4$. With nonzero drift, total expectation gives $E[X]=\mu+\nu g/(\nu-2)$ for $\nu>2$. Total covariance gives, for $\nu>4$,

$$
\operatorname{Cov}(X)=\frac{\nu}{\nu-2}S+
\frac{2\nu^2}{(\nu-2)^2(\nu-4)}gg^\top .
$$

Location and scatter remain meaningful below the moment thresholds. The existing componentwise skewness method can return zero by symmetry even when the third absolute moment diverges.[^moments]

The skew construction is the GH skew Student-t with $(p,\psi,\chi)=(-\nu/2,0,\nu)$. In a skew projection the tail in the drift direction is polynomial and the opposite tail is exponential. Azzalini–Capitanio generate skew through a skew-normal variate and Hansen's scalar law uses a different standardized density. Compare them only in their common symmetric parametrization. [Aas and Haff](https://doi.org/10.1093/jjfinec/nbj006) · [Azzalini and Capitanio](https://doi.org/10.1111/1467-9868.00391) · [Hansen law in arch](https://arch.readthedocs.io/en/stable/univariate/generated/arch.univariate.SkewStudent.html)

## 7. Independent validation and ecosystem comparison

CopulAX already offers a standalone multivariate t fit in JAX. The proposed `StudentT` estimates location and scatter jointly with $\nu$, with case weights and support for small $\nu$. The factor model also estimates loadings and residual variances. [CopulAX multivariate t implementation](https://copulax.readthedocs.io/en/latest/_modules/copulax/_src/multivariate/mvt_student_t.html)

| Reference | What to compare |
|---|---|
| R **ghyp** | Use `fit.tmv(..., symmetric=TRUE)`, `fit.ghypmv(..., symmetric=TRUE)`, `fit.NIGmv` and `fit.VGmv` with the same constraint. Use `fit.tmv(..., symmetric=FALSE)` for GH skew t. Export `coef(fit, type="chi.psi")`. For t, convert via $S=(\chi/\nu)\Sigma$, $g=(\chi/\nu)\gamma$ before comparing. Its default `student.t` uses $\chi=\nu-2$ for $\nu>2$. Set $\chi=\nu$ for Student-unit density checks. Square scalar `sigma` and copy a multivariate `sigma` matrix. [Fit manual](https://search.r-project.org/CRAN/refmans/ghyp/html/fit.ghypmv.html) · [Constructors](https://search.r-project.org/CRAN/refmans/ghyp/html/ghyp-constructors.html) |
| R **QRM**, **fitHeavyTail** | `QRM::fit.mst` fits a symmetric t by MCECM and returns `df, mu, Sigma`. Compare its scatter `Sigma` separately from its covariance. `fitHeavyTail::fit_mvt` supplies dense and factor fits, `fit_mvst` a GH skew-t fit. Compare the factor fit at a common rank and fixed $\nu$. In version 0.2.0 the dense free-$\nu$ update omits case weights, so compare that path with unit weights. Check weighted $\nu$ independently. [QRM source](https://github.com/cran/QRM/blob/0.4-35/R/Student.R#L46-L95) · [fitHeavyTail manual](https://cran.r-project.org/web/packages/fitHeavyTail/refman/fitHeavyTail.html) · [Shape update](https://github.com/cran/fitHeavyTail/blob/0.2.0/R/fit_mvt.R#L248-L296) |
| **SciPy** | `scipy.stats.multivariate_t(loc=mu, shape=S, df=nu)` supplies symmetric scoring and sampling. Its multivariate object has no fit method. Scalar `t.fit` and the multivariate fit are different comparisons. Use `dghyp` and independent integration for skew t. [Multivariate API](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.multivariate_t.html) · [Scalar API](https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.stats.t.html) |
| **TensorFlow Probability on JAX**, **NumPyro** | TFP's `MultivariateStudentTLinearOperator` takes a scale operator $L_S$, and NumPyro's `MultivariateStudentT` takes `scale_tril` $=L_S$. Both expose `log_prob` and `sample`. TFP 0.25.0 inherits `experimental_fit` but its multivariate t does not implement the MLE hook. NumPyro's distribution API supplies no dedicated fit. Benchmark their density and sampler in compatible environments. [TFP class](https://www.tensorflow.org/probability/api_docs/python/tfp/substrates/jax/distributions/MultivariateStudentTLinearOperator) · [Fit hook](https://github.com/tensorflow/probability/blob/v0.25.0/tensorflow_probability/python/distributions/distribution.py#L1692-L1716) · [NumPyro class](https://num.pyro.ai/en/stable/distributions.html#numpyro.distributions.continuous.MultivariateStudentT) |
| **CopulAX** | `mvt_student_t.fit` fits the multivariate distribution through its inherited low-dimensional likelihood routine. Its symmetric implementation optimizes $\nu$, retains the supplied location estimate and rescales the estimated scatter shape. Include its achieved likelihood as a JAX fitting comparison and identify the estimator used. [Distribution source](https://copulax.readthedocs.io/en/latest/_modules/copulax/_src/multivariate/mvt_student_t.html) · [Parameter reconstruction](https://github.com/tfm000/copulax/blob/main/copulax/_src/multivariate/mvt_student_t.py#L158-L190) |

In the other surveyed JAX APIs, core JAX 0.9.1 exports scalar t densities, Distrax 0.1.7 has no native multivariate t, and the FlowJAX 17.2.1 vector `StudentT` has independent coordinates. The last differs even for diagonal $S$, since an elliptical t shares $W$. The efax 2.6 catalogue covers exponential families, and Dynamax 0.1.5 offers model-specific state-space EM. [JAX exports](https://github.com/jax-ml/jax/blob/jax-v0.9.1/jax/scipy/stats/__init__.py) · [Distrax exports](https://github.com/google-deepmind/distrax/blob/v0.1.7/distrax/__init__.py) · [FlowJAX source](https://github.com/danielward27/flowjax/blob/v17.2.1/flowjax/distributions.py#L526-L563) · [efax](https://pypi.org/project/efax/2.6.0/) · [Dynamax](https://github.com/probml/dynamax/blob/0.1.5/dynamax/ssm.py#L314)

R's `mvnfast::dmvt` and `rmvt` give additional dense scoring and sampling references. `MixMatrix::MLmatrixt` fits a matrix t with row and column scales. The `fit.mst` reference belongs to QRM, a separate package from qrmtools. [mvnfast](https://cran.r-project.org/web/packages/mvnfast/refman/mvnfast.html) · [MixMatrix](https://cran.r-project.org/web/packages/MixMatrix/refman/MixMatrix.html) · [qrmtools index](https://cran.r-project.org/web/packages/qrmtools/refman/qrmtools.html)

A bivariate check used $\mu=(0.2,-0.3)$, $x=(1.2,-0.7)$, $(\alpha,\beta)=(2.5,1)$ and $\Sigma$ with diagonal $(2,0.8)$ and off-diagonal $0.4$. At zero drift the NInvG log density was $-2.523035769708$, matching SciPy at $S=0.4\Sigma$. With $\gamma=(0.6,-0.2)$ it was $-2.050345694351$, within $10^{-14}$ of independent integration over $\log Y$.[^ninvg]

**Acceptance checks**

1. **Density and posterior.** Cross-score both directions in float64, including $d=1,2$, correlated $S$, $\nu=1,2,4,8,30,100$, $x=\mu$, tails, and arbitrary inverse-gamma scales. For skew check both signs, the zero limit and independent integration over $\log Y$. Sweep each GIG rate down to zero, test both sides of $p_*=0,\pm1$, and distinguish proper posteriors, divergent moments and divergent densities. Require a regular-grid log-density error below $10^{-10}(1+|\log f_{\rm ref}|)$, and absolute near-face log-score error below $10^{-8}$ against refined quadrature. For a finite reference moment $m$, allow $10^{-10}+10^{-8}|m|$. Require the E-step mean log likelihood to equal direct weighted scoring.
2. **Estimation.** Use saved draws and the `smi.stocks` sample from {doc}`../distributions/ghyp_comparison`. Its existing fit comparison covers NIG and GH. Score each fitted law in both packages after matching latent units, starts, weights, bounds and penalties. Compare at matched accuracy, targeting $10^{-6}$ nats per observation on identified interior fixtures. Tighten stopping tolerances and measure the remaining gain. Check parameter recovery over repeated draws and profile $\nu$ near the Gaussian limit. Compare integer weights with row replication in unpenalized fits. Hand-check one weighted iteration including $\nu$, a fixed-$\nu$ run, and endpoint scores. For a constrained fit starting with nonzero drift, check $\gamma=0$ after each update and compare with an independent constrained maximum.[^comparison]
3. **Factors, priors and transformations.** Compare factor and dense scores at the same reconstructed $S$. Check the restricted normal equations, positive $D$, and invariance under rotations of $F$. Exercise translated data and priors, zero shrinkage, factor targets, zero-weight center observations and a required infinite moment. Check monotonicity of the objective actually optimized to roundoff on well-conditioned cases. Compare CPU and JAX values, compiled and eager kernels, and eventually padded histories, masks and failure flags.
4. **Draws and speed.** Compare projected quantiles and tail frequencies against independent draws with Monte Carlo error bands. Test projected means and covariances only where they exist, using degrees of freedom high enough for the sampling error estimate. Time batched density and draws against TFP and NumPyro. Time E-steps and complete fits separately against packages exposing comparable estimators. Start with $n=10^3,10^4$, $d=5,30,100$, then $d=500$ at ranks 5 and 20 where memory permits. Record versions, precision, device, peak memory, iterations, objective and stop reason. Separate compilation and transfers from warm resident execution, synchronize timed outputs, and report medians and spread over repeated runs. [JAX timing guide](https://docs.jax.dev/en/latest/benchmarking.html)

## 8. Risks and delivery order

An unconstrained positive $\nu$ permits singular likelihoods. Put $\mu$ on observations of total weight $w>0$ and set $S=\epsilon^2 I$. Their combined contribution to the weighted log likelihood is $-dw\log\epsilon+O(1)$. The other rows contribute $\nu(1-w)\log\epsilon+O(1)$. If $\nu(1-w)<dw$, the total tends to $+\infty$ as $\epsilon\downarrow0$. A free-$\nu$ fit can meet this inequality for any $w>0$. Report a regular local fit, boundary or failure, and expose bounds and priors for applications that require them. A small diagonal correction alone does not prove existence of an MLE. Extend the current dense sample-support diagnostic to `StudentT`.[^normalfit][^support]

Estimated working days include implementation, review and the stated acceptance checks. The first PR delivers a usable dense fit independently of the other families and the public compiled-fit work.

| PR | Working days | Deliverable and acceptance |
|---|---:|---|
| 1. Dense `StudentT` | 3–5 | Identified parameters, exact density, sampler, weighted symmetric fit, fixed/free/bounded $\nu$, and NInvG conversion. Verify the Cauchy case, weight replication, SciPy scores and a cross-scored R fit. |
| 2. GH skew Student-t | 1–2 | Dense/scalar and factor NInvG import/export, profiled or fixed shape, exact inverse-gamma posterior at zero skew. Check both backends, arbitrary latent units, and `dghyp` off symmetry. |
| 3. Symmetric dense, scalar and joint families | 3–5 | Shared exact boundaries and likelihood, constrained normal update, family-specific moment selection, observed-$Y$ fitting and GH warm starts. Compare all four families with R and test the VG center explicitly. |
| 4. `FactorStudentT` and symmetric factors | 3–5 | Reduced factor regression and all four constrained factor families. Compare reconstructed scatter, density, residuals and rank-matched t fits. |
| 5. Priors, incremental and compiled fits | 3–5 | Reduced-statistic targets, recentering, both MCECM updates and incremental state. Verify supported objectives. Integrate padded results when the shared driver supports them. |
| 6. Independent comparisons | 2–3 | Publish cross-scored fits, parameter recovery and matched-accuracy CPU/GPU timings. Compare ECM with ECME on slow $\nu$ profiles. |

The total is **15–25 working days**, excluding time waiting for devices or a shared-driver release. The open performance questions are whether ECME saves time at large $\nu$ and whether dense diagnostics dominate memory in low-rank fits.

[^prior]: `normix/distributions/gamma.py::Gamma.to_gig`, `normix/distributions/inverse_gamma.py::InverseGamma.to_gig`, `normix/distributions/inverse_gaussian.py::InverseGaussian.to_gig` and `normix/distributions/generalized_inverse_gaussian.py::GeneralizedInverseGaussian.to_gig` (also exported as `GIG`).

[^gauss]: `normix/distributions/normal.py::MultivariateNormal.log_prob`, `normix/distributions/normal.py::MultivariateNormal.from_expectation` and `normix/exponential_family.py::ExponentialFamily.fit`.

[^gh]: `normix/distributions/generalized_hyperbolic.py::GeneralizedHyperbolic.log_prob`, `normix/distributions/generalized_hyperbolic.py::UnivariateGeneralizedHyperbolic.from_classical`, `normix/distributions/generalized_hyperbolic.py::JointGeneralizedHyperbolic._subordinator_from_eta` and `normix/distributions/generalized_hyperbolic.py::FactorGeneralizedHyperbolic.m_step_subordinator`.

[^nig]: `normix/distributions/normal_inverse_gaussian.py::NormalInverseGaussian.log_prob`, `normix/distributions/normal_inverse_gaussian.py::UnivariateNormalInverseGaussian.from_classical`, `normix/distributions/normal_inverse_gaussian.py::JointNormalInverseGaussian._subordinator_from_eta`, `normix/distributions/normal_inverse_gaussian.py::FactorNormalInverseGaussian._subordinator_from_eta` and `normix/distributions/inverse_gaussian.py::InverseGaussian.from_expectation`.

[^vg]: `normix/distributions/variance_gamma.py::VarianceGamma.log_prob`, `normix/distributions/variance_gamma.py::UnivariateVarianceGamma.from_classical`, `normix/distributions/variance_gamma.py::JointVarianceGamma._subordinator_from_eta`, `normix/distributions/variance_gamma.py::FactorVarianceGamma._subordinator_from_eta` and `normix/distributions/gamma.py::Gamma.from_expectation`.

[^ninvg]: `normix/distributions/normal_inverse_gamma.py::NormalInverseGamma.log_prob`, `normix/distributions/normal_inverse_gamma.py::UnivariateNormalInverseGamma.from_classical`, `normix/distributions/normal_inverse_gamma.py::JointNormalInverseGamma.natural_params`, `normix/distributions/normal_inverse_gamma.py::JointNormalInverseGamma._subordinator_from_eta`, `normix/distributions/normal_inverse_gamma.py::FactorNormalInverseGamma.log_prob` and `normix/distributions/normal_inverse_gamma.py::FactorNormalInverseGamma._subordinator_from_eta`.

[^posterior]: `normix/mixtures/joint.py::JointNormalMixture.log_prob_joint`, `normix/mixtures/joint.py::JointNormalMixture._posterior_gig_params`, `normix/mixtures/factor.py::FactorNormalMixture._posterior_gig_params` and `normix/distributions/generalized_inverse_gaussian.py::_log_gig_partition_ratio`.

[^normalfit]: `normix/mixtures/marginal.py::NormalMixture.default_init`, `normix/mixtures/marginal.py::NormalMixture.m_step`, `normix/mixtures/joint.py::JointNormalMixture._mstep_normal_params`, `normix/fitting/eta.py::_checked_normal_params` and `normix/mixtures/factor.py::FactorNormalMixture._mstep_factor_params`.

[^views]: `normix/mixtures/marginal.py::MarginalMixture.fit`, `normix/mixtures/marginal.py::NormalMixture.joint`, `normix/mixtures/marginal.py::NormalMixture.replace`, `normix/mixtures/marginal.py::NormalMixture.project`, `normix/mixtures/marginal.py::_UnivariateNormalMixtureMixin.quantile_table`, `normix/mixtures/marginal.py::_UnivariateNormalMixtureMixin.rvs`, `normix/mixtures/joint.py::JointNormalMixture.rvs` and `normix/mixtures/factor.py::FactorNormalMixture.replace`.

[^jointfit]: `normix/exponential_family.py::ExponentialFamily.fit_mle`, `normix/exponential_family.py::ExponentialFamily.fit` and `normix/mixtures/joint.py::JointNormalMixture.from_expectation`.

[^eta]: `normix/exponential_family.py::ExponentialFamily.expectation_params`, `normix/mixtures/joint.py::JointNormalMixture.sufficient_statistics`, `normix/mixtures/joint.py::JointNormalMixture.expectation_params`, `normix/mixtures/joint.py::JointNormalMixture._assemble_natural_params`, `normix/mixtures/marginal.py::NormalMixture._aggregate_eta` and `normix/fitting/eta.py::NormalMixtureEta.rebase`.

[^init]: `normix/distributions/generalized_hyperbolic.py::GeneralizedHyperbolic.default_init`, `normix/distributions/generalized_hyperbolic.py::FactorGeneralizedHyperbolic.default_init` and `normix/distributions/generalized_hyperbolic.py::GeneralizedHyperbolic.m_step_subordinator`.

[^driver]: `normix/fitting/em.py::BatchEMFitter._fit_validated`, `normix/fitting/em.py::BatchEMFitter._em_step`, `normix/fitting/em.py::BatchEMFitter._mcecm_step`, `normix/fitting/em.py::IncrementalEMFitter.fit` and `normix/fitting/em.py::IncrementalEMFitter._incremental_inner_step_jax`.

[^factor]: `normix/mixtures/factor.py::FactorNormalMixture._solve`, `normix/mixtures/factor.py::FactorNormalMixture._log_det_sigma`, `normix/mixtures/factor.py::FactorNormalMixture.rvs`, `normix/mixtures/factor.py::FactorNormalMixture._aggregate_stats`, `normix/mixtures/factor.py::FactorNormalMixture._z_stats_from_six`, `normix/mixtures/factor.py::FactorNormalMixture._mstep_factor_params` and `normix/mixtures/factor.py::FactorNormalMixture.em_convergence_params`.

[^shrink]: `normix/fitting/eta_rules.py::Shrinkage.__init__`, `normix/fitting/eta_rules.py::Shrinkage.__call__`, `normix/fitting/eta.py::FactorMixtureStats.rebase`, `normix/fitting/eta.py::affine_combine`, `normix/fitting/shrinkage_targets.py::eta0_with_sigma`, `normix/fitting/shrinkage_targets.py::_em_reference_eta`, `normix/fitting/em.py::_recenter_eta_update` and `normix/fitting/em.py::BatchEMFitter._map_penalty_applies`.

[^jit]: `normix/fitting/em.py::BatchEMFitter._fit_validated`, `normix/fitting/em.py::BatchEMFitter._fit_scan`, `normix/fitting/em.py::_em_core` and `normix/distributions/normal_inverse_gamma.py::NormalInverseGamma._fit_defaults`.

[^floors]: `normix/mixtures/joint.py::JointNormalMixture._floored_posterior_gig_params`, `normix/mixtures/factor.py::FactorNormalMixture._floored_posterior_gig_params`, `normix/mixtures/marginal.py::NormalMixture.e_step`, `normix/mixtures/factor.py::FactorNormalMixture.e_step`, `normix/mixtures/marginal.py::MarginalMixture._resolve_alpha_min` and `normix/utils/constants.py::B_POST_FLOOR`.

[^kernel]: `normix/mixtures/joint.py::JointNormalMixture._compute_posterior_expectations`, `normix/mixtures/marginal.py::NormalMixture._e_step_subordinator_cpu`, `normix/mixtures/factor.py::FactorNormalMixture._e_step_subordinator_cpu`, `normix/distributions/generalized_inverse_gaussian.py::GeneralizedInverseGaussian._eta_psi_from_pab_jax`, `normix/distributions/generalized_inverse_gaussian.py::GeneralizedInverseGaussian._expectation_params_batch_cpu`, `normix/distributions/generalized_inverse_gaussian.py::_log_gig_partition` `normix/distributions/generalized_inverse_gaussian.py::_gig_degeneracy_flags` and `normix/utils/bessel.py::log_kv_moments`.

[^scale]: `normix/mixtures/marginal.py::NormalMixture.regularize_det_sigma`, `normix/mixtures/factor.py::FactorNormalMixture.regularize_det_sigma`, `normix/distributions/normal_inverse_gamma.py::NormalInverseGamma._build_rescaled`, `normix/distributions/normal_inverse_gamma.py::NormalInverseGamma.to_generalized_hyperbolic`, `normix/mixtures/joint.py::JointNormalMixture.to_joint_generalized_hyperbolic` and `normix/fitting/em.py::BatchEMFitter._regularize`.

[^root]: `normix/distributions/inverse_gamma.py::InverseGamma.from_expectation`, `normix/distributions/gamma.py::Gamma.from_expectation`, `normix/distributions/gamma.py::_newton_digamma` and `normix/distributions/gamma.py::_newton_digamma_cpu`.

[^moments]: `normix/distributions/inverse_gamma.py::InverseGamma.raw_moments`, `normix/mixtures/marginal.py::NormalMixture.mean`, `normix/mixtures/marginal.py::NormalMixture.cov`, `normix/mixtures/marginal.py::NormalMixture.skewness` and `normix/mixtures/marginal.py::_normal_mixture_skew_kurt`.

[^comparison]: `benchmarks/ghyp_comparison/conversion.py::from_ghyp`, `benchmarks/ghyp_comparison/compare.py::fit_case`, `benchmarks/ghyp_comparison/compare.py::compare` and `normix/mixtures/marginal.py::MarginalMixture.marginal_log_likelihood`.

[^support]: `normix/fitting/em.py::BatchEMFitter.fit` and `normix/fitting/em.py::_validate_fit_data`.
