# Multivariate Student-t and GH skew Student-t

## 1. Relationship to the research fit and to NormalInverseGamma

The symmetric Student-t and the generalized hyperbolic (GH) skew Student-t are both marginals of {py:class}`~normix.distributions.normal_inverse_gamma.NormalInverseGamma` (NInvG). The missing operation is a fit that keeps the model symmetric. Source references on this page refer to revision `53c180b`.[^law][^mstep]

Let $Y\sim\operatorname{InvGamma}(\alpha,\beta)$, with density proportional to $y^{-\alpha-1}\exp(-\beta/y)$ for $y>0$. Thus $\beta$ is the rate of $1/Y$ and the scale of $Y$. For $\alpha,\beta>0$ and positive definite $\Sigma$, NInvG uses

$$
X\mid Y=y\sim N_d(\mu+y\gamma,\ y\Sigma).
$$

In the GH convention with mixing density proportional to $y^{\lambda-1}\exp[-(\psi y+\chi/y)/2]$, NInvG is the limit $\psi\downarrow0$ with $\lambda=-\alpha$ and $\chi=2\beta$. Normix orders these coordinates as $(p,a,b)=(\lambda,\psi,\chi)$ and can store the exact boundary $a=0$.[^law]

**Conversion to Student parameters.** Write $S$ for Student scatter and $g$ for skew in the convention $\chi=\nu$. Set

$$
\nu=2\alpha,\qquad c=\beta/\alpha,\qquad W=Y/c,\qquad S=c\Sigma,\qquad g=c\gamma.
$$

Then $W\sim\operatorname{InvGamma}(\nu/2,\nu/2)$ and $X\mid W=w\sim N_d(\mu+wg,wS)$. The GH coordinates are $(\lambda,\chi,\psi)=(-\nu/2,\nu,0)$. Conversely, take $\alpha=\beta=\nu/2$, $\Sigma=S$ and $\gamma=g$. Any other $\beta>0$ gives the same marginal after dividing $S$ and $g$ by $c=\beta/\alpha$. Thus $\gamma=0$ gives exactly $t_d(\mu,S,\nu)$ for **every** $\beta>0$. The input matrix $\Sigma$ itself equals the usual t scatter precisely when $\alpha=\beta$. With skew, the same conversion gives the GH skew Student-t.

The redundancy concerns the marginal of $X$. Replacing $Y$ by $sY$ changes the latent units and sends $(\beta,\Sigma,\gamma)$ to $(s\beta,\Sigma/s,\gamma/s)$. The optional `det_sigma_one` fit chooses $s=\det(\Sigma)^{1/d}$. For `det_sigma_x`, the target is the **initial model's** log determinant $\tau$, so $s=\exp[(\log\det\Sigma-\tau)/d]$. The fitter default is `none`. The `a_eq_b` option leaves NInvG alone. Determinant normalization selects a representative of the same law and leaves the condition number unchanged.[^scale]

**What the research fit estimates.** An internal research script fits $(\mu,S,\nu)$ with $g=0$. It starts at the weighted Gaussian location and scatter with $\nu=8$. Observation weights $w_i$ sum to one and are equal or decay exponentially with age. With $Q_i=(x_i-\mu)^\top S^{-1}(x_i-\mu)$, each iteration computes

$$
t_i=E[1/W\mid x_i]=\frac{\nu+d}{\nu+Q_i},\qquad
E[\log(1/W)\mid x_i]=\operatorname{digamma}((\nu+d)/2)-\log((\nu+Q_i)/2).
$$

It then updates location and scatter by

$$
\mu^+=\frac{\sum_i w_i t_i x_i}{\sum_i w_i t_i},\qquad
S^+=\sum_i w_i t_i(x_i-\mu^+)(x_i-\mu^+)^\top .
$$

It maximizes the expected complete-data log likelihood in $\nu$ on $[2.1,100]$. It stops after at least three iterations when the absolute change in weighted mean log likelihood is below $0.001$, or at 80 iterations. A failed density check can produce a flagged Gaussian fallback.

The monthly analysis uses 1,260 returns and a 126-observation half-life. It selects a post-fit blend $(1-\rho)S+\rho S_0$ on 63 held-out observations. Its factor target $S_0$ is a low-rank approximation plus diagonal residual. To report a unit-mean latent variable for $\nu>2$, it replaces $W$ by $(\nu-2)W/\nu$ and $S$ by $\nu S/(\nu-2)$. This explains why a later inverse-gamma scale is $(\nu-2)/2$ although the fit used $\nu/2$. Observation weighting is available in the current batch fitter.[^weights]

## 2. Recommended API and moment contracts

Add a constrained **`StudentT`** marginal for symmetric fits. Expose the GH skew-t convention through **conversion methods on NInvG**. A symmetric constructor alone would let the first ordinary NInvG M-step estimate nonzero skew. A separate `SkewStudentT` class would duplicate the full NInvG marginal family. A skew fit can estimate the existing NInvG parameters and export the fitted law in Student units.[^mstep]

Proposed signatures follow the keyword-only classical constructors. Call `fit` on an initialized model. Here `sigma` denotes $S$, and the dense event has shape $(d,)$, including when $d=1$.[^law][^weights]

```text
StudentT.from_classical(*, mu, sigma, nu) -> StudentT
StudentT.default_init(X, *, sample_weight=None, nu=8.0) -> StudentT
StudentT.fit(self, X, *, sample_weight=None, **fitter_kwargs) -> EMResult
StudentT.to_normal_inverse_gamma() -> NormalInverseGamma
NormalInverseGamma.from_skew_student_t(*, mu, gamma, sigma, nu) -> NormalInverseGamma
NormalInverseGamma.to_skew_student_t_params() -> dict
FactorStudentT.from_classical(*, mu, F, D, nu) -> FactorStudentT
FactorNormalInverseGamma.from_skew_student_t(*, mu, gamma, F, D, nu) -> FactorNormalInverseGamma
FactorNormalInverseGamma.to_skew_student_t_params() -> dict
```

The export returns the constructor's named arguments. For a factor model export $\sqrt c\,F$ and $cD$. Back `StudentT` with one immutable NInvG joint containing $\mu$, a Cholesky factor of $S$, zero skew and the tied mixer. Derive `nu` from the shape. Reuse the sampler, which draws one mixing value per observation and shares it across coordinates.[^law]

Validate finite $\nu>0$ and positive definite scatter. Preserve the constraints in initialization, `replace`, expectation-statistic reconstruction and both M-step hooks. Use `regularization="none"` for this identified fit and reject determinant rescaling on it. Offer `fixed_nu` or `nu_bounds` as mutually exclusive family-specific `m_step_kwargs`. An omitted bound leaves the positive domain available. The research bounds are an estimator choice.[^scale][^mstep][^weights]

**Literature conventions.** In {ref}`McNeil, Frey and Embrechts <mcneil2010>`, $X=\mu+W\gamma+\sqrt W AZ$ with $Z\sim N_d(0,I)$ independent of $W$. Their $\gamma=g$ and $AA^\top=S$ in the $\chi=\nu$ convention. [Quantitative Risk Management, ch. 6 of the revised edition](https://press.princeton.edu/books/hardcover/9780691166278/quantitative-risk-management)

For a scalar projection $v^\top X$, put $s=v^\top Sv>0$ and $g_v=v^\top g$. Aas and Haff use conditional variance $V=sW$ and conditional mean $v^\top\mu+\beta_{\rm AH}V$. Hence $\delta^2=\nu s$, $\beta_{\rm AH}=g_v/s$, $\lambda=-\nu/2$ and $\alpha_{\rm AH}=\lvert\beta_{\rm AH}\rvert$. The reverse is $s=\delta^2/\nu$, $g_v=s\beta_{\rm AH}$. For multivariate GH coordinates with $\det\Delta=1$, take $k=(\det S)^{1/d}$, $\Delta=S/k$, $\delta^2=\nu k$, $\beta_{\rm GH}=S^{-1}g$ and $\alpha_{\rm GH}^2=\beta_{\rm GH}^\top\Delta\beta_{\rm GH}$. [Aas and Haff (2006)](https://doi.org/10.1093/jjfinec/nbj006) · {doc}`../distributions/ghyp_comparison`

Azzalini–Capitanio use $X=\xi+\sqrt{\nu/U}\,Z_{\rm SN}$, with location $\xi$, a skew-normal vector $Z_{\rm SN}$ and independent $U\sim\chi^2_\nu$. Selection generates the skew in $Z_{\rm SN}$. This gives a different family from the GH variance-mean mixture when skew is nonzero. [Azzalini and Capitanio (2003)](https://doi.org/10.1111/1467-9868.00391)

| Finite moment of $v^\top X$, $v\ne0$ | $g_v=0$ | $g_v\ne0$ |
|---|---|---|
| Mean | $\nu>1$ | $\nu>2$ |
| Variance | $\nu>2$ | $\nu>4$ |
| Third absolute moment (skewness) | $\nu>3$ | $\nu>6$ |
| Fourth moment (kurtosis) | $\nu>4$ | $\nu>8$ |

At equality the corresponding absolute moment diverges. The symmetric projection needs $E[W^{k/2}]$ for absolute moment $k$, and a skewed one needs $E[W^k]$. With $g_v\ne0$ the tail in the direction of $g_v$ is polynomial (survival exponent $\nu/2$), and the opposite tail decays exponentially. Orthogonal projections retain symmetric t tails. Where the requisite moments exist,

$$
E[X]=\mu+\frac{\nu}{\nu-2}g,\qquad
\operatorname{Cov}(X)=\frac{\nu}{\nu-2}S
 +\frac{2\nu^2}{(\nu-2)^2(\nu-4)}gg^\top .
$$

Omit the drift term for $g=0$ before evaluating either formula. The symmetric covariance is then $\nu S/(\nu-2)$ for $\nu>2$, and the excess kurtosis is $6/(\nu-4)$ for $\nu>4$. Normix uses $+\infty$ for missing means, variances and excess kurtoses. Its componentwise skewness returns zero by symmetry even when the third absolute moment diverges.[^moments] [Aas and Haff, §§2–3](https://doi.org/10.1093/jjfinec/nbj006)

**Exponential-family interface.** The observed t with unknown location, scatter and degrees of freedom is outside the regular exponential-family interface. The complete data $(X,Y)$ retain the NInvG joint representation. Its flat sufficient statistics are $(\log Y,1/Y,Y,X,X/Y,\operatorname{vec}(XX^\top)/Y)$. NInvG exposes the expectations of all six blocks. Some of its natural coordinates are constrained, so differentiating its restricted log partition need not recover those expectations. Use the existing `NormalMixtureEta` and its named fields for the constrained M-step. It stores the scalar means in the order $1/Y,Y,\log Y$ and measures location statistics relative to an explicit origin. The tied mixer needs the single combination $E[\log W]+E[1/W]$. Keep natural parameters on the joint. See {doc}`exponential_family` and {doc}`mixtures`.[^eta]

## 3. EM, factor analysis and shrinkage

Yes. Both laws can use `BatchEMFitter`. The symmetric fit needs an analytic E-step and constrained normal and mixer updates.[^weights][^mstep]

**E-step.** In Student units set $Q=(x-\mu)^\top S^{-1}(x-\mu)$, $p=-(\nu+d)/2$, $a=g^\top S^{-1}g$ and $b=\nu+Q$. Multiplying the normal likelihood by the inverse-gamma prior gives $W\mid x\sim\operatorname{GIG}(p,a,b)$ in normix order, or $(\lambda,\chi,\psi)=(p,b,a)$ in literature order. For $g\ne0$, $a>0$. With $z=\sqrt{ab}$ the needed moments are

$$
E[W^r\mid x]=(b/a)^{r/2}\frac{K_{p+r}(z)}{K_p(z)}\quad(r=-1,1),\qquad
E[\log W\mid x]=\tfrac12\log(b/a)+\partial_p\log K_p(z).
$$

For $g=0$ the posterior is exactly $\operatorname{InvGamma}(h,b/2)$, $h=(\nu+d)/2$. The inverse and log moments are $2h/b$ and $\log(b/2)-\operatorname{digamma}(h)$. Its mean is $b/[2(h-1)]$ for $h>1$ and infinite otherwise. The symmetric location, scatter and $\nu$ updates never need this mean. An unrestricted skew update starting at $g=0$ does need it. For $\nu+d\le2$, use a nonzero skew start or report that this update is undefined.[^mstep]

Use `log1p` for the final term of the symmetric log density,

$$
\log f(x)=\log\Gamma(h)-\log\Gamma(\nu/2)
 -\tfrac12\bigl[\log\det S+d\log(\nu\pi)\bigr]-h\log(1+Q/\nu).
$$

For positive $a$, reuse the GIG moment bundle and the density's log-partition ratio.[^posterior]

**The boundary needs its own E-step.** The marginal density already uses an analytic inverse-gamma limit. The batched posterior moment paths floor the rates at `LOG_EPS` (JAX) or `TINY` (CPU) and evaluate Bessel moments. At $d=\nu=1$, $g=\mu=x=0$, $S=1$, a float64 check gave $E[W\mid x]\approx34.65$ and $345.50$, respectively. The true mean is infinite. Use the exact zero-skew branch on both backends. For tiny positive $a$, retain its magnitude in the log-domain evaluation and check the moment ratios against quadrature. At $p=-1$, for example, $K_{p+1}(z)=K_0(z)$ grows logarithmically as $z\downarrow0$. SciPy 1.17.0's scalar `genhyperbolic` gives `NaN` log density at its $a_{\rm SciPy}=\lvert b_{\rm SciPy}\rvert>0$ t boundary. Compare there by integration or with R. See {doc}`../distributions/scipy_conversion`.[^boundary] [Small-argument Bessel limits](https://dlmf.nist.gov/10.30)

**M-step.** Reuse the weighted reductions and the batch EM driver. For the symmetric model use the weighted location and scatter of §1, including the statistic origin. For the skew model the existing normal-block solve jointly updates location, drift and dispersion.[^weights][^mstep] With the mixer tied, let $T=\sum_i w_i E[1/W\mid x_i]$ and $L=\sum_i w_i E[\log W\mid x_i]$. For $u=\nu/2$, the conditional maximizer solves

$$
\log u-\operatorname{digamma}(u)+1-L-T=0.
$$

The score decreases strictly for $u>0$. Reuse the existing scalar inverse of $\operatorname{digamma}(u)-\log u$ with target $1-L-T$. Check the residual and use the one-sided score at a bound. Distinguish root failure from a Gaussian limit. For differentiable fits, attach the interior root's implicit derivative $du=(dL+dT)/(1/u-\operatorname{trigamma}(u))$.[^root]

For an ordinary **skew NInvG fit**, the free scale update is $\beta=u/T$ and the profiled shape equation is $\log u-\operatorname{digamma}(u)=L+\log T$ in that fit's latent units. With fixed $\nu$, set $u=\nu/2$ and still update $\beta$. Bounds constrain the profiled shape solve. Re-express the result in Student units after fitting. Both parametrizations span the same skew marginals, though their EM iterates can differ. The three-parameter GIG inversion is unnecessary for either fit.[^mstep][^root]

ECM updates $\nu$ using the expected complete-data criterion. ECME would maximize the *observed* likelihood over $\nu$ after the normal update. The existing MCECM option recomputes the E-step between conditional updates. Use ECM first and compare ECME on flat $\nu$ profiles.[^mstep] [Liu and Rubin (1995)](https://www3.stat.sinica.edu.tw/statistica/j5n1/j5n12/j5n12.htm)

**Factors.** `FactorNormalInverseGamma` already represents skew t with $S=FF^\top+\operatorname{diag}(D)$ in Student units. Reuse its Woodbury solves, determinant, sampling and latent-factor expectations. For `FactorStudentT`, remove the drift column from the joint regression for $(\mu,F)$ and update $D$ from the diagonal expected residual scatter. Setting the estimated drift back to zero would invalidate the other fitted coefficients. Remove products of zero drift and infinite $E[W\mid x]$ from the symmetric factor statistics. The current reduction forms a dense $d\times d$ scatter even with few factors. Measure its memory cost at $d=500$. Compare reconstructed scatter across fits because $F$ admits rotations. See {doc}`../distributions/factor_variants`.[^factor]

**Shrinkage.** The batch fitter reduces observations with normalized weights and passes $1/\sum_i w_i^2$ to expectation-update rules. `Shrinkage` combines sufficient statistics before the M-step. Dense isotropic, diagonal and custom scatter targets can be reused in Student units. Factor fits need a matching `FactorMixtureStats` target. The dense scatter-substitution helper rejects factor models. Keep explicit targets finite and distinguish the fitter's finite reference from public moments. Check the penalized objective only for the supported dense scalar shrinkage with identity update. Report ordinary log likelihood separately for factor and per-field rules. Reproducing the research estimator requires its **post-fit** scatter blend.[^weights][^shrink]

**Where this fits in the JIT work.** The main sequence is A1 → B1 → B2 → C → D1 → D2 → E → F. A1 pinned behavior. B1 extracted the fixed-shape batch core. Both are in `53c180b`. The current public result is trimmed on the host. Plain EM uses the compiled scan with both backends set to `jax`, no expectation-update rule and verbosity at most one. The dense NInvG convenience fit selects a CPU E-step by default.[^jit] [A1](https://github.com/xshi19/normix/pull/184) · [B1](https://github.com/xshi19/normix/pull/189)

Start the density, conversions and eager constrained fit on B1. B2 supplies the public padded `fit(trim=False)` contract for outer compilation and batching. C adds GH warm starts and is independent of Student initialization. D1 gates compiled MCECM, D2 gates compiled shrinkage, and E gates early exit and the differentiable scan option. Use F's CPU/GPU measurements before proposing backend defaults. The distribution work can proceed alongside this sequence. See {doc}`em_framework` §6.[^jit]

## 4. Ecosystem and comparison plan

| Package and version checked | Law and public API | Fitting |
|---|---|---|
| TensorFlow Probability 0.25.0, JAX substrate | `tfp.substrates.jax.distributions.StudentT` is scalar. `MultivariateStudentTLinearOperator` in the same namespace takes `df, loc, scale` with $S=LL^\top$ for scale operator $L$. Both score and sample. | Neither class implements the MLE hook behind the inherited `experimental_fit`. Run this release in its own compatible environment (tested with JAX 0.4.35). [Scalar](https://www.tensorflow.org/probability/api_docs/python/tfp/substrates/jax/distributions/StudentT) · [Multivariate](https://www.tensorflow.org/probability/api_docs/python/tfp/substrates/jax/distributions/MultivariateStudentTLinearOperator) · [Fit contract](https://github.com/tensorflow/probability/blob/v0.25.0/tensorflow_probability/python/distributions/distribution.py#L1698-L1716) · [Release](https://github.com/tensorflow/probability/releases/tag/v0.25.0) |
| NumPyro 0.19.0 | `numpyro.distributions.MultivariateStudentT(df, loc, scale_tril)`, $S=LL^\top$. `StudentT` is scalar. Both have `log_prob` and `sample`. | Distribution objects supply evaluation and draws. Inference requires a model or an optimizer. [Distribution reference](https://num.pyro.ai/en/0.19.0/distributions.html#numpyro.distributions.continuous.MultivariateStudentT) |
| Distrax 0.1.7 | The native exports include multivariate normals and `as_distribution` for interoperability. There is no native Student-t class in this release. | No native t fitter. [Versioned exports](https://github.com/google-deepmind/distrax/blob/v0.1.7/distrax/__init__.py) |
| JAX 0.9.1 | `jax.scipy.stats.t.pdf` and `logpdf` are scalar. `jax.random.t` draws scalar t variates. `jax.scipy.stats` has no `multivariate_t`. | No t fit in these APIs. [Stats namespace](https://github.com/jax-ml/jax/blob/jax-v0.9.1/jax/scipy/stats/__init__.py) · [Scalar densities](https://github.com/jax-ml/jax/blob/jax-v0.9.1/jax/scipy/stats/t.py) · [Sampler](https://docs.jax.dev/en/latest/_autosummary/jax.random.t.html) |
| FlowJAX 17.2.1 | `flowjax.distributions.StudentT` sums scalar log densities for vector parameters. Those independent coordinates have separate mixing variables. | Generic gradient training with `fit_to_data`. It fits a different vector law from a shared-mixer t. [Distribution source](https://github.com/danielward27/flowjax/blob/v17.2.1/flowjax/distributions.py#L526-L563) · [Training](https://danielward27.github.io/flowjax/api/training.html) |
| efax 2.6.0 and Dynamax 0.1.5 (JAX) | The efax distribution catalogue includes inverse gamma and normals. It lists no Student-t marginal. Dynamax exposes `SSM.fit_em` for state-space models. | The first provides exponential-family estimation. The second needs model-specific inference and M-steps. Neither API supplies a standalone GH skew-t fit. [efax catalogue](https://pypi.org/project/efax/2.6.0/) · [Dynamax EM](https://github.com/probml/dynamax/blob/0.1.5/dynamax/ssm.py#L314) |
| SciPy 1.17.0 | `scipy.stats.multivariate_t(loc, shape, df)` takes $S$ as `shape` and provides `logpdf`, `cdf` and `rvs`. | No `fit` on the multivariate object. The scalar `scipy.stats.t.fit` does perform MLE. [Multivariate](https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.stats.multivariate_t.html) · [Scalar](https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.stats.t.html) |
| R ghyp 1.6.5 | `student.t(nu, chi, mu, sigma, gamma)`, `dghyp` and `rghyp` cover both laws. Set `chi=nu` for Student units. The default $\chi=\nu-2$ gives a unit-mean mixer for $\nu>2$. Univariate `sigma` is a standard-deviation scale, multivariate `sigma` a matrix. | `fit.tuv` uses numerical likelihood optimization, `fit.tmv` uses multi-cycle ECM. Set `symmetric=TRUE` for the symmetric fit. [Manual](https://cran.r-project.org/web/packages/ghyp/refman/ghyp.html) |
| R QRM 0.4-35 and qrmtools 0.0-19 | QRM exports `dmt`, `rmt` and `fit.mst` for the symmetric multivariate t. | `QRM::fit.mst` fixes symmetry and uses MCECM to estimate $\nu$. The separate qrmtools package does not export `fit.mst`. [QRM fitter](https://github.com/cran/QRM/blob/0.4-35/R/Student.R#L46-L95) · [QRM manual](https://cran.r-project.org/web/packages/QRM/refman/QRM.html) · [qrmtools index](https://cran.r-project.org/web/packages/qrmtools/refman/qrmtools.html) |
| R mvnfast 0.2.8 | `dmvt` and `rmvt` score and sample a multivariate symmetric t. | Density and sampling baseline only. [Manual](https://cran.r-project.org/web/packages/mvnfast/refman/mvnfast.html) |
| R fitHeavyTail 0.2.0 | `fit_mvt` fits symmetric t, including a factor option. `fit_mvst` fits the multivariate GH skew-t. | EM-type MLE, with a parameter-expansion option. The dense symmetric path accepts case weights, but its $\nu$ update omits them. Use a separate weighted reference when estimating $\nu$. [Manual](https://cran.r-project.org/web/packages/fitHeavyTail/refman/fitHeavyTail.html) · [Shape update](https://github.com/cran/fitHeavyTail/blob/0.2.0/R/fit_mvt.R#L248-L296) |
| R MixMatrix 0.2.8 | `dmatrixt` and `rmatrixt` use matrix-valued observations and row and column scale matrices. | `MLmatrixt` uses ECME and can estimate degrees of freedom with `fixed=FALSE`. A general matrix t has a different likelihood from a vectorized multivariate t. [Manual](https://cran.r-project.org/web/packages/MixMatrix/refman/MixMatrix.html) |
| Python arch 7.2.0 | `arch.univariate.SkewStudent` implements Hansen's standardized scalar skew-t, with conditional log likelihood and simulation. | `ARCHModel.fit` estimates an enclosing volatility model. Its skew law is unsuitable as a GH density or fitting reference. [Distribution](https://arch.readthedocs.io/en/stable/univariate/generated/arch.univariate.SkewStudent.html) · [Model fit](https://arch.readthedocs.io/en/stable/univariate/generated/generated/arch.univariate.base.ARCHModel.fit.html) |

**Accuracy before timing.** Extend {doc}`../distributions/ghyp_comparison`. Its saved density grid already includes skew Student points in one and two dimensions and three ghyp parametrizations. Its timed fits and cross-scored likelihoods cover NIG and GH.[^bench] Proposed acceptance thresholds below apply to float64.

A bivariate spot check used $(\alpha,\beta)=(2.5,1)$, $\mu=(0.2,-0.3)$, $\Sigma_{11}=2$, $\Sigma_{22}=0.8$, $\Sigma_{12}=0.4$ and $x=(1.2,-0.7)$. The NInvG log density was $-2.523035769708$ for zero skew and $-2.050345694351$ for $\gamma=(0.6,-0.2)$. Both agreed with independent integration over $\log Y$ to $10^{-14}$.[^law]

1. **Fixed densities and posteriors.** Keep the five scalar points and their bivariate Cartesian grid. Add correlated scatter, unequal inverse-gamma parameters, the center and both tails. Cover $\nu=1,2,4,8,30,100$. Approach $\psi=0$ at fixed skew, then approach zero skew from both signs on the $\psi=0$ face. Compare symmetric values with SciPy and the two multivariate JAX distributions, skew values with `dghyp`, and both with independent quadrature over $\log W$. Accept pointwise log-density error $\le 10^{-10}+10^{-10}\lvert\log f_{\rm ref}\rvert$ on the regular grid. For near-boundary cases refine quadrature until two refinements agree to $10^{-10}$, then require $10^{-8}$ absolute log-density agreement. Check each finite posterior moment to relative $10^{-8}$ with $10^{-10}$ absolute allowance and check divergent moments explicitly.
2. **Sampling.** Use independent seeds and compare projected means, covariances and excess kurtoses with their analytic values. At $\nu=24$ even the skew eighth moment exists. Use at least 20 independent batches and a five-Monte-Carlo-standard-error band. At lower $\nu$, compare projected tail probabilities at fixed reference quantiles using binomial uncertainty. A divergent moment has no sample-moment accuracy target.
3. **Fitting.** Reuse the 1,769 percentage-return rows of `smi.stocks` in dimensions one and three. Add saved draws with known $(\mu,S,g,\nu)$, a symmetric fit with fixed $\nu$, and fits with interior and bound-active $\nu$. Match starts, weights, bounds, rank and penalty. For dense fits use `fit.tuv` and `fit.tmv`, then score both estimates with `dghyp` and `log_prob` after conversion to $\chi=\nu$. For symmetric factor fits compare `fitHeavyTail::fit_mvt` at a common rank and fixed $\nu$. Report totals for unit weights and $\sum_i w_i\log f(x_i)$ for normalized weights. For case weights, check integer replication and the independently weighted scalar objective. Run each package's default stop, then match accuracy at $10^{-6}$ nats per observation. Tighten to $10^{-9}$ and measure the extra gain from each returned model. An Aitken remaining gap and a change in total log likelihood are different stop rules.[^jit][^bench]
4. **Parameter recovery.** For well-identified fixtures at matched accuracy, target a between-fit mean log-likelihood gap below $10^{-6}$, location and skew differences below $0.005$ in scatter-standardized norm, relative scatter error below $0.005$ (Frobenius norm), and relative $\nu$ error below $0.01$. Report the independent score or one-sided score at a bound. Across simulations report bias and RMSE against the generating $\nu$. Near the Gaussian limit compare likelihood profiles and bound hits since many values of $\nu$ can fit equally well.
5. **Speed.** Time batched log density, sampling, one E-step and the complete fit separately on CPU and GPU. Use $d=5,10,30,100,500$, $n=10^3,10^4$ for fits and also $10^5$ for scoring. At $d=500$ include ranks 5 and 20, dense scoring at the reconstructed scatter, and a dense fit where memory permits. Match the estimator and achieved accuracy for fit-time ratios. Record cold first-call latency from fresh processes with the persistent cache disabled. Warm each shape, dtype, device and static configuration. Synchronize inputs and call `jax.block_until_ready` on all timed outputs before stopping the clock. Use at least three cold and seven warm repeats, alternate competitors and report the median, interquartile range and raw times. [JAX synchronization](https://docs.jax.dev/en/latest/_autosummary/jax.block_until_ready.html)

Publish fixture hashes, seeds, versions, precision, device model, thread counts, backends, rank, transfer policy and peak memory with the timings. Record iterations, evaluated likelihoods, parameter errors, stopping reasons, failed fits and memory limits alongside throughput. Keep fixture generation and cross-scoring outside the fit timer. Report transfer-inclusive time separately from resident-device time.

## 5. Risks, effort and phased delivery

The main statistical risks are weak identification of large $\nu$ and singular scatter. For example, center a spherical fit on one observation of weight $w$ and let its scale tend to zero. If $\nu(1-w)<dw$, the weighted likelihood is unbounded along that path. Expose convergence and bound status, and test singular samples separately. The main numerical risks are the small-skew posterior, divergent moments and cancellation at large locations. The main cost uncertainty is the dense scatter reduction in the factor fit.[^eta][^boundary][^factor]

Allow **five PRs**, roughly 9–15 engineering days, excluding the shared JIT work and time waiting for accelerator runs. The first two deliver the dense symmetric fit and standard skew-t conversion. The factor change carries the most uncertainty.

| PR and size | Scope and principal files | Tests and acceptance |
|---|---|---|
| 1 · Exact posterior and conversions · medium | `normix/distributions/normal_inverse_gamma.py`, `normix/mixtures/joint.py`, `normix/mixtures/marginal.py`, `normix/mixtures/factor.py`. Share the analytic inverse-gamma posterior across dense/factor and CPU/JAX, add skew-t import/export. | Extend `tests/test_posterior_gig.py` and `tests/test_normal_inverse_gamma.py`. Verify the divergent Cauchy conditional, finite moments, aggregate log likelihood against direct scoring, tiny positive skew against quadrature and round trips under arbitrary mixer scales. |
| 2 · Dense symmetric model and fit · medium | New `normix/distributions/student_t.py`, exports in `normix/distributions/__init__.py` and `normix/__init__.py`. Implement the identified normal block, tied shape solve and fixed/bounded $\nu$ controls, including the profiled option in `normix/distributions/normal_inverse_gamma.py`. | New `tests/test_student_t.py` and cases in `tests/test_weighted_em.py`. Match SciPy densities and a hand-computed weighted iteration. Preserve symmetry and tied shape after replacement and every update. Check endpoint scores, solver failure, zero weights, integer replication and monotone unpenalized likelihood to roundoff. |
| 3 · Factor fit and shrinkage · larger | `normix/distributions/student_t.py`, `normix/mixtures/factor.py`, `normix/fitting/shrinkage_targets.py` and the two export modules. Implement the drift-free factor regression and integrate finite, origin-aware priors. | Extend `tests/test_factor_mixture.py` and `tests/test_weighted_em.py`. Require dense/factor scores to agree at identical $S$, invariant scores under loading rotations, positive $D$, and the constrained normal equations after one M-step. Exercise zero shrinkage, translated priors and scalar versus per-field objectives. |
| 4 · Compiled fits · small after B2/D1/D2 | `normix/fitting/em.py` only where model dispatch needs it, plus `docs/design/em_framework.md`. Exercise Student fits through the common padded result. | Extend `tests/test_jit_contract.py` and `tests/test_em_cpu_vs_jax.py`. Compare eager, compiled and batched fits on the valid history, model, flags and mask. Test derivatives only in E's supported mode, away from active bounds. |
| 5 · Independent comparison · medium | `benchmarks/ghyp_comparison/{generate_fixture.R,compare.R,compare.py,conversion.py}`, `tests/data/ghyp_logpdf.json` and `docs/distributions/ghyp_comparison.md`. | Extend `tests/test_ghyp_conversion.py` with saved references. Publish the two-way likelihood table, $\nu$ profiles and cold/warm timings from §4, including failures and unavailable device results. |

[^law]: `normix/distributions/normal_inverse_gamma.py::JointNormalInverseGamma.from_classical`, `normix/distributions/normal_inverse_gamma.py::JointNormalInverseGamma.subordinator`, `normix/distributions/normal_inverse_gamma.py::NormalInverseGamma.log_prob`, `normix/distributions/inverse_gamma.py::InverseGamma.to_gig`, `normix/mixtures/joint.py::JointNormalMixture.rvs`.
[^scale]: `normix/mixtures/marginal.py::NormalMixture.regularize_det_sigma`, `normix/mixtures/marginal.py::NormalMixture.regularize_a_eq_b`, `normix/distributions/normal_inverse_gamma.py::NormalInverseGamma._build_rescaled`, `normix/fitting/em.py::BatchEMFitter.__init__`, `normix/fitting/em.py::BatchEMFitter.fit` and `normix/fitting/em.py::BatchEMFitter._regularize`.
[^weights]: `normix/mixtures/marginal.py::MarginalMixture.fit`, `normix/mixtures/marginal.py::NormalMixture._aggregate_eta`, `normix/fitting/em.py::BatchEMFitter._em_step`.
[^mstep]: `normix/mixtures/marginal.py::NormalMixture.m_step`, `normix/mixtures/joint.py::JointNormalMixture._mstep_normal_params`, `normix/distributions/normal_inverse_gamma.py::JointNormalInverseGamma._subordinator_from_eta`, `normix/distributions/inverse_gamma.py::InverseGamma.from_expectation`, `normix/fitting/em.py::BatchEMFitter._mcecm_step`.
[^moments]: `normix/distributions/inverse_gamma.py::InverseGamma.raw_moments`, `normix/mixtures/marginal.py::_normal_mixture_mean`, `normix/mixtures/marginal.py::_normal_mixture_cov`, `normix/mixtures/marginal.py::_normal_mixture_skew_kurt`.
[^eta]: `normix/exponential_family.py::ExponentialFamily.expectation_params`, `normix/mixtures/marginal.py::NormalMixture`, `normix/distributions/normal_inverse_gamma.py::JointNormalInverseGamma.natural_params`, `normix/mixtures/joint.py::JointNormalMixture.sufficient_statistics`, `normix/mixtures/joint.py::JointNormalMixture.expectation_params`, `normix/mixtures/joint.py::JointNormalMixture.from_expectation`, `normix/fitting/eta.py::NormalMixtureEta.rebase`.
[^posterior]: `normix/mixtures/joint.py::JointNormalMixture._posterior_gig_params`, `normix/mixtures/joint.py::JointNormalMixture._compute_posterior_expectations`, `normix/utils/bessel.py::log_kv_moments`, `normix/distributions/generalized_inverse_gaussian.py::_log_gig_partition_ratio`.
[^boundary]: `normix/distributions/generalized_inverse_gaussian.py::_gig_degeneracy_flags` and `normix/distributions/generalized_inverse_gaussian.py::_log_gig_partition` select the density limit. `normix/distributions/generalized_inverse_gaussian.py::GeneralizedInverseGaussian._eta_psi_from_pab_jax` and `normix/distributions/generalized_inverse_gaussian.py::GeneralizedInverseGaussian._expectation_params_batch_cpu` floor the moment inputs. See also `normix/utils/bessel.py::log_kv` and `tests/test_scipy_conversion.py::test_normal_inverse_gamma_scipy_boundary`.
[^root]: `normix/distributions/gamma.py::_newton_digamma`, `normix/distributions/gamma.py::_newton_digamma_cpu`, `normix/distributions/generalized_inverse_gaussian.py::GeneralizedInverseGaussian.from_expectation`, `normix/fitting/solvers.py::make_jit_newton_solver`.
[^factor]: `normix/distributions/normal_inverse_gamma.py::FactorNormalInverseGamma.log_prob`, `normix/mixtures/factor.py::FactorNormalMixture._solve`, `normix/mixtures/factor.py::FactorNormalMixture._log_det_sigma`, `normix/mixtures/factor.py::FactorNormalMixture.rvs`, `normix/mixtures/factor.py::FactorNormalMixture._aggregate_stats`, `normix/mixtures/factor.py::FactorNormalMixture._z_stats_from_six`, `normix/mixtures/factor.py::FactorNormalMixture._mstep_factor_params`.
[^shrink]: `normix/fitting/eta.py::FactorMixtureStats`, `normix/fitting/eta_rules.py::Shrinkage`, `normix/fitting/shrinkage_targets.py::eta0_with_sigma`, `normix/fitting/shrinkage_targets.py::eta0_diagonal`, `normix/fitting/shrinkage_targets.py::eta0_isotropic`, `normix/fitting/shrinkage_targets.py::_em_reference_eta`, `normix/fitting/em.py::_recenter_eta_update`, `normix/fitting/em.py::BatchEMFitter._map_penalty_applies`.
[^jit]: `normix/fitting/em.py::BatchEMFitter.fit`, `normix/fitting/em.py::BatchEMFitter._fit_scan`, `normix/fitting/em.py::_em_core`, `normix/distributions/normal_inverse_gamma.py::NormalInverseGamma._fit_defaults`, `tests/test_jit_contract.py::test_jit_jax_backend_fit_returns_finite_params`.
[^bench]: `benchmarks/ghyp_comparison/conversion.py::from_ghyp`, `benchmarks/ghyp_comparison/compare.py::density_check`, `benchmarks/ghyp_comparison/compare.py::fit_case`, `benchmarks/ghyp_comparison/compare.py::compare`, `tests/test_ghyp_conversion.py::test_symmetric_student_t_unit_mean_scale`.
