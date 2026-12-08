---
myst:
  html_meta:
    "description lang=en": "Use normix as a Python alternative to R's ghyp for univariate and multivariate generalized hyperbolic models. Convert parameters and compare fitted likelihoods on Swiss stock returns."
---

# Comparing normix with the R package ghyp

normix is a Python alternative to {ref}`ghyp <ghyp-cran>` for fitting, sampling and
evaluating univariate and multivariate generalized hyperbolic (GH) distributions.
To move a fitted model from R, export `coef(fit, type = "chi.psi")`.
**Square ghyp's univariate `sigma`. Copy its multivariate `sigma` matrix directly.**

## Functions and features

| Available in | [ghyp 1.6.5](https://cran.r-project.org/web/packages/ghyp/refman/ghyp.html) | normix 0.5.0 |
|---|---|---|
| Both | `ghyp`, `NIG`, `VG`, `student.t`, `hyp` | {doc}`GeneralizedHyperbolic <generalized_hyperbolic>`, {doc}`NormalInverseGaussian <normal_inverse_gaussian>`, {doc}`VarianceGamma <variance_gamma>`, {doc}`NormalInverseGamma <normal_inverse_gamma>`, and GH with fixed shape for `hyp`. Prefix the class with `Univariate` for the scalar API. |
| Both | `dghyp`, `dghyp(..., logvalue=TRUE)`, `rghyp` | `pdf`, `log_prob`, `rvs`. Batch single-observation densities with `jax.vmap`. |
| Both | Univariate `pghyp`, `qghyp` | Univariate `cdf`, `ppf`. |
| Both | `mean`, `vcov`, univariate `ghyp.skewness`, `ghyp.kurtosis` | `mean`, `cov` (scalar `var`), componentwise `skewness`, `kurtosis`. Add 3 to normix excess kurtosis to match ghyp kurtosis. |
| Both | `fit.ghypuv`, `fit.NIGuv`, `fit.VGuv`, `fit.tuv` | ghyp uses `optim`. In normix, initialize the matching class and call `model.fit(X)` on an $(n,1)$ array. |
| Both | `fit.ghypmv`, `fit.NIGmv`, `fit.VGmv`, `fit.tmv` | Pass an $(n,d)$ array to `fit`. ghyp uses multi-cycle ECM (MCECM). normix offers batch EM or MCECM. See {doc}`/design/em_framework`. |
| Both | `logLik(fit)`, `ghyp.fit.info(fit)` | `marginal_log_likelihood(X)` gives the **mean** log-likelihood. Multiply by $n$ for the unweighted total. The fit result records convergence and iteration count. |
| Both | `transform(model, multiplier=w)` for a portfolio | {py:meth}`~normix.mixtures.marginal.NormalMixture.project` returns the univariate law of $w^\top X$. ghyp also accepts an affine matrix transform. |
| Both | `qghyp` for a quantile, `ESghyp` for expected shortfall | For return $X$ and lower-tail probability $q$, `CVaR(q).var(model)` corresponds to `-qghyp(q, obj)`. `CVaR(q).value(model)` corresponds to `-ESghyp(q, obj, distr="return")`. Both sides take a univariate law: project a multivariate model first, with `project` in normix or `transform` in ghyp. ghyp has no exported `VaRghyp`. See {doc}`/theory/cvar_derivatives`. |
| Both | `portfolio.optimize` with standard deviation, VaR or expected shortfall | {py:class}`~normix.finance.optimization.MeanRiskProblem` computes efficient frontiers with {py:class}`~normix.finance.risk.CVaR`. ghyp also offers tangency portfolios for standard deviation. VaR and expected-shortfall tangency require an elliptical law. |
| Only ghyp | `fit.hypuv`, `fit.hypmv`, `opt.pars` to fix parameters, `symmetric=TRUE` | The GH constructor accepts the hyperbolic shape. A general GH fit estimates that shape. |
| Only ghyp | `AIC`, `stepAIC.ghyp`, `lik.ratio.test`, `qqghyp` | No built-in AIC selection or likelihood-ratio test. For quantile plots, see {doc}`/tutorials/stats/02_goodness_of_fit`. |
| Only ghyp | Multivariate `pghyp` by Monte Carlo, `ghyp.moment` for general univariate orders | No corresponding mixture methods. |
| Only ghyp | `ghyp.omega`, the Omega performance ratio $\Omega(L)=C(L)/P(L)$ of call to put price at threshold $L$ | No corresponding performance measure. |
| Only normix | — | [JAX](https://docs.jax.dev/en/latest/) JIT compilation, automatic differentiation and GPU execution for density kernels. Joint $(X,Y)$ models expose {doc}`natural and expectation parameters <../design/exponential_family>`. |
| Only normix | — | {doc}`Factor mixtures <factor_variants>` with low-rank-plus-diagonal dispersion, incremental EM and expectation-parameter {doc}`shrinkage <../theory/shrinkage>`. |

## Convert parameters

Both packages use the conditional law $X\mid Y=y\sim N_d(\mu+y\gamma,y\Sigma)$.
The location $\mu$ and skew vector $\gamma$ carry over. normix calls $\Sigma$
`sigma` in `from_classical`. It is the conditional covariance at $y=1$.
When the moments exist, $\operatorname{Cov}(X)=E[Y]\Sigma+\operatorname{Var}(Y)\gamma\gamma^\top$.
See {doc}`/theory/gh` and the {ref}`ghyp vignette, §4 <ghyp-vignette>`.

**Chi/psi.** For $y>0$, the GIG mixing density is proportional to
$y^{\lambda-1}\exp[-(\psi y+\chi/y)/2]$. Matching the coefficients of
$y$ and $1/y$ to the {doc}`normix GIG <gig>` gives
$(p,a,b)=(\lambda,\psi,\chi)$. For example, these models give
$\log f(0)=-1.19052829203673$.

```r
obj <- ghyp::ghyp(lambda=0.8, chi=0.9, psi=2.3, mu=0.3, sigma=1.4, gamma=-0.45)
ghyp::dghyp(0, obj, logvalue=TRUE)
```

```python
import jax
jax.config.update("jax_enable_x64", True)
from normix import UnivariateGeneralizedHyperbolic

model = UnivariateGeneralizedHyperbolic.from_classical(
    p=0.8, a=2.3, b=0.9, mu=0.3, sigma=1.4**2, gamma=-0.45,
)
model.log_prob(0.0)
```

**Alpha-bar.** `ghyp(lambda=..., alpha.bar=...)` fixes $E[Y]=1$.
For $\bar\alpha=\sqrt{ab}>0$, the GIG mean is
$\sqrt{b/a}\,K_{p+1}(\bar\alpha)/K_p(\bar\alpha)$, where $K_p$ is the modified
Bessel function of the second kind. Setting the mean to one gives

$$
p=\lambda,\qquad
a=\bar\alpha\,\frac{K_{p+1}(\bar\alpha)}{K_p(\bar\alpha)},\qquad
b=\bar\alpha^2/a.
$$

Conversely, for a normix model with finite $m=E[Y]$, use $Y/m$ as the mixer.
Its parameters are $(p,ma,b/m)$, and the normal block becomes $(\mu,m\gamma,m\Sigma)$.
For ghyp's alpha-bar constructor, pass $\sqrt{m\Sigma}$ as univariate `sigma`
or $m\Sigma$ as multivariate `sigma`. Merely setting `alpha.bar=sqrt(a*b)`
with the old normal block can change the density.

**Alpha/delta.** `ghyp.ad`, `NIG.ad`, `VG.ad`, `student.t.ad` and `hyp.ad`
use a positive definite dispersion $\Delta$ with determinant one.
In one dimension $\Delta=1$. The normix parameters are

$$
p=\lambda,\quad b=\delta^2,\quad a=\alpha^2-\beta^\top\Delta\beta,
\quad \Sigma=\Delta,\quad \gamma=\Delta\beta.
$$

The interior GH law requires $a,b>0$. VG has $\delta=0$ and Student has
$\alpha^2=\beta^\top\Delta\beta$. For the reverse conversion, put $c=\det(\Sigma)^{1/d}$. Rescaling the mixer to
$cY$ gives $\Delta=\Sigma/c$, so
$\beta=\Sigma^{-1}\gamma$, $\delta=\sqrt{bc}$ and
$\alpha=\sqrt{a/c+\beta^\top\Delta\beta}$. The location stays $\mu$.

| ghyp special case | Mixing parameters in normix |
|---|---|
| `NIG(chi=..., psi=...)` or `NIG(alpha.bar=z)` | $p=-1/2$. Pass `mu_ig` $=\sqrt{b/a}$ and `lam` $=b$ to the NIG class. For $z>0$, $a=b=z$. |
| `VG(lambda=..., psi=...)` | $p=\lambda>0$, $b=0$. Pass `alpha` $=p$, `beta` $=\psi/2$ (Gamma rate). The default $\psi=2\lambda$ gives $E[Y]=1$. |
| `student.t(nu=..., chi=...)` | $p=-\nu/2<0$, $a=0$. Pass `alpha` $=\nu/2$, `beta` $=\chi/2$ (inverse-gamma scale). Set $\gamma=0$ for the symmetric Student law. |
| `hyp` or `hyp.ad` | Use GH with $p=(d+1)/2$, hence $p=1$ in one dimension. |

VG and Student correspond to $\bar\alpha=0$. For Student, ghyp's default
$\chi=\nu-2$ requires $\nu>2$ and gives $E[Y]=1$. To obtain a standard
univariate Student law for any $\nu>0$, use `student.t(nu=nu, chi=nu, sigma=1)`
with zero location and skew.

## Fits to Swiss stock returns

The sample contains all 1,769 daily observations in ghyp's `smi.stocks`.
The one-dimensional fits use Novartis. The three-dimensional fits use Novartis,
Credit Suisse and Nestlé in that order. Both packages fit $100$ times the
shipped returns, so each log-likelihood below is a **sum in percentage-return units**.

| Model | Fit by | Total from `dghyp` | Total from `log_prob` | Fit time, seconds (normix cold / warm) |
|---|---|---:|---:|---:|
| NIG, $d=1$ | ghyp | −2866.411504 | −2866.411504 | 0.094 |
| | normix | −2866.412916 | −2866.412916 | 2.750 / 1.636 |
| GH, $d=1$ | ghyp | −2865.906934 | −2865.906934 | 0.175 |
| | normix | −2865.908360 | −2865.908360 | 4.392 / 1.625 |
| NIG, $d=3$ | ghyp | −8867.165970 | −8867.165970 | 0.314 |
| | normix | −8867.166093 | −8867.166093 | 2.822 / 1.747 |
| GH, $d=3$ | ghyp | −8866.029290 | −8866.029290 | 0.358 |
| | normix | −8866.030190 | −8866.030190 | 4.572 / 1.704 |

Both fits started at the sample mean and covariance, zero skew and
$\bar\alpha=1$. GH started at $p=1$. The timings cover one CPU run on an
eight-core Intel Xeon, with R 4.5.0, ghyp 1.6.5, Python 3.12.15,
normix 0.5.0 and JAX 0.9.1 in float64. The normix times cover the first
synchronized `fit` after clearing compilation caches and an immediate repeat
from the same start. normix ran EM as a compiled JAX scan with 300 slots
that freezes the model once it meets tolerance.

To compare parameters, the table fixes $E[Y]=1$ for both fits. The last three
columns give the largest absolute difference over entries of each parameter.
The {download}`full results <../../benchmarks/ghyp_comparison/results.json>` include both dispersion matrices.

| Model | ghyp $(p,a,b)$ | normix $(p,a,b)$ | $\max\lvert\Delta\mu\rvert$ | $\max\lvert\Delta\gamma\rvert$ | $\max\lvert\Delta\Sigma\rvert$ |
|---|---|---|---:|---:|---:|
| NIG, $d=1$ | (−0.5, 0.68492, 0.68492) | (−0.5, 0.69030, 0.69030) | 0.000170 | 0.000139 | 0.002614 |
| GH, $d=1$ | (−0.95669, 0.36862, 0.95584) | (−0.93082, 0.38303, 0.93708) | 0.000300 | 0.000578 | 0.000949 |
| NIG, $d=3$ | (−0.5, 0.63481, 0.63481) | (−0.5, 0.63503, 0.63503) | 0.000108 | 0.000192 | 0.002095 |
| GH, $d=3$ | (−0.84401, 0.38753, 0.81947) | (−0.83241, 0.39329, 0.81054) | 0.000109 | 0.000040 | 0.003808 |

All eight fits reported convergence. The univariate ghyp fits used Nelder–Mead.
In three dimensions, ghyp stopped MCECM on the change in total log-likelihood.
The normix fits stopped on an extrapolated remaining gain of $10^{-6}$ nats per observation.

Repeating from the same starts at $10^{-9}$ increased the four normix totals by
0.00074 to 0.00153. This was enough to exceed the corresponding ghyp totals
by 0.000007 to 0.00062. At identical fitted parameters, the largest discrepancy
between the two evaluators was about $1.3\times10^{-11}$ in the total.

## Reproduce the comparison

The density fixture uses five scalar points and their 25-point Cartesian grid
in two dimensions. Each model has nonzero skew, and the bivariate coordinates are correlated.
The entries are maximum absolute log-density differences over all grid points
and all three parametrizations.

| Dimension | GH | NIG | VG | Student | Hyperbolic |
|---|---:|---:|---:|---:|---:|
| 1 | 1.78e−15 | 6.66e−15 | 7.55e−15 | 1.29e−14 | 1.33e−15 |
| 2 | 2.66e−15 | 7.99e−15 | 8.88e−15 | 1.24e−14 | 3.55e−15 |

Run these commands from the repository root with ghyp installed in R.

```bash
export R_LIBS_USER=~/Rlib  # if ghyp is installed here
Rscript benchmarks/ghyp_comparison/generate_fixture.R
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 uv run python benchmarks/ghyp_comparison/compare.py
uv run pytest tests/test_ghyp_conversion.py -q
```

The Python benchmark calls R to fit and cross-score the models. The test reads
the saved fixture and runs without R. For a conversion to SciPy, see {doc}`scipy_conversion`.
