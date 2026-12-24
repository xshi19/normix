# GIG Random Variate Generation

This note documents the JAX-based GIG sampling implementations in normix,
their design rationale, and benchmark results.

## Motivation

The GIG was the last normix distribution depending on `scipy.stats` for
sampling.  Replacing it with pure-JAX methods makes the entire `rvs` path
JIT-able and GPU-accelerated.

## Implemented Methods

### 1. Devroye-style TDR (`method='devroye'`)

**Location:** private helpers in `normix/distributions/generalized_inverse_gaussian.py`
(`_gig_rvs_devroye`, `_gig_tdr_setup`).

For $a,b>0$, let $z=\sqrt{a}\sqrt{b}$ and $r=\sqrt{p^2+z^2}$.
The mode of $W=\log X$ is $w_0=\log(r+p)-\log a$ for $p\ge0$
and $w_0=\log b-\log(r-p)$ otherwise. The density of $X$ has a
different mode, which is zero on the Gamma face for $0<p\le1$.

For displacement $u=w-w_0$, write $v=\operatorname{sign}(p)u$ and
$c=z/\sqrt{r+|p|}$. Since $c^2=r-|p|$, the centered log density is

$$
\psi(u)=-|p|(\operatorname{expm1}(v)-v)-2(c\sinh(u/2))^2.
$$

This form keeps the quadratic term when $z$ is large and $u$ is small.
At distance $t=|u|$, the drop is at least $r(t-1)$ and at least
$2c^2\sinh^2(t/2)$. Hence $T=\min(1+2/r,2\operatorname{asinh}(1/c))$
brackets both roots of $\psi(\pm t)=-1$. Bisection locates the tangent
points for the Devroye envelope. Concavity gives acceptance at least
$e^{-1}$. The JAX loop redraws unaccepted columns and returns NaN for
any column that exhausts the iteration budget.

`_gig_rvs_devroye` is `jax.jit` with static `n`. Without that boundary,
each eager Devroye call retraced the `lax.cond` branches. Cache reuse
needs the same `n` and the same argument signature.

**Bessel-free:** only the unnormalized log-kernel is evaluated.

### 2. Numerical Inverse CDF — PINV (`method='pinv'`)

For every $a,b>0$, `GIG.quantile_table()` passes $\psi(u)$ to
`build_pinv_table` with center zero, width $1/\sqrt r$ and observation
map $x=\exp(w_0+u)$. The trapezoidal integral is normalized by its
total, so no Bessel evaluation is needed. The table supports linear
interpolation in both directions and inverse sampling.

A small positive rate can still change the tail. The interior grid
keeps both rates and has no switch to a limiting distribution.
`GIG_PINV_NODES` controls the interpolation error. At the shape-two
limits, the 4,000-knot grid misses the $10^{-8}$ relative tolerance
in [the CDF and PPF checks](../../tests/test_cdf_ppf.py).
The 131,072-knot grid meets it and stores two arrays totaling 2 MiB.
The [boundary tests](../../tests/test_boundary_contract.py) also check
both half-orders against the inverse Gaussian CDF and its reciprocal.

All three samplers and both probability methods use the corresponding
Gamma or inverse-gamma law on an exact face. Invalid laws return NaNs.

**Generic:** the PINV infrastructure in `utils/rvs.py` accepts any univariate
log-kernel callable. `InverseGaussian.ppf` and the univariate Bessel-mixture
marginals (`UnivariateVarianceGamma`, `UnivariateNormalInverseGamma`,
`UnivariateNormalInverseGaussian`, `UnivariateGeneralizedHyperbolic`)
reuse the same `build_pinv_table` call.

### 3. SciPy baseline (`method='scipy'`)

The CPU sampler passes $z$ and $\exp((\log b-\log a)/2)$ to
`scipy.stats.geninvgauss`. Outside $[\epsilon_{64},1/\epsilon_{64}]$,
powers of $z$ or its reciprocal can overflow in the rejection setup,
and subtracting log densities of order $z$ can lose unit differences.
In that range SciPy's `RatioUniforms` samples the same centered density.
The drop at $T$ is at least two. Concavity then gives
$t\exp(\psi(\pm t)/2)\le T$ for all $t\ge0$, so the enclosing rectangle
is $[0,1]\times[-T,T]$. Both samplers target the full interior law.

## Historical benchmark results

These timings predate the centered PINV grid and the SciPy log-coordinate path.

Environment: Python 3.12, JAX 0.9.1, CUDA GPU. Warm timings (JIT cached).

### Timing (ms, median across parameter sets)

| Method | n = 100 | n = 1 000 | n = 10 000 | n = 100 000 |
|---|---|---|---|---|
| **Devroye** | 10 | 11 | 11 | 12 |
| **PINV** (setup + sample) | 3 | 3 | 3 | 4 |
| **SciPy** | 0.5 | 0.7 | 1.0 | 8 |

Tested with 6 parameter sets: (p, a, b) ∈ {(1,1,1), (0.5,2,0.5), (−0.5,1,1),
(3,0.5,2), (−2,0.5,3), (0.1,10,0.1)}.

Key observations:

- **PINV is fastest** across all sample sizes (3–4 ms total including table build).
- **Devroye** has ~10 ms constant overhead from the batched (M × n) proposal
  generation on GPU.
- **SciPy** scales linearly (CPU); competitive at small n but 2× slower than
  PINV at n = 100 000.

### Validation

All 18 parameter × method combinations pass the Kolmogorov-Smirnov test at
α = 0.01 (n = 10 000).  Sample means match analytical means to < 2 % relative
error.

Numbers above are from a one-off Devroye vs PINV vs SciPy sweep. Devroye
trend tracking is `asv_bench/benchmarks/gig.py` (`Sampling` for the jitted
kernel, `SamplingEager` for warm eager dispatch). Re-run a method
comparison from the deep-dive layer if these numbers go stale.

## Design Decisions

| Decision | Rationale |
|---|---|
| Log-transform $w = \log x$ | Strictly log-concave target for every $(p,a,b)$ with $a,b>0$. |
| $(p,z,s)$ envelope, $e^{-1}$ tangents | Curvature $\sigma=z^{-1/2}$ is the wrong width when $z\ll 1$; the $e^{-1}$ construction has acceptance $\ge e^{-1}$ uniformly. |
| `lax.while_loop` redraw | Exhausted rejection rounds are a failure, not a sample. `argmax` of an all-False mask emitted envelope draws. |
| Generic PINV in `utils/rvs.py` | The method is distribution-agnostic; only a `log_kernel` callable and a mode are needed.  Reusable for future distributions. |
| GIG Devroye lives inside `distributions/generalized_inverse_gaussian.py` | The TDR envelope is GIG-specific (relies on the particular form of $g(w)$). Co-locating with the `GIG` class keeps the implementation surface contiguous. |
| Default method = `'devroye'` | Pure JAX sampling without a quantile table. |

## References

1. Devroye, L. (2014). "Random variate generation for the generalized inverse
   Gaussian distribution." *Statistics and Computing*, 24(2):239–246.
2. Hörmann, W. and Leydold, J. (2011). "Generating generalized inverse Gaussian
   random variates by fast inversion." *Computational Statistics & Data
   Analysis*, 55(1):213–217.
3. Hörmann, W. and Leydold, J. (2014). "Generating generalized inverse Gaussian
   random variates." *Statistics and Computing*, 24(4):547–557.
