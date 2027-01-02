# Mixture CDF quadrature

`normix/mixtures/_cdf_quadrature.py` holds an internal JAX kernel for the CDF and
quantiles of a scalar normal variance–mean mixture. The public `cdf` and `ppf`
of univariate GH, NIG, VG and NInvG still use `QuantileTable`.

## Problem

`build_pinv_table` ends its grid where the density falls to $10^{-14}$ of its
value at the anchor, then renormalizes. For a power-law tail with index $k$,
the omitted mass is about $x_c f(x_c)/k$, so the relative error of the CDF near
probability $q$ grows as $q$ falls. Two further faults affect the same table.
The anchor $E[X]$ lies far from the body when a skewed law has a large mean.
The skewed density also loses precision far in the heavy tail, which can push
the grid search to $|x|\approx10^{154}$.

## Method

For $X\mid Y\sim N(\mu+\gamma Y,\sigma^2Y)$ and $Y\sim\mathrm{GIG}(p,a,b)$, let
$d=(x-\mu)/\sigma$, $g=\gamma/\sigma$ and $u=\log Y$. Then

$$
F(x)=\int_{-\infty}^{\infty}\Phi(z(u))\,f(u)\,du,\qquad
z(u)=d\,e^{-u/2}-g\,e^{u/2},\qquad
\log f(u)=pu-\tfrac a2e^u-\tfrac b2e^{-u}-\log Z.
$$

`_MixtureQuadrature.build` evaluates $\log Z$ and the moments of $Y$ once with
`GIG._log_partition_and_grad`. The upper tail uses the same integral with
$(d,g)$ replaced by $(-d,-g)$.

### Panels

Each query chooses 31 panels with 14 Gauss–Legendre nodes each.

1. The envelope $\log f(u)-\min(z(u),0)^2/2$ approximates the log integrand.
   Its peak is the highest of three candidates: the zero of $z$, the mode of
   $f$, and the mode of the envelope.
2. A fixed fan of 24 probes per side and two secant steps locate the distances
   at which the envelope has dropped by 0.7, 3, 8, 18 and 36. The last drop
   ends the window.
3. Further edges sit at the roots of $z(u)\in\{0,\pm0.3,\pm1.5,\pm3.5,\pm7\}$
   and where $(a/2)Y$ or $b/(2Y)$ equals 0.003, 0.1, 1.5 or 20. When $d=0$ or
   $g=0$, nine geometric levels in $[0.003,9]$ follow the slow decay of $z$.
4. Edges outside the window collapse onto it. The four widest panels are halved.

### Power-law remainder

On an exact face the mass beyond the open edge comes from the incomplete gamma
series. Let $w\ge0$ be the outward distance from the edge and $s=|p|$.

- If the score decays outward ($g=0$ on the inverse-gamma face, $d=0$ on the
  gamma face), the average $s\int_0^\infty e^{-sw}\Phi(c\,e^{-w/2})\,dw$ has a
  closed form in the incomplete gamma function.
- Otherwise the remainder is the full mass or zero, according to the sign of
  the growing term.

### Quantiles

`ppf` solves $\log T(d)=\log q$ on the smaller tail. The coordinate is
$d=h\sinh t$, with $h$ set by a low value of $Y$. On the gamma face with
$p<1$ the density has a cusp at $d=0$, so the solver first picks the side and
then searches in $|d|=e^t$. Newton steps use the density from the same nodes.
A step outside the bracket falls back to interpolation or bisection.
The result is NaN when the residual exceeds `MIXTURE_PPF_ACCEPT`, for example
when the quantile is not representable. Endpoints return $\pm\infty$.

## Derivatives

Only first derivatives are supported. The kernel evaluates them on the fixed
nodes and attaches each as a zero-valued linear term built on `GIG._scale`.
This keeps both autodiff modes and needs no `custom_jvp`. Higher derivatives
carry no meaning.

$$
\partial_d F=E\!\left[\varphi(z)/\sqrt Y\right],\quad
\partial_g F=-E\!\left[\varphi(z)\sqrt Y\right],\quad
\partial_\theta F=\operatorname{Cov}(\mathbf 1\{X\le x\},\ \partial_\theta\log f).
$$

- When $2\sqrt{dg}>10^3$, Gauss–Hermite nodes in $z$ replace the panels for the
  two density terms.
- In the interior, six coarse panels per side extend the window to cover the
  first tilted moment. On a face the remainder supplies that moment.
- Quantile derivatives are $\partial_\theta Q=-\partial_\theta F/\partial_x F$.

Divergent derivatives on exact faces ([BC7, BC8](../design/exponential_family.md#autodiff-at-distribution-boundaries-bc7)):

| Derivative | Condition | Value |
|---|---|---|
| $\partial_g F$ | $a=g=0$, $|p|\le1/2$ | $-\infty$ |
| $\partial_d F$ | $b=0$, $d=0$, $p\le1/2$ | $+\infty$ |
| $\partial_a F$ | $a=0$, $|p|\le1$ | $-\operatorname{sign}(L-F)\cdot\infty$ |
| $\partial_b F$ | $b=0$, $p\le1$ | $-\operatorname{sign}(L-F)\cdot\infty$ |

Here $L$ is the limit of $\Phi(z)$ on the open side. At the median of a
symmetric law $L=F$ and the inward derivative is zero. If both the numerator
and the denominator of a quantile derivative diverge, the result is NaN.

## Alternatives not selected

- A fixed scenario rule from `GIG.quadrature` misses narrow transitions and
  far tails. See [quadrature scenarios](../../docs/design/quadrature_scenarios.md).
- Differentiating through the weights with frozen nodes gives the same first
  derivatives in the interior. It needs separate handling for divergent face
  derivatives and for unresolved transitions.
- A `custom_jvp` would let XLA skip the derivative terms when no gradient is
  requested. Removing those terms cut batched `cdf` time from 35 µs to 21 µs
  per point. Adding a `custom_jvp` requires external
  review, so this version keeps ordinary operations.
- Leading tail asymptotics converge too slowly to replace the integral.

## Results

Run `uv run python benchmarks/bench_mixture_cdf.py --models GH,NIG,VG,NInvG`.
`scripts/gen_mixture_cdf_reference.py` regenerates the frozen references.
Figures below come from a 4-core x86 CPU with JAX 0.9.1 on 2027-01-02.

Relative errors on a stress set of 375 parameter choices, each at five
probabilities in $[10^{-10},0.3]$. The set includes $|p|=0.05$, $a=10^{-100}$
and $|g|=1000$.

| Quantity | `QuantileTable` median | `QuantileTable` share above 1% | Kernel median | Kernel max |
|---|---:|---:|---:|---:|
| `cdf` | $5.8\times10^{-5}$ | 25% | $8.0\times10^{-15}$ | $3.0\times10^{-12}$ |
| `ppf` | $6.6\times10^{-6}$ | 23% | $1.8\times10^{-15}$ | $5.0\times10^{-12}$ |

On 897 random points with $q\ge10^{-12}$ the largest `cdf` error was
$3.9\times10^{-13}$. First derivatives on 48 points agreed with an independent
integral to $2.4\times10^{-11}$.

Warm run time, median over four models. Building the table takes 14 ms and
preparing the kernel takes 0.11 ms.

| Points | Table `cdf` | Kernel `cdf` | Table `ppf` | Kernel `ppf` |
|---:|---:|---:|---:|---:|
| 1, including build | 14 ms | 0.29 ms | 14 ms | 0.83 ms |
| 1 | 10 µs | 0.25 ms | 10 µs | 0.82 ms |
| 10 | 12 µs | 0.67 ms | 12 µs | 3.0 ms |
| 100 | 21 µs | 3.7 ms | 31 µs | 19 ms |
| 1000 | 38 µs | 35 ms | 37 µs | 150 ms |
| 10000 | 0.23 ms | 350 ms | 0.23 ms | 1.4 s |

Compilation of a fused single call takes about 2.3 s for the table, 3.4 s for
the kernel `cdf` and 6.1 s for the kernel `ppf`.

## Limits

- The accuracy figures are empirical. The layout has no a priori error bound.
- `cdf` and `sf` integrate their own tail. For the larger tail the error is
  absolute. It stayed below $10^{-10}$ on tested faces with $|p|\ge0.02$.
- On interior laws with $|p|\le0.01$ and $a$ down to $10^{-150}$, the largest
  error was $5.5\times10^{-10}$.
- The quantile solver stops near $|d|=4\times10^{307}$. For $t_{0.012}$ at
  $d=-9.7\times10^{306}$ the envelope overflows and the `cdf` error is
  $3.6\times10^{-5}$.
- Derivatives of `logcdf` lose accuracy when $|\log F|$ is very large. In one
  NIG case the error in $\partial_x\log F$ was $2\times10^{-5}$ at
  $\log F\approx-1.6\times10^{12}$.
- Measurements cover CPU only.

## References

- Choi, Du and Song (2021), [arXiv:1810.01116](https://arxiv.org/abs/1810.01116).
- Navas-Palencia (2025), [arXiv:2502.16015](https://arxiv.org/abs/2502.16015).
- Fischer, Gaunt and Sarantsev, [arXiv:2303.05615](https://arxiv.org/abs/2303.05615).
