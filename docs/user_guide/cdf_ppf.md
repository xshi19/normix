# CDF and PPF accuracy

Gamma and inverse-gamma quantiles use the analytical distribution function.
Inverse-Gaussian and interior GIG quantiles use a trapezoidal PINV table
({ref}`HormannLeydold2011 <hormannleydold2011>`).
At an exact GIG boundary, `cdf` and `ppf` use the Gamma or inverse-gamma law.
Both methods support JIT compilation.

## Tolerances

The tests compare values against SciPy and check the GIG round trip separately.

| Family | Method | Tolerance |
|---|---|---|
| Gamma, inverse-gamma | analytical | `rtol` $10^{-6}$, `atol` $10^{-8}$ |
| Inverse-Gaussian PPF, interior GIG | PINV | `rtol` $10^{-3}$, `atol` $10^{-4}$ |
| GIG round trip `cdf(ppf(q))` | same table | `rtol` $10^{-4}$, `atol` $10^{-5}$ |
| GIG at a zero rate | Gamma or inverse-gamma limit | `rtol` $10^{-8}$ |

## Interior interpolation

The inverse-Gaussian quantile grid has 4,000 points. The interior GIG grid has 131,072.
Bisection locates the tails where the kernel falls to $10^{-14}$ of its value at the grid anchor.
Left of the grid, the interpolated CDF returns 0. Right of the grid, it returns 1.
The PPF interpolates on the stored quantile nodes.

Call `quantile_table()` once when many quantiles share the parameters.
For GIG this requires $a,b>0$.

Between knots, the derivative in the argument is the slope of the interpolant.
A parameter derivative includes the dependence of the grid on the parameters.
These derivatives describe the numerical approximation. Slopes can change at a knot.

## GIG at a zero rate

Let $F$, $f$ and $Q$ denote the CDF, density and quantile function on the face.
Take $0<x<\infty$ and $0<q<1$ with a representable positive quantile.
Along the face, first derivatives follow the corresponding Gamma or inverse-gamma law.
An inward derivative increases the zero rate while holding the other parameters fixed.

For $h=|p|>1$, put $d=1/[2(h-1)]$.

| Face | Inward rate $c$ | $\partial_c F(x)$ | $\partial_c Q(q)$ |
|---|---|---|---|
| Gamma, $p>0$, $b=0$ | $b$ | $-d f(x)$ | $d$ |
| Inverse-gamma, $p<0$, $a=0$ | $a$ | $d x^2 f(x)$ | $-d Q(q)^2$ |

To see why, set $Y=X$ on the Gamma face and $Y=1/X$ on the inverse-gamma face.
Increasing $c$ multiplies the density by $\exp[-c/(2Y)]$ before normalization.
Differentiating that ratio gives

$$
\partial_c F(x)=-\tfrac12\operatorname{Cov}(\mathbf{1}_{X\le x},Y^{-1}),
\qquad
\partial_c Q(q)=-\frac{\partial_c F(Q(q))}{f(Q(q))}.
$$

For $0<h\le1$ the inward slopes diverge with the signs in the table.
For $1<h\le2$ the slopes are finite and the second inward derivatives diverge with opposite signs.
For $h>2$ the second inward derivatives are finite because $E[Y^{-2}]$ exists.
Differentiating the same ratio twice gives

$$
\partial_c^2 F(x)
= \tfrac14\operatorname{Cov}(\mathbf{1}_{X\le x},Y^{-2})
  + E[Y^{-1}]\,\partial_c F(x).
$$

Differentiating $F(Q(q))=q$ twice gives the quantile curvature.
At fixed $x\le0$ or $x=+\infty$, the CDF is constant in the parameters.

The boundary methods evaluate the probability or quantile before computing derivatives.
For example, the CDF and its inward slope can both round to zero while the inward curvature remains finite and nonzero.
The derivative rule combines the powers of $x$ in log space to retain that curvature.

For $h>2$, both methods support a full Hessian in $(p,a,b)$ and the argument ($x$ or $q$)
when the derivatives fit in float64.
The second derivative in $p$ uses quadrature of the Gamma density
weighted by the squared centered log score minus its variance.
The mixed partials follow from the same first derivatives in either order.

For $1<h\le2$, differentiate a finite mixed partial separately from the divergent inward curvature.
For $0<h\le1$, hold the zero rate fixed to differentiate along the face.
A dense Hessian that includes a divergent entry has no finite linearization.
