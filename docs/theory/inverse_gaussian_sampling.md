# Sampling the inverse Gaussian

For mean $\mu>0$ and shape $\lambda>0$, the inverse Gaussian density is

$$
f(x)=\sqrt{\frac{\lambda}{2\pi x^3}}
      \exp\!\left(-\frac{\lambda(x-\mu)^2}{2\mu^2 x}\right),
      \qquad x>0.
$$

To draw from $f$, take $y=\nu^2$ for $\nu\sim N(0,1)$ and set
$t=\mu y/(2\lambda)$. The two possible draws are

$$
x_1=\frac{\mu}{1+t+\sqrt{t(t+2)}}, \qquad
x_2=\frac{\mu^2}{x_1}.
$$

Choose $x_1$ if an independent uniform draw $z$ on $(0,1)$ satisfies
$z\le\mu/(\mu+x_1)$. Otherwise choose $x_2$.
This is the method of {ref}`Michael, Schucany and Haas (1976) <michaelschucanyhaas1976>`.

## Why the two roots have these probabilities

For $X$ with density $f$, the transformation
$Y=g(X)=\lambda(X-\mu)^2/(\mu^2 X)$ has the $\chi^2_1$ distribution
({ref}`Shuster (1968) <shuster1968>`). To see both the distribution and the
conditional probabilities, fix $y>0$. The equation $g(x)=y$ gives

$$
x^2-2\mu(1+t)x+\mu^2=0,\qquad
x_{1,2}=\mu\bigl(1+t\mp\sqrt{t(t+2)}\bigr).
$$

The roots satisfy $x_1<\mu<x_2$ and $x_1x_2=\mu^2$. At $y=0$ both equal
$\mu$. Each inverse branch contributes $f(x)/|g'(x)|$ to the density of $Y$.
Since $g'(x)=\lambda(x^2-\mu^2)/(\mu^2x^2)$, substitution of $g(x)=y$ gives

$$
\frac{f(x)}{|g'(x)|}
=\frac{\mu}{\mu+x}\,\frac{e^{-y/2}}{\sqrt{2\pi y}}.
$$

The weights sum to one because $\mu/(\mu+x_2)=x_1/(\mu+x_1)$. The branch
contributions therefore sum to the $\chi^2_1$ density. Dividing the first
branch's contribution by that density gives
$P(X=x_1\mid Y=y)=\mu/(\mu+x_1)$.

## Where subtraction loses the small root

The identity $(1+t)^2-t(t+2)=1$ gives the reciprocal formula for $x_1$
above. In the subtractive formula, both operands are about $t$ for large
$t$, and their difference is about $1/(2t)$. The relative condition number
of the subtraction with respect to independent relative errors in its
operands is exactly

$$
\frac{1+t+\sqrt{t(t+2)}}{1+t-\sqrt{t(t+2)}}
=\bigl(1+t+\sqrt{t(t+2)}\bigr)^2 \sim 4t^2.
$$

In binary64, a rounding error of one unit roundoff $u=2^{-53}$ in one
operand alone can contribute about $ut$ in absolute error, or $2ut^2$
relative to the difference. This error scale reaches one at
$t=(2u)^{-1/2}=2^{26}$. For the median $y=0.454936\ldots$ of $\chi^2_1$,
the corresponding $\lambda/\mu=y/(2\cdot 2^{26})$ is
$3.38954\times10^{-9}$. Actual loss depends on how the two operands round.

At $\lambda/\mu=10^{-8}$ the fraction above this scale is
$P(Y\ge 2\cdot 2^{26}\,10^{-8})=0.24665\ldots$.
In 4096 CPU draws with seed 917, 961 crossed the scale. The subtractive
sampler returned 853 zeros and 18 negative values. A draw can have
order-one relative error and still be positive.

## Evaluating the reciprocal formula

Computing $t(t+2)$ directly can overflow even when $x_1$ is representable.
Expanding a square gives
$1+t+\sqrt{t(t+2)}=(\sqrt{1+t/2}+\sqrt{t/2})^2$.
Hence, with $a=|\nu|/(2\sqrt\lambda)$,

$$
\frac{1}{\sqrt{x_1}}=a+\operatorname{hypot}(a,1/\sqrt\mu),\qquad
\sqrt{x_2}=\mu\,\frac{1}{\sqrt{x_1}}.
$$

Here $\operatorname{hypot}$ computes the Euclidean norm by scaling its
arguments. The probability is $1/[1+(\sqrt{x_1}/\sqrt\mu)^2]$, whose
denominator lies in $[1,2]$. The sampler chooses the factors of the desired
square root before multiplying and squaring. Thus a large unused $x_2$
cannot overflow.

For a fixed normal draw and a fixed root choice, suppose the basic operations
round to nearest and their significant results are in the normal binary64
range. The relative error in either root is at most $17u+O(u^2)$.
Indeed, the square root and division in each argument of the norm cost at
most $2u$ to first order. A Euclidean norm inherits the larger of its
arguments' relative error bounds. For exact arguments with magnitudes
$M\ge m$, evaluating $M\sqrt{1+(m/M)^2}$ adds at most $4u$.
The division and square cost $3u$, the addition at most another $u$,
the square root halves that bound and adds $u$, and the product adds $u$.
Positive addition of $a$ then gives a $7u$ bound for $1/\sqrt{x_1}$.
Taking its reciprocal or multiplying by $\mu$ gives $8u$. Squaring
doubles that bound and adds $u$. None of these coefficients grows with $t$.

For positive normal binary64 parameters and $|\nu|\le 10$, the two
arguments of the norm are at most $3.4\times10^{154}$, and
$1/\sqrt\mu\ge 1/\sqrt{\mathrm{maxfloat}}$. Both the sum and its reciprocal
fit in binary64 even when $t$ exceeds its range. Underflow of a squared
ratio in the norm or probability changes a sum with one by less than $u$.
The final square still requires a representable result. On a backend that
flushes subnormals to zero, the positive normal range starts at $2^{-1022}$.
