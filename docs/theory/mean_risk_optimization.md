# Mean-Risk Optimization for Normal Mixture Distributions

This section develops the mean-risk portfolio optimization framework for
normal mixture distributions. The key insight is that the normal mixture
structure {eq}`gh-def` enables a dimension reduction from $d$ assets
to a two-dimensional problem.

## Coherent Risk Measures

**Definition.** Let $(\Omega, \mathcal{F}, \mathbb{P})$ be a
probability space and $\mathcal{L}(\Omega, \mathcal{F})$ the set of
real-valued random variables. A **coherent risk measure** is a function
$\rho : \mathcal{L} \to \mathbb{R}$ satisfying {ref}`Artzner1999 <artzner1999>`:

1. *Monotonicity:* If $X \leq Y$, then $\rho(X) \geq \rho(Y)$.
2. *Translation invariance:* $\rho(X + c) = \rho(X) - c$ for all $c \in \mathbb{R}$.
3. *Positive homogeneity:* $\rho(\lambda X) = \lambda \rho(X)$ for all $\lambda \geq 0$.
4. *Subadditivity:* $\rho(X + Y) \leq \rho(X) + \rho(Y)$.

**Definition.** For a continuous random variable $X$ and
$\alpha \in (0, 1)$:

```{math}
\operatorname{VaR}_\alpha(X) &:= -\inf\{x \in \mathbb{R} :
\mathbb{P}(X \leq x) > \alpha\}, \\
\operatorname{CVaR}_\alpha(X) &:= -E[X \mid X \leq
-\operatorname{VaR}_\alpha(X)].
```

VaR is widely used but is **not** coherent (it lacks subadditivity). CVaR
is coherent ({ref}`RockafellarUryasev2000 <rockafellaruryasev2000>`).

## Risk Monotonicity for Normal Mixtures

Recall that a normal mixture random vector can be written as:

```{math}
:label: nm-def

X \stackrel{d}{=} \mu + \gamma Y + \sqrt{Y} Z,
```

where $\mu, \gamma \in \mathbb{R}^d$, $Y \geq 0$ is a univariate
random variable, and $Z \sim N(0, \Sigma)$ is independent of $Y$.

Consider the univariate case $d = 1$ with $Z \sim N(0, \sigma^2)$,
$\sigma > 0$.

**Theorem 1.** Let $\rho$ be a law-invariant coherent risk measure, so
that $\rho$ depends only on the distribution, and let $Y$ be independent
of $Z$. If $X$ follows {eq}`nm-def`, then:

1. $\mu \mapsto \rho(X)$ is decreasing.
2. $\gamma \mapsto \rho(X)$ is non-increasing.
3. $\sigma \mapsto \rho(X)$ is non-decreasing on $\mathbb{R}^+$.

*Proof.*

(i) By translation invariance:
$\rho(X) = \rho(\gamma Y + \sqrt{Y} \sigma Z) - \mu$, which is
decreasing in $\mu$.

(ii) For any $\Delta\gamma \geq 0$:

```{math}
\rho((\gamma + \Delta\gamma) Y + \sqrt{Y} \sigma Z)
&\leq \rho(\gamma Y + \sqrt{Y} \sigma Z)
+ \rho(\Delta\gamma \, Y) \\
&\leq \rho(\gamma Y + \sqrt{Y} \sigma Z),
```

since $\rho(\Delta\gamma \, Y) \leq \rho(0) = 0$ by monotonicity
($\Delta\gamma \, Y \geq 0$).

(iii) The map $\sigma \mapsto \rho(\gamma Y + \sigma \sqrt{Y} Z)$ is
convex:

```{math}
\rho(\gamma Y + (a \sigma_1 + (1-a) \sigma_2) \sqrt{Y} Z)
\leq a \, \rho(\gamma Y + \sigma_1 \sqrt{Y} Z)
+ (1-a) \, \rho(\gamma Y + \sigma_2 \sqrt{Y} Z),
```

and symmetric about zero (since
$\gamma Y + \sigma \sqrt{Y} Z \stackrel{d}{=}
\gamma Y - \sigma \sqrt{Y} Z$). A convex symmetric function is
non-decreasing on $\mathbb{R}^+$. $\square$

Intuitively, {eq}`nm-def` can be viewed as a portfolio with a risk-free
component $\mu$, a non-negative-return asset with weight $\gamma$,
and a risky asset with weight $\sigma$. Any coherent risk measure
prefers large $\mu$ and $\gamma$ and small $\sigma$.

## Portfolio Return as Normal Mixture

In the $d$-dimensional case, a portfolio with weight
$w \in \mathbb{R}^d$ ($w^\top \mathbf{e} = 1$) has return:

```{math}
:label: nm-portfolio

w^\top X \stackrel{d}{=} w^\top \mu
+ w^\top \gamma \, Y + \sqrt{w^\top \Sigma w \, Y} \, Z,
```

where $Z \sim N(0, 1)$. When $E[Y] < \infty$, the expected return is

```{math}
E[w^\top X] = w^\top \mu + w^\top \gamma \, E[Y].
```

When $w^\top \gamma = 0$ and $E[\sqrt{Y}] < \infty$, the expected return
is $w^\top \mu$.

## Mean-Risk Optimization

The generalized mean-risk optimization problem is:

```{math}
:label: mean-risk-opt

\min_w \; \rho(w^\top X) \quad
\text{s.t.} \quad w^\top \mathbf{e} = 1, \quad
E[w^\top X] \geq m,
```

where $m \in \mathbb{R}$.

## Dimension Reduction via the Efficient Surface

**Proposition.** The solution of {eq}`mean-risk-opt` is:

```{math}
w^* = \Sigma^{-1} [\mu \; \gamma \; \mathbf{e}] \, A^{-1}
[\tilde{\mu}^* \; \tilde{\gamma}^* \; 1]^\top,
```

where $\tilde{\mu}^*, \tilde{\gamma}^* \in \mathbb{R}$ solve the
two-dimensional problem:

```{math}
\min_{\tilde{\mu}, \tilde{\gamma}} \;
\rho\!\left(\tilde{\mu} + \tilde{\gamma} \, Y
+ \sqrt{g(\tilde{\mu}, \tilde{\gamma}) \, Y} \, Z\right)
\quad \text{s.t.} \quad
\tilde{\mu} + \tilde{\gamma} \, E[Y] \geq m,
```

with

```{math}
g(\tilde{\mu}, \tilde{\gamma}) = [\tilde{\mu}, \tilde{\gamma}, 1] \,
A^{-1} [\tilde{\mu}, \tilde{\gamma}, 1]^\top, \qquad
A = [\mu \; \gamma \; \mathbf{e}]^\top \Sigma^{-1}
[\mu \; \gamma \; \mathbf{e}].
```

*Proof.* Define $w^*(\tilde{\mu}, \tilde{\gamma})$ as the solution of:

```{math}
:label: constrained-opt

w^*(\tilde{\mu}, \tilde{\gamma}) := \arg\min_w \rho(w^\top X)
\quad \text{s.t.} \quad w^\top \mathbf{e} = 1, \;
w^\top \mu = \tilde{\mu}, \; w^\top \gamma = \tilde{\gamma}.
```

Then {eq}`mean-risk-opt` is equivalent to optimizing over
$(\tilde{\mu}, \tilde{\gamma})$ with constraint
$\tilde{\mu} + \tilde{\gamma} E[Y] \geq m$.

By Theorem 1 and {eq}`nm-portfolio`, when $w^\top \mu$ and
$w^\top \gamma$ are fixed, $\rho(w^\top X)$ is non-decreasing
in $w^\top \Sigma w$. Therefore {eq}`constrained-opt` reduces to:

```{math}
w^*(\tilde{\mu}, \tilde{\gamma}) = \arg\min_w w^\top \Sigma w
```

with the same constraints. By Lagrange multipliers:

```{math}
w^*(\tilde{\mu}, \tilde{\gamma}) = \Sigma^{-1}
[\mu \; \gamma \; \mathbf{e}] \, A^{-1}
[\tilde{\mu} \; \tilde{\gamma} \; 1]^\top.
```

Substituting into {eq}`nm-portfolio` completes the proof. $\square$

This reduces the $d$-dimensional problem to a two-dimensional one in
$(\tilde{\mu}, \tilde{\gamma})$. The surface
$(\tilde{\mu}, \tilde{\gamma}) \mapsto \rho$ is the **efficient surface**,
generalizing the classical efficient frontier.

**Remark.** The identity
$E[w^\top X] = \tilde{\mu} + \tilde{\gamma}\, E[Y]$
is used when $E[Y] < \infty$.
When $\tilde{\gamma} = 0$ and $E[\sqrt{Y}] < \infty$, the identity is
$E[w^\top X] = \tilde{\mu}$.
In these cases the exact-return value is

```{math}
R_{\mathrm{eq}}(m)
:= \min\{\rho(w^\top X) : w^\top \mathbf{e} = 1,\;
E[w^\top X] = m\}.
```

A convex combination of two budget-feasible portfolios has the
interpolated expected return, and coherence makes $\rho$ convex, so
$R_{\mathrm{eq}}$ is convex.
It attains its minimum at a global minimum-risk return $m^*$.
Any portfolio feasible for {eq}`mean-risk-opt` has some exact return
at least $m$, so the optimal value is

```{math}
R_{\geq}(m) := R_{\mathrm{eq}}(\max(m, m^*)).
```

For $m \geq m^*$, $R_{\geq}(m) = R_{\mathrm{eq}}(m)$.
For $m < m^*$ the exact-return portfolio is mean-risk dominated: the
portfolio of return $m^*$ has higher expected return and no greater risk.
Only the branch $m \geq m^*$ is the **efficient frontier**.
The full curve, both branches, is the **minimum-risk curve**; in the
return–risk plane it is the sideways parabola.
The return $m^*$ minimizes $R_{\mathrm{eq}}$, not dispersion, and need
not be the mean of the minimum-dispersion portfolio.

## Degenerate cases

Let $M = [\mu \; \gamma \; \mathbf{e}]$ and $r = \operatorname{rank}(M)$.
The third column of $M$ is $\mathbf{e} \neq 0$, so $r \ge 1$. Also
$r \le \min(d, 3)$. A reduced target $(\tilde{\mu}, \tilde{\gamma})$ is
attainable when $(\tilde{\mu}, \tilde{\gamma}, 1)^\top$ lies in the row
space of $M$. The attainable set

```{math}
\mathcal{S}
= \bigl\{(\tilde{\mu}, \tilde{\gamma}) :
(\tilde{\mu}, \tilde{\gamma}, 1)^\top \in \operatorname{range}(M^\top)\bigr\}
```

is an affine subspace of $\mathbb{R}^2$ of dimension $r - 1$.
If $d < 3$, then $r \le d$, and the dimension of $\mathcal{S}$ drops
accordingly.

If $r = 3$, then $\mathcal{S} = \mathbb{R}^2$. The efficient surface is
the two-dimensional object of the proposition above.

If $r = 2$, then $\mathcal{S}$ is a line. For example, $\gamma = 0$
while $\mu$ is not parallel to $\mathbf{e}$. Another example is
$\mu = 0$ or $\mu \parallel \mathbf{e}$, while $\gamma$ is not parallel
to $\mathbf{e}$. The efficient surface is this line. The return
constraint $\tilde{\mu} + \tilde{\gamma}\, E[Y] = m$ meets the line in
one point, unless the return is constant along $\mathcal{S}$. A
constant return either holds at every point of $\mathcal{S}$ or at no
point of $\mathcal{S}$. In the latter case the constraint is infeasible.

If $r = 1$, then both $\mu$ and $\gamma$ are parallel to $\mathbf{e}$.
Either vector may be the zero vector, and $d = 1$ is included. The set
$\mathcal{S}$ is a single point, and the only minimum-dispersion
portfolio is

```{math}
w = \Sigma^{-1} \mathbf{e} \,/\, (\mathbf{e}^\top \Sigma^{-1} \mathbf{e}).
```

On $\mathcal{S}$ the proposition holds with the pseudoinverse $A^{+}$
in place of $A^{-1}$:

```{math}
w^*(\tilde{\mu}, \tilde{\gamma})
= \Sigma^{-1} M \, A^{+} \, [\tilde{\mu} \; \tilde{\gamma} \; 1]^\top,
\qquad
g(\tilde{\mu}, \tilde{\gamma})
= [\tilde{\mu} \; \tilde{\gamma} \; 1] \, A^{+} \,
[\tilde{\mu} \; \tilde{\gamma} \; 1]^\top.
```

A target $(\tilde{\mu}, \tilde{\gamma}) \notin \mathcal{S}$ is not the
reduced coordinate of any portfolio, so the efficient surface is not
defined there.

## Worst-Case Risk Measures

**Definition.** Let $\mathcal{P}$ be a set of probability distributions.
The **worst-case** coherent risk measure is:

```{math}
\rho^*(w) := \sup_{f \in \mathcal{P}} \rho(w^\top X).
```

For the **box uncertainty set** of normal mixture models:

```{math}
\mathcal{P} = \{f_X(\cdot | \mu, \gamma, \Sigma) :
\underline{\mu} \preceq \mu \preceq \overline{\mu}, \;
\underline{\gamma} \preceq \gamma \preceq \overline{\gamma}, \;
\underline{\Sigma} \preceq \Sigma \preceq \overline{\Sigma}, \;
f_Y \text{ fixed}\},
```

where $\preceq$ denotes element-wise inequality, the following holds:

**Proposition.** For any $w \in \mathbb{R}^d_+$:

```{math}
\rho^*(w) = \rho\!\left(w^\top \underline{\mu}
+ w^\top \underline{\gamma} \, Y
+ \sqrt{w^\top \overline{\Sigma} w \, Y} \, Z\right).
```

This follows directly from Theorem 1: the worst case uses the smallest
$\mu$, smallest $\gamma$, and largest $\Sigma$.
