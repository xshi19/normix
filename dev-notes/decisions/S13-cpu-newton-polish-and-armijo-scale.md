---
id: "S13"
section: "Solvers and Bessel"
order: 13
title: "CPU Newton polish and Armijo scale"
status: accepted
recorded: "2026-12-21"
decided: "2026-12-21"
authority: "Xiang Shi (owner), 2026-12-21, session-reported, no durable source"
reopen-when: "A feasible solve still stalls under cancellation or the rounding allowance admits a material increase."
supersedes: ["S10"]
superseded-by: []
---

# S13 — CPU Newton polish and Armijo scale

## Context and Problem Statement

Near a root, distinct residuals can give the same float64 objective. Cancellation in $f_0=f(\theta)-\theta\cdot\eta$ can also hide the scale of the rounding error.

## Considered Options

* Require strict objective decrease. This can reject a step that reaches the root.
* Keep [S10](S10-bessel-derivative-oracle.md)'s objective-only scale. It misses rounding in the terms before subtraction.
* Check residual improvement on CPU and account for cancellation on both backends.

## Decision Outcome

Chosen option: After `trust-exact` status 2, allow one guarded interior Newton step in natural coordinates. Use $8\varepsilon\max(\lvert f_0\rvert,\sum_i\lvert\theta_i\eta_i\rvert,1)$ for the CPU objective allowance and JAX Armijo tolerance. This replaces only S10's Armijo allowance.

### Consequences

* Spend one remaining step only on acceptance. Require a finite candidate beyond `KKT_NEAR_GAP` from all bounds, with free residual above `tol` and at most `BREGMAN_INVERT_ATOL`.
* Solve with a symmetric positive definite Hessian. Keep the [S12](S12-solver-stop-and-cpu-bounds.md) result unless a finite, feasible trial reduces the natural residual within the objective allowance.
* An eligible CPU solve costs an extra Hessian evaluation, even on rejection.

## Evidence and Later History

The [quadratic regressions](../../tests/test_solvers.py) cover equal rounded objectives and a full Newton step rejected under cancellation. See the [solver design](../../docs/design/solvers_and_bessel.md).
