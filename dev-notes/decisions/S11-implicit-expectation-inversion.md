---
id: "S11"
section: "Solvers and Bessel"
order: 11
title: "Implicit expectation inversion"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# S11 — Implicit expectation inversion

## Context and Problem Statement

Reverse differentiation through an expectation solve encounters optimizer loops and seed selection. Which equation should supply the derivative?

## Considered Options

* Differentiate the stationarity equation after stopping the primal solve.
* Differentiate the optimizer history.

## Decision Outcome

Chosen option: JAX numerical constructors attach one `ExponentialFamily._implicit_natural_params` rule: $H(\theta)d\theta=d\eta$, using the Hessian triad after a stopped primal solve. Diagonally equilibrated Cholesky; NaN derivatives for failed, active-bound, or numerically singular solutions. Gamma's shape projection follows the inverse. GIG cold-start Newton uses traceable multi-start seeds. CPU remains eager-only.

## Evidence and Later History

Optimizer loops and Python CPU seeds blocked reverse AD. Differentiating stationarity avoids optimizer-history derivatives and damping bias; equilibration preserves changes of units. No pseudoinverse is claimed for redundant coordinates. [Derivation and evidence](../archive/investigations/2026-09-05/numerics-followup.md#94-implicit-expectation-inversion). The JAX GIG solve jaxpr must contain no host-callback primitives. `tests/test_no_host_callbacks.py` enforces that ([PR #149](https://github.com/xshi19/normix/pull/149), `b90c2c5`; [`solvers_and_bessel.md`](../design/solvers_and_bessel.md#s9-backend-decisions) § 4.1).
