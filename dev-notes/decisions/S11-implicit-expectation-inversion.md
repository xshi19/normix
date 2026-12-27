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
superseded-by: ["S14"]
---

# S11 — Implicit expectation inversion

## Context and Problem Statement

Reverse differentiation through an expectation solve encounters optimizer loops and seed selection. Which equation should supply the derivative?

On 2026-12-26 the owner approved [S14](S14-gig-projection-derivatives.md), which supersedes the blanket NaN rule for stable active GIG bounds. The remaining clauses still apply.

## Considered Options

* Differentiate the stationarity equation after stopping the primal solve.
* Differentiate the optimizer history.

## Decision Outcome

Chosen option: JAX numerical constructors solve $H(\theta)d\theta=d\eta$ in the interior with diagonally equilibrated Cholesky after stopping the primal solve. Failed or numerically singular inversions have NaN derivatives. [S14](S14-gig-projection-derivatives.md) replaces the active-bound NaN rule for stable GIG projections. Gamma's shape projection follows the inverse. GIG cold starts use traceable seeds. CPU remains eager-only.

## Evidence and Later History

Optimizer loops and Python CPU seeds blocked reverse AD. Differentiating stationarity avoids optimizer-history derivatives and damping bias; equilibration preserves changes of units. No pseudoinverse is claimed for redundant coordinates. [Derivation and evidence](../archive/investigations/2026-09-05/numerics-followup.md#94-implicit-expectation-inversion). The JAX GIG solve jaxpr must contain no host-callback primitives. `tests/test_no_host_callbacks.py` enforces that ([PR #149](https://github.com/xshi19/normix/pull/149), `b90c2c5`; [`solvers_and_bessel.md`](../design/solvers_and_bessel.md#s9-backend-decisions) § 4.1).
