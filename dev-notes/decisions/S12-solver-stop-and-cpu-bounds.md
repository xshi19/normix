---
id: "S12"
section: "Solvers and Bessel"
order: 12
title: "Solver stop and CPU bounds"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# S12 — Solver stop and CPU bounds

## Context and Problem Statement

A solve can stop at the initial point or at a bound. How should iteration counts, termination reasons and feasibility agree across execution modes?

## Considered Options

* Count actual steps, report the stopping condition and enforce CPU bounds through the appropriate solver coordinates.
* The previous CPU BFGS and trust-exact behavior dropped the bounds.

## Decision Outcome

Chosen option: `BregmanResult.num_steps` counts steps taken, as SciPy `nit` and jaxopt `iter_num` do. A one-step quadratic Newton solve reports 1. A start already inside `tol` reports 0. The outer Newton loop is `lax.while_loop` and stops on that pre-step check; the check itself is not a step. `reason` is an integer code, the same array type eager and traced: 0 `converged`, 1 `atol`, 2 `max_steps`, 3 `non_finite` (`_REASON_NAMES`). `converged` is `_inversion_converged` (traceable). `kkt_residual` is the free residual of $g_\theta$ (bound multipliers dropped). CPU BFGS and trust-exact honour box bounds by the φ map, with θ' and θ'' in closed form (exp: both equal θ; sigmoid: span·s·(1−s) and span·s·(1−s)·(1−2s); identity: 1 and 0). SciPy `gtol` applies to the φ-gradient; the KKT gate is acceptance. The trust-exact Hessian keeps $\sum_i (g_\theta)_i \theta_i''(\phi)$. CPU L-BFGS-B stays on native bounds.

## Evidence and Later History

Reporting `max_steps` on a short quadratic, and dropping `bounds` on CPU BFGS / trust-exact, made a failed or infeasible solve look successful (2026-09-05 review, items 3.3, 3.4). An eager Jacobian on every CPU callback made a warm GIG Newton several times slower. Supersedes the published "cpu bfgs: none" cell.
