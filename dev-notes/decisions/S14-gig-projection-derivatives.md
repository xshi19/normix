---
id: "S14"
section: "Solvers and Bessel"
order: 14
title: "GIG projection derivatives and moment diagnostics"
status: accepted
recorded: "2026-12-26"
decided: "2026-12-26"
authority: "Xiang Shi (owner), 2026-12-26, session-reported, no durable source"
reopen-when: "A new constraint couples natural coordinates or callers need directional derivatives at a change of active set."
supersedes: ["S11"]
superseded-by: []
---

# S14 — GIG projection derivatives and moment diagnostics

## Context and Problem Statement

A constrained GIG optimum can leave a nonzero moment residual at a binding rate.
How should callers detect this case, and which equations should JAX differentiate?

## Considered Options

* Require exact moment matching on every call. This discards valid boundary fits.
* Return NaN derivatives at every active bound under [S11](S11-implicit-expectation-inversion.md). This discards finite sensitivities on a stable face.
* Keep the projection, expose diagnostics and differentiate the free coordinates.

## Decision Outcome

Chosen option: Keep the GIG information projection. Offer `return_info` and `require_match` without warnings. Differentiate the free Hessian block under strict complementarity, with zero derivatives on fixed coordinates. Return NaN derivatives at switches, on failure or for singular free blocks.

### Consequences

Only the stable active-bound clause changes in S11. Its stopped primal, interior derivative, execution policy and rank checks remain in force.
The [MD2](MD2-gig-expectation-domain.md) input checks still precede the solve.
The [S12](S12-solver-stop-and-cpu-bounds.md) stopping test alone cannot certify a moment match.

## Evidence and Later History

For target $(\mathrm{digamma}(3),1,3)$ the fitted reciprocal moment is $1/2$ and locally insensitive to the target's second coordinate. See the [projection analysis](../design/solvers_and_bessel.md#gig-projection-derivatives-s14) and [domain tests](../../tests/test_gig_expectation_domain.py).
