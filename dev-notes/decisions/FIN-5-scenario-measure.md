---
id: "FIN-5"
section: "Finance"
order: 5
title: "Scenario measure for finance risk"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "Owner-approved design, stages 1–3."
reopen-when: "Adaptive step refinement requires accuracy through local step ratio 3000 and cost at most three times the fixed rule."
supersedes: []
superseded-by: []
---

# FIN-5 — Scenario measure for finance risk

## Context and Problem Statement

Finance risk calculations need one representation for samples and quadrature scenarios. Which parts of that representation must remain differentiable?

## Considered Options

* Represent scenarios with a positive discrete measure, keeping density weights live and geometry fixed.
* Keep equal-weight sample imports for compatibility.
* Defer adaptive step refinement.

## Decision Outcome

Chosen option: `DiscreteMeasure(Y, log_p, tail_index)` in `utils/quadrature.py` (DEC-5 pattern). Validated positive nodes, nonnegative normalized weights. `from_sample`, `from_weights`, `coerce`; `None` means distribution-owned quadrature. `GIG.quadrature(512)` uses eight sinh-mapped GL panels in log Y, the existing S10 `_ab_coeffs` / `_edge` helpers, log drop 40, and tilts `(0, 1)` below the source tail index. Nodes / geometry frozen; density weights live. Three positive-family forwarders use exact `to_gig()`. RU at a frozen quantile supports first parameter derivatives; analytic portfolio Hessians retained. FIN-4 bracket bisected in an asinh coordinate. MD1 masks preserve divergent source moments; the skew gradient is negative infinity. `step_resolution` reports a heuristic.

## Evidence and Later History

Owner-approved design, stages 1–3. Positive weights preserve the computed law and its convex CVaR objective. Center at the discrete mean for finite-mean source laws; use the discrete geometric mean otherwise, because truncated arithmetic means can cause cancellation even for finite lower-tail CVaR. Keep `_mc` compatibility imports so existing tests / private callers need no migration. No Bessel kernel change was needed: edge search was already factored. Adaptive step refinement remains gated. Rationale / alternatives: [quadrature scenarios](../../docs/design/quadrature_scenarios.md). Verification state: [plan](../archive/plans/quadrature_scenarios.md).
