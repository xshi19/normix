---
id: "BC8"
section: "Numerical boundaries"
order: 8
title: "Autodiff at divergent poles"
status: accepted
recorded: "2026-12-21"
decided: "2026-12-21"
authority: "Xiang Shi (owner), 2026-12-21, session-reported, no durable source"
reopen-when: "A public use case needs a dense derivative at a pole and specifies how to compose and transpose its divergent entries."
supersedes: ["BC7"]
superseded-by: []
---

# BC8 — Autodiff at divergent poles

## Context and Problem Statement

A GIG moment can have finite derivatives along a face and an infinite inward slope.
Which parts of [BC7](BC7-boundary-autodiff.md) apply when the full derivative has no finite linearization?

## Considered Options

* Check restricted derivatives, explicit Fisher entries and analytic inward limits at poles.
* Require dense nested AD to reproduce every permutation of divergent entries. Xiang Shi rejected this option on 2026-12-21 after the architectural re-audit.
  The split slopes and third `custom_jvp` encoded pole Hessians. The artificial `custom_linear_solve` in `_project_pole` controlled multiplication order during transposition.
  These mechanisms triggered the [review-triage complexity alarm](../skill-overlays/review-triage.md#complexity-alarm). Neither supplied a finite linearization.

## Decision Outcome

Chosen option: Where no finite linearization exists, preserve defined restricted derivatives and analytic inward limits. Never silently replace a promised divergent one-sided derivative with zero.

### Consequences

General AD consistency excludes full dense Jacobians, Hessians and higher-order tensors containing divergent components.
BC7 still covers finite coordinates and projections, both differentiation modes on finite domains and every supported finite derivative order.

## Evidence and Later History

For GIG $(p,a,b)=(1.5,2,0)$, the log-partition has $\partial_{pb}\psi=2$ and $\partial_{ab}\psi=-1/2$, while $\partial_{bb}\psi$ tends to $+\infty$. See [BC7.5](../design/exponential_family.md#autodiff-at-distribution-boundaries-bc7).

The 2026-12-21 decision follows sections 4, 6 and 12 of the PR #204 architectural re-audit (revision `3942f966`).
The [boundary tests](../../tests/test_boundary_contract.py) check the finite components and inward limits separately.
