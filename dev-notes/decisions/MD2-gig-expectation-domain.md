---
id: "MD2"
section: "Moment and density-power domains"
order: 2
title: "GIG expectation-domain boundary"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# MD2 — GIG expectation-domain boundary

## Context and Problem Statement

Which impossible GIG expectation targets can the constructor reject before Newton iteration? Even strict interior inequalities can hold at a limiting distribution.

## Considered Options

* Check necessary conditions at the public constructor and distinguish eager from traced failure.
* Put the check inside the Newton kernel.

## Decision Outcome

Chosen option: Require finite $(\ell,m_-,m_+)$, positive reciprocal/forward moments, $m_-m_+>1$, and $-\log m_-<\ell<\log m_+$. Eager violations raise before solving; traced violations return a NaN model and derivative.

## Evidence and Later History

Equality is a point-mass limit, outside the regular interior. These conditions are necessary, not sufficient; finite-moment Gamma/InverseGamma limits may satisfy them strictly. Keep the check at the public constructor, outside the Newton kernel. [Policy and tests](../archive/investigations/2026-09-05/numerics-followup.md#92-gig-target-domain-boundary).
