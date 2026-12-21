---
id: "E13"
section: "EM numerical robustness (VG inverse-moment / unbounded-likelihood)"
order: 2
title: "Prior moment reconstruction"
status: accepted
recorded: "2026-11-27"
decided: "2026-11-29"
authority: "Xiang (session-reported, no durable source), 2026-11-29"
reopen-when: "Reopen when crossing one degrades fit quality, a representable reference fails the normal or factor guard, or a posterior-minibatch reference improves fits enough to justify its weighting or E-step cost."
supersedes: []
superseded-by: []
---

# E13 — Prior moment reconstruction

## Context and Problem Statement

EM needs finite running statistics and shrinkage targets even when a public mixing moment diverges. The 2026-11-29 choice revises the reference recorded on 2026-11-27.

## Considered Options

* Keep every finite moment and substitute only for the divergent mixing moment inside EM.
* Use the earlier same-family reference or the B2 floor. The reference moved shapes toward 1.1 and the floor could reverse the normal update.

## Decision Outcome

Chosen option: **2026-11-29, Xiang (session-reported).** Public VG/NInvG moments are exact. At $\alpha\le1$ EM replaces only the divergent mixing moment by $\max(11\beta/\alpha,\,\beta\exp(-\psi(\alpha)))$ for running statistics and model-based shrinkage. The traced M-step guard and shared subordinator weight from 2026-11-28 still apply.

## Evidence and Later History

The 2026-11-27 same-family reference moved incremental shapes toward 1.1. The earlier B2 floor could reverse the normal update. See [the dated evidence and alternatives](../design/em_framework.md#prior-moment-reconstruction-e13).
