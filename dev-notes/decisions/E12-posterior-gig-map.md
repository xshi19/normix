---
id: "E12"
section: "EM numerical robustness (VG inverse-moment / unbounded-likelihood)"
order: 1
title: "Posterior-GIG map"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "Reopen if a positive-scale posterior cannot be evaluated within its stated accuracy domain."
supersedes: []
superseded-by: []
---

# E12 — Posterior-GIG map

## Context and Problem Statement

All four families use GIG conjugacy. Where should the posterior parameter map and the zero-scale floor live?

## Considered Options

* Share a pair of helpers within each hierarchy and floor only an exactly zero prior scale.
* Maintain separate posterior overrides for each subclass.
* Apply the floor to positive prior scales as well.

## Decision Outcome

Chosen option: One `_posterior_gig_params` / `_floored_posterior_gig_params` pair per hierarchy via `subordinator().to_gig()`; 8 subclass overrides deleted (R2)

## Evidence and Later History

Same conjugacy in GIG coordinates for all four families; single `B_POST_FLOOR` chokepoint, applied only when the prior GIG scale is exactly zero. Positive scales remain unchanged. [Audit correction and tiny-scale evidence](../design/em_framework.md#posterior-floor-scope-e12). `../tech_notes/vg_em_inverse_moment_singularity.md` § 7
