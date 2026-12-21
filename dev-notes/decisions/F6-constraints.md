---
id: "F6"
section: "Foundational"
order: 6
title: "Constraints"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "Xiang Shi (owner), 2026-12-13, session-reported, no durable source (clamp supersession only)"
reopen-when: "Reopen the EF-06 tolerance choice only with a failing valid-input regression."
supersedes: []
superseded-by: ["BC3"]
---

# F6 — Constraints

## Context and Problem Statement

[BC3](BC3-strict-constructors.md) replaced only the constructor clamp clause on 2026-12-13. Clamps remain in force for unmigrated code until repair. EF-06 still requires GIG to reject positive natural rate coordinates.

## Considered Options

* Keep the specified clamps during migration.
* Reject positive natural rates in `GIG.from_natural` with `eqx.error_if`.

## Decision Outcome

Chosen option: Constructor clamps where specified. **Clamp clause superseded by [BC3](../design/exponential_family.md#constructor-constraints-bc3)** on 2026-12-13 by Xiang Shi (owner, session-reported, no durable source). Applies only to unmigrated code until its repair lands.

## Evidence and Later History

EF-06 remains active. GIG `from_natural` rejects positive natural rate coordinates with `eqx.error_if`. [Original rationale](../design/exponential_family.md#43-constraints-handling)
