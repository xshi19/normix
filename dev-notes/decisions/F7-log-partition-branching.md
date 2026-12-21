---
id: "F7"
section: "Foundational"
order: 7
title: "`jnp.where` over `lax.cond` in log-partition"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# F7 — `jnp.where` over `lax.cond` in log-partition

## Context and Problem Statement

Log-partition formulas must work under `vmap`. A discarded branch can still receive an invalid input.

## Considered Options

* Use `jnp.where` and guard the inputs to the discarded branch.
* Branch with `lax.cond`.

## Decision Outcome

Chosen option: `jnp.where`

## Evidence and Later History

Compatible with `vmap`. Guard discarded inputs (BC1). The selected formula must preserve the supported derivatives under [BC7](../design/exponential_family.md#autodiff-at-distribution-boundaries-bc7).
