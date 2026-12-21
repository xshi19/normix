---
id: "F3"
section: "Foundational"
order: 3
title: "Autodiff"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# F3 — Autodiff

## Context and Problem Statement

The log-partition supplies derivatives for moment calculations. These derivatives must work in both modes at supported boundaries.

## Considered Options

* Differentiate the log-partition with `jax.grad` by default.
* For GIG, the moment evaluation replaced the ratio and finite-difference gradient.

## Decision Outcome

Chosen option: Default to `jax.grad` on `_log_partition_from_theta`. Preserve forward and reverse differentiation under [BC7](../design/exponential_family.md#autodiff-at-distribution-boundaries-bc7).

## Evidence and Later History

S10 keeps frozen quadrature for `log_kv` without a `custom_jvp`. [PR #113](https://github.com/xshi19/normix/pull/113) replaced the GIG ratio and finite-difference gradient from [PR #23](https://github.com/xshi19/normix/pull/23) with one `log_kv_moments` evaluation. See `exponential_family.md` § 2.3.
