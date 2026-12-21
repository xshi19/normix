---
id: "F8"
section: "Foundational"
order: 8
title: "Precision"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# F8 — Precision

## Context and Problem Statement

What precision do Bessel evaluation and EM convergence require across the library?

## Considered Options

* Use float64 throughout.

## Decision Outcome

Chosen option: float64 throughout

## Evidence and Later History

Bessel and EM convergence require it. See [BC2](../design/exponential_family.md#rate-precision-bc2).
