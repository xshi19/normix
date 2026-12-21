---
id: "BC2"
section: "Numerical boundaries"
order: 2
title: "Rate representation"
status: accepted
recorded: "2026-12-13"
decided: "2026-12-13"
authority: "Xiang Shi (owner), 2026-12-13, session-reported, no durable source"
reopen-when: "Supporting all bit patterns needs evidence for values and derivatives on both backends. Revisit float32 with an accuracy budget for each operation and measurements on the intended devices."
supersedes: []
superseded-by: []
---

# BC2 — Rate representation

## Context and Problem Statement

Exact zero selects a boundary face. A positive subnormal can flush to zero before a backend compares it with that endpoint.

## Considered Options

* Distinguish exact zero from supported positive float64 rates and reject positive subnormals.
* Support for float32 remains open.

## Decision Outcome

Chosen option: Float64 only. Allow exact zero where valid and positive rates at least `finfo(float64).tiny`. Reject positive subnormal rates on both backends. NB-12 stands.

## Evidence and Later History

[Precision and open float32 question](../design/exponential_family.md#rate-precision-bc2)
