---
id: "M3"
index-label: "M3 (D3)"
section: "Mixtures"
order: 3
title: "`MultivariateNormal`"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# M3 — `MultivariateNormal`

## Context and Problem Statement

How should the multivariate normal participate in parameter conversions between natural and expectation coordinates?

## Considered Options

* Implement the full exponential family with analytical conversions.

## Decision Outcome

Chosen option: Full `ExponentialFamily` with analytical η ↔ θ

## Evidence and Later History

`exponential_family.md` § 4.1
