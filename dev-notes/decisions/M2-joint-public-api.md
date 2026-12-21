---
id: "M2"
index-label: "M2 (D2)"
section: "Mixtures"
order: 2
title: "Joint public API"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# M2 — Joint public API

## Context and Problem Statement

How should callers access a joint exponential family and supply the observation together with the mixing variable?

## Considered Options

* Export joint classes and use a flat observation vector for `log_prob`.

## Decision Outcome

Chosen option: Public `ExponentialFamily` exports; `log_prob` on flat `concat(x,[y])`

## Evidence and Later History

`mixtures.md` § 2
