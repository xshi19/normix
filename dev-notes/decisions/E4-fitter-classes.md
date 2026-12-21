---
id: "E4"
section: "EM and η-update rules"
order: 4
title: "Fitter classes"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# E4 — Fitter classes

## Context and Problem Statement

Which fitter classes should represent full batches and incremental updates?

## Considered Options

* Use `BatchEMFitter` and `IncrementalEMFitter`.
* The separate `OnlineEMFitter` and `MiniBatchEMFitter` interfaces are obsolete.

## Decision Outcome

Chosen option: `BatchEMFitter` + `IncrementalEMFitter` (D1)

## Evidence and Later History

Replaces obsolete `OnlineEMFitter` / `MiniBatchEMFitter`
