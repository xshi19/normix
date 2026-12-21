---
id: "E2"
section: "EM and η-update rules"
order: 2
title: "EM return value"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# E2 — EM return value

## Context and Problem Statement

Callers need to inspect convergence and timing alongside a fitted model. What should an EM fit return?

## Considered Options

* Return the model and diagnostics in `EMResult`.
* Return the model alone.

## Decision Outcome

Chosen option: `EMResult` (not bare model)

## Evidence and Later History

Diagnostics, timing, optional LL trace
