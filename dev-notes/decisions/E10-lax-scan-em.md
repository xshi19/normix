---
id: "E10"
section: "EM and η-update rules"
order: 10
title: "`lax.scan` EM"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# E10 — `lax.scan` EM

## Context and Problem Statement

When can the fitter put EM iterations in a compiled loop? The choice depends on both backends, logging and the update rule.

## Considered Options

* Use `lax.scan` when all three conditions permit it.
* Use a Python loop otherwise.

## Decision Outcome

Chosen option: Both backends JAX, low verbosity, no `eta_update`

## Evidence and Later History

JIT-friendly; otherwise Python loop
