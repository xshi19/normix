---
id: "F5"
section: "Foundational"
order: 5
title: "Unbatched core"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# F5 — Unbatched core

## Context and Problem Statement

What shape should `log_prob` expect when observations can be scalar or multivariate?

## Considered Options

* Define the method on one observation and batch with `jax.vmap`.

## Decision Outcome

Chosen option: `log_prob(x)` for single obs

## Evidence and Later History

Clean; batch via `jax.vmap`
