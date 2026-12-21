---
id: "E6"
section: "EM and η-update rules"
order: 6
title: "`EtaUpdateRule`"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# E6 — `EtaUpdateRule`

## Context and Problem Statement

An update rule can carry hyperparameters through JAX transformations. How should the rule represent them?

## Considered Options

* Use an `eqx.Module` with hyperparameters as leaves.
* Use a plain abstract base class.

## Decision Outcome

Chosen option: `eqx.Module` (not plain ABC)

## Evidence and Later History

Hyperparams are JAX leaves — JIT-compatible, differentiable
