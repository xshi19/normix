---
id: "F1"
section: "Foundational"
order: 1
title: "Base module"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# F1 — Base module

## Context and Problem Statement

A distribution has parameters and no mutable training state. Which module type matches that model and works as a JAX pytree?

## Considered Options

* Represent each distribution as an immutable `eqx.Module`.
* Use Flax NNX.

## Decision Outcome

Chosen option: `eqx.Module` (not Flax NNX)

## Evidence and Later History

Immutable matches math; no mutable state
