---
id: "M5"
section: "Mixtures"
order: 5
title: "`from_expectation` η→model"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# M5 — `from_expectation` η→model

## Context and Problem Statement

Both joint and marginal callers need to reconstruct a model from expectation parameters. The input may be a statistics pytree or a flat array.

## Considered Options

* Use `from_expectation` on both layers with a closed form for pytrees and a Bregman fallback.

## Decision Outcome

Chosen option: Canonical map on both layers; closed-form pytree path + Bregman fallback

## Evidence and Later History

`mixtures.md` § 5
