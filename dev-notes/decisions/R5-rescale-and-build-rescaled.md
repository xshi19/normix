---
id: "R5"
section: "Covariance regularisations (after each M-step)"
order: 5
title: "`_rescale` / `_build_rescaled` pattern"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# R5 — `_rescale` / `_build_rescaled` pattern

## Context and Problem Statement

Covariance regularisation changes both marginal and subordinator parameters. Which class should rescale each part?

## Considered Options

* Split the work between the marginal and the subclass that builds the rescaled subordinator.

## Decision Outcome

Chosen option: Marginal handles Σ, γ; subclass `_build_rescaled` handles subordinator

## Evidence and Later History

`em_framework.md` § 5.3
