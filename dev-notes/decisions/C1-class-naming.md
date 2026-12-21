---
id: "C1"
section: "Conventions"
order: 1
title: "Class naming"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# C1 — Class naming

## Context and Problem Statement

Which name should new callers use for the generalized inverse Gaussian distribution, and how should existing imports keep working?

## Considered Options

* Use the full class name and retain the short alias.

## Decision Outcome

Chosen option: `GeneralizedInverseGaussian` primary, `GIG` alias

## Evidence and Later History

Full name canonical; short alias for legacy code
