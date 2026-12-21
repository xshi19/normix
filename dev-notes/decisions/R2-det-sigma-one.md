---
id: "R2"
section: "Covariance regularisations (after each M-step)"
order: 2
title: "`'det_sigma_one'`"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# R2 — `'det_sigma_one'`

## Context and Problem Statement

Which determinant target reproduces the classical GH convention after the M-step?

## Considered Options

* Rescale the scatter matrix to unit determinant.

## Decision Outcome

Chosen option: $\|\Sigma\| = 1$ — classical GH convention

## Evidence and Later History

`em_framework.md` § 5
