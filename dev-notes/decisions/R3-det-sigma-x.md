---
id: "R3"
section: "Covariance regularisations (after each M-step)"
order: 3
title: "`'det_sigma_x'`"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# R3 — `'det_sigma_x'`

## Context and Problem Statement

How can callers compare GH and FactorGH fits with the scale displayed for the other mixture families?

## Considered Options

* Preserve the log determinant captured at the start of the fit.

## Decision Outcome

Chosen option: $\log\|\Sigma\| = \log\|\Sigma_0\|$, captured at the start of `fit`

## Evidence and Later History

Aligns GH / FactorGH display with VG / NInvG / NIG when comparing fits
