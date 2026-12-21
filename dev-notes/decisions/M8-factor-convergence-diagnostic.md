---
id: "M8"
section: "Mixtures"
order: 8
title: "Convergence diagnostic on FA $F$"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# M8 — Convergence diagnostic on FA $F$

## Context and Problem Statement

Rotations of factor loadings leave the covariance unchanged. Which quantity should the parameter-change diagnostic compare?

## Considered Options

* Compare the reconstructed covariance.
* Compare the loadings and diagonal residual separately.

## Decision Outcome

Chosen option: Compare $\Sigma = F F^\top + \mathrm{diag}(D)$, not $(F, D)$, in `em_convergence_params()`

## Evidence and Later History

$F$ is gauge-only; Aitken stop is on $\ell_n$ — `em_framework.md` § 2.1
