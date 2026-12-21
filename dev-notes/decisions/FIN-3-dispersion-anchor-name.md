---
id: "FIN-3"
section: "Finance"
order: 3
title: "Dispersion anchor name"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: ["FIN-2"]
superseded-by: []
---

# FIN-3 — Dispersion anchor name

## Context and Problem Statement

The anchor minimizes dispersion even when portfolio variance has a different minimizer. Only the name in [FIN-2](FIN-2-degenerate-mean-risk-reachable-set.md) changes.

## Considered Options

* Use `min_dispersion_point` for the existing formula.
* Keep the old `min_variance_point` name.

## Decision Outcome

Chosen option: `min_dispersion_point`. Same formula $w=\Sigma^{-1}e/(e^\top\Sigma^{-1}e)$, same $\Sigma$ objective. `min_variance_point` is removed.

## Evidence and Later History

The old name said variance. The portfolio minimises $w^\top\Sigma w$, not $w^\top\mathrm{Cov}(X)w$. Review sample ($E[Y]=\mathrm{Var}(Y)=1$, $\Sigma=I$, $\gamma=[0,10,0]$): anchor variance is $103/9$; the covariance minimiser is $101/203$. Supersedes the name clause of FIN-2. Call sites: user guide, tutorials 05 and 06.
