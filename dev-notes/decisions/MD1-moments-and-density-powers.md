---
id: "MD1"
section: "Moment and density-power domains"
order: 1
title: "Non-existent moments / density powers"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# MD1 — Non-existent moments / density powers

## Context and Problem Statement

A valid distribution can lack a requested moment or density power. How should public methods represent that result and preserve the sign of Rényi quantities?

## Considered Options

* Return positive infinity at the divergent quantity and handle the symmetric mixture case separately.
* Raise an exception, continue the Gamma function or substitute an EM reference moment. None was selected.

## Decision Outcome

Chosen option: Public API returns `+∞` via `jnp.where` (not raise, not meromorphic `Γ`, no EM reference substitution). Guard `log_density_power`, not a blanket inf on `renyi`. Mixture mean/cov/kurtosis split on `γ=0` so `0·∞` is not NaN.

## Evidence and Later History

InverseGamma: `E[Y^k]<∞` iff `k<α`; mean `α>1`; var `α>2`. Rényi: `R(q)=+∞` when `qθ∉Θ` (Gamma: `q(α-1)+1>0`; InverseGamma: `q(α+1)-1>0`); `H_q=R(q)/(1-q)` supplies the sign. NInvG Student-t (`ν=2α`, `γ=0`): mean for `α>1/2`, cov for `α>1`; Cauchy mean is `+∞`, not `μ`. VG (Gamma subordinator) has all positive moments of `Y`. Closed-form `mean`/`var` are not routed through `raw_moment`.
