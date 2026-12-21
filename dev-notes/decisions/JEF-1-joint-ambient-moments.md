---
id: "JEF-1"
section: "Joint exponential family"
order: 1
title: "Ambient moments for joint VG, NInvG, NIG"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# JEF-1 — Ambient moments for joint VG, NInvG, NIG

## Context and Problem Statement

The joint sufficient statistic contains slots that a restricted subfamily can leave fixed. Where should the full expectation and covariance come from?

## Considered Options

* Combine the subordinator moments with the conditional normal blocks.
* Differentiate the restricted log-partition or lift the law to joint GH. Neither supplies the required moments for both VG and NInvG.

## Decision Outcome

Chosen option: `expectation_params` is ambient $E[t]$ and `fisher_information` is ambient $\mathrm{Cov}[t]$, $t=[\log y, 1/y, y, x, x/y, \mathrm{vec}(xx^\top/y)]$. Assembled on `JointNormalMixture` from subordinator GIG-layout moments (`_gig_layout_eta`, `_gig_layout_cov`: Gamma and InverseGamma closed forms, InverseGaussian via its interior GIG embedding) plus the normal-conditional blocks. $+\infty$ where the moment does not exist. `_divergence_eta` still serves KL and calls the eta hook. EM, solvers, and Bessel are unchanged. Joint GH stays on the triad.

## Evidence and Later History

Restricted $\psi$ ignores the frozen slot, so $\nabla\psi_{\mathrm{ext}}=\nabla\psi_{\mathrm{GH}}-mv$ and the Hessian is indefinite for VG and NInvG. The subordinator's own 2-slot $\eta$ omits $E[1/Y]$ (Gamma), $E[Y]$ (InverseGamma), or $E[\log Y]$ (InverseGaussian). A `JointGeneralizedHyperbolic` lift has the same wrong $\eta$ and the same indefinite Hessian at $a=0$ or $b=0$ (the NIG lift is valid and is still not the source).
