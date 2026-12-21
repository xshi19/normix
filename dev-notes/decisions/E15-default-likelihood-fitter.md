---
id: "E15"
section: "EM and η-update rules"
order: 13
title: "Default likelihood fitter"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "Reopen if a caller must co-optimise NLL with non-normix parameters, or if a full E-step is infeasible (streaming)."
supersedes: []
superseded-by: []
---

# E15 — Default likelihood fitter

## Context and Problem Statement

Should normix offer direct optimization of the negative log-likelihood as a first-class fitter? The comparison covers both interior and degenerate fits.

## Considered Options

* Keep EM and constrained Bregman inversion as the default.
* Offer a dedicated Adam or L-BFGS likelihood fitter.

## Decision Outcome

Chosen option: EM + constrained Bregman $\eta\to\theta$. No first-class Adam / L-BFGS NLL fitter.

## Evidence and Later History

Interior GIG: L-BFGS+softplus matches `fit_mle` at $\sim 5$–$14\times$ cost; Adam lags. Degenerate GIG: NLL methods collapse $b\to 0$; η-rescaling does not. GH $d=2$: EM matches L-BFGS NLL, $\sim 10$–$25\times$ faster. The old claim "`log_kv` $\partial_\nu$ is not the blocker" was true only for CPU first-order FD away from seams; Hessians were wrong on every path (S10). Fitter decision unchanged. Reopen if a caller must co-optimise NLL with non-normix parameters, or if a full E-step is infeasible (streaming). Then expose `nll(params, X)`, not an optimiser. Public: `../../docs/design/why_not_gradient_descent.md`. Internal: `../tech_notes/gradient_fitting_comparison.md`.
