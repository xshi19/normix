---
id: "E3"
section: "EM and η-update rules"
order: 3
title: "Convergence criterion"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# E3 — Convergence criterion

## Context and Problem Statement

Parameter changes can indicate convergence too early. What stopping rule works across regularisations, and which diagnostics should remain available?

## Considered Options

* Use the Aitken remaining gap for batch fits and retain parameter changes as diagnostics.
* Stop on parameter change alone or on hybrid RMS. Both stops were superseded.

## Decision Outcome

Chosen option: Aitken remaining gap of mean log-likelihood $\ell_n$ (nats/obs): stop when $\ell_\infty-\ell_{t+1}<\mathtt{tol}$. $\ell_n(\theta_t)$ from E-step conjugacy (`BesselMoments.log_k`); `EStepResult(eta, log_lik)` — not a field of `NormalMixtureEta`, not a model cache. Hybrid-RMS `_param_change` on `em_convergence_params()` is a diagnostic in `EMResult.param_changes`. Same criterion for all regularisations. MCECM uses the first E-step of the cycle. Incremental: no Aitken stop. **Supersedes** parameter-change-only (subordinator excluded; LL diagnostic).

## Evidence and Later History

Unit-free; 2026-09-05 review VG false stop at $\alpha\approx 1.59$. Parameter-change stop: `e516372`. Hybrid-RMS-as-stop: [PR #75](https://github.com/xshi19/normix/pull/75). Aitken stop: [PR #117](https://github.com/xshi19/normix/pull/117). `em_framework.md` § 2.1; `../tech_notes/em_gpu_profiling.md`
