---
id: "E16"
section: "EM numerical robustness (VG inverse-moment / unbounded-likelihood)"
order: 4
title: "Large location, support, invalid MLE"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "Owner explicitly authorized reopening E16 on 2026-11-20."
reopen-when: "Reopen if unnormalized statistic measures need their own mass coordinate or if origins separated by a large distance must be combined without loss of covariance."
supersedes: []
superseded-by: ["E17"]
---

# E16 — Large location, support, invalid MLE

## Context and Problem Statement

[E17](E17-host-checks-and-inner-solver-status.md) replaces only the rule for unknown backend strings. E16 still governs centering, statistic origins, positive support and invalid MLE samples. The owner reopened the origin rule on 2026-11-20. The [amendment](../design/em_framework.md#explicit-statistic-origins-e16) dates the decision and recording of that change to the same day.

## Considered Options

* Record the origin explicitly and translate statistics before combining them.
* Infer the origin from equality or leave it implicit. Both approaches were superseded.
* Accumulate uncentered statistics even after cancellation threatens the covariance.

## Decision Outcome

Chosen option: Centering is preprocessing in `fit`: subtract the sample mean, add it back to μ. Reopened 2026-11-20: statistics carry an explicit `origin`; their location fields refer to $X-\mathrm{origin}$. The M-step restores it after reconstructing Σ. The same shift is applied in batch and incremental EM, including the factor model. Shrinkage targets are translated by their recorded origin, without equality-based inference. `compute_eta_from_model` and E-step aggregation store $(s_4,s_5,s_6)$ about μ when $\varepsilon\|\mu\|^2|E[1/Y]| >$ `MOMENT_CANCEL_ATOL`, because a float64 uncentered $s_6$ has already lost Σ. Positive-support `log_prob` evaluates $t$ at a masked $x>0$, then selects $-\infty$ for $x<0$ and the one-sided limit at $x=0$; `cdf` is 0 for $x\le 0$ with the same double `where`. `fit_mle` raises `ValueError` for empty, non-finite, $x\le 0$, $n=1$, and constant data (Jensen gap 0) on a concrete sample; under `jit`/`vmap` the check is skipped.

## Evidence and Later History

Supersedes the implicit-origin clause: the old Γ(3,2), μ=$10^8$, γ=0.3, Σ=1 roundtrip returned μ=0. Owner explicitly authorized reopening E16; [counterexample, scope, alternatives](../design/em_framework.md#explicit-statistic-origins-e16). `SIGMA_REG` cannot restore cancelled digits. $\gamma=0$ stays positive definite at $\Sigma\approx 10^{-8}$ and would otherwise report success. Translating an about-μ store by the sample mean writes $s_1 cc^\top$ back into $s_6$ ($\Sigma\sim 10^{15}$, `diverged=False`). A caller who passes already-accumulated uncentered statistics into the M-step is out of scope. Unknown `backend` strings: superseded by E17.
