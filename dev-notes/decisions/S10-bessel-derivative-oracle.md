---
id: "S10"
section: "Solvers and Bessel"
order: 10
title: "Bessel derivative oracle"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: ["S13"]
---

# S10 — Bessel derivative oracle

## Context and Problem Statement

Regime switches can corrupt second derivatives used by Newton iteration. How should the Bessel kernel supply consistent values and derivatives to the solver?

On 2026-12-21, [S13](S13-cpu-newton-polish-and-armijo-scale.md) replaced only the Armijo rounding allowance. All other clauses remain in force.

## Considered Options

* Use frozen quadrature geometry and derive the moments and derivatives from one evaluation.
* Use nested regime selection and finite differences across orders. Superseded.
* Reconstruct argument derivatives from the covariance. Cancellation affected the result.

## Decision Outcome

Chosen option: Centered whole-line GL kernel; geometry frozen under `stop_gradient`; `log_kv_moments → BesselMoments`; GIG $\eta,H$ = affine image of one bundle. No regimes, no `custom_jvp`, no FD. `cov` = centered Gram; argument jets from $w=2\sinh(u_0+x/2)\sinh(x/2)$ (not from `cov`). $\kappa-\nu=z(z/(\kappa+\lvert\nu\rvert))$. Newton: relative Tikhonov $\lambda\,\mathrm{tr}H_\theta/n$ on the Fisher, then $J^\top(\cdot)J$ (no $\sum_i(g_\theta)_i\nabla^2\theta_i$). Unit Armijo step with $8\varepsilon\max(\lvert f_0\rvert,1)$ rounding allowance; else adaptive LM $\mu=\lVert g_\phi\rVert_\infty$ on $H_\phi$ only (eight full-step trials, then at most one backtrack). Skip the step and line search when the pre-step residual meets tolerance. Stop on the bound-projected residual of $g_\theta$ (drop a component a finite bound blocks); report $\lVert g_\theta\rVert_\infty$.

## Evidence and Later History

Supersedes nested `lax.cond` regime selection (`9346ad6`); [PR #113](https://github.com/xshi19/normix/pull/113) removed that kernel. Three FD stencils sampled shifted orders across seams → $L_{\nu\nu}=-600$ at GIG$(25,1,1)$. Ratio/θ-chain forms cancel at small $z$. Log-MGF `cov` reconstruction signed $L_{zz}$ at $(1/2,10^8)$. Verified $10^{-14}$–$10^{-16}$ on the mpmath table; $2z^2 L_{zz}=1$ at $\nu=1/2$ through $z=10^{12}$. Wall-time $\le 1.2\times$ vs `kve` missed (192 nodes required for the table contract; Hankel/Olver do not fire on SP500 E-step $z=O(1)$). `../tech_notes/bessel_moment_kernel.md`. Public: `../../docs/design/solvers_and_bessel.md` § 3.
