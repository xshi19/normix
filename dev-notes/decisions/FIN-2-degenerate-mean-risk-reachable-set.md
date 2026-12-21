---
id: "FIN-2"
section: "Finance"
order: 2
title: "Degenerate mean-risk reachable set"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: ["FIN-3"]
---

# FIN-2 — Degenerate mean-risk reachable set

## Context and Problem Statement

Rank loss can make a mean-risk target unreachable. [FIN-3](FIN-3-dispersion-anchor-name.md) replaces only the name `min_variance_point`. The reachable set, portfolio solution, feasibility checks and scatter objective remain in force.

## Considered Options

* Solve on the reachable set using the truncated SVD and reject infeasible targets.
* Factor the Gram matrix with Cholesky. This squares the condition number.

## Decision Outcome

Chosen option: Truncated SVD of $B=L^{-1}M$, $M=[\mu\;\gamma\;e]$. Rank $=$ number of singular values above $\max(d,3)\,\varepsilon\,\sigma_{\max}$ (NumPy `matrix_rank` default on a $d\times 3$ matrix). On the reachable set $\mathcal{S}$ (dimension $r-1$), $w=L^{-\top}U_r S_r^{-1}V_r^\top c$ and $g=\lVert S_r^{-1}V_r^\top c\rVert^2$, equal to $\Sigma^{-1}MA^{+}c$ and $c^\top A^{+}c$. Off $\mathcal{S}$, `weights` / `dispersion` / the surface raise `ValueError` naming the coordinate of $M^\top w-c$ past `MEAN_RISK_REACH_ATOL` ($10^{-8}$). Infeasible targets have no portfolio solution. Feasible residuals were about $10^{-16}$. The symmetric target with $\tilde\gamma=0.1$ missed by 0.1, and the rank-one target with $\tilde\mu=0.05$ missed by 0.03. The same tolerance tests constant return along a rank-two line. $r=3$: existing plane. $r=2$: frontier applies the return constraint along the line; a constant return is either the whole line or infeasible. $r=1$: the single portfolio $\Sigma^{-1}e/(e^\top\Sigma^{-1}e)$. The $\Sigma$ anchor is unchanged. The name `min_variance_point` is superseded by FIN-3. The CVaR bracket is FIN-4.

## Evidence and Later History

Cholesky of $A=B^\top B$ squares the condition number and returns NaN when $\gamma=0$ or when a singular value of $B$ is near $\sqrt{\varepsilon}$ (near-collinear $\mu\parallel\gamma$ at gap $10^{-10}$: $\sigma(B)\sim 10^{-10}$, JAX `cho_solve` of $A$ is NaN, SVD weights stay finite). Threshold $\sigma(B)$, not $\sigma(A)$. Theory: `../../docs/theory/mean_risk_optimization.md` § Degenerate cases.
