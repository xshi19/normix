---
id: "FIN-4"
section: "Finance"
order: 4
title: "CMC quantile bracket in `CVaR.value_reduced` and `quantile_cmc`"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# FIN-4 — CMC quantile bracket in `CVaR.value_reduced` and `quantile_cmc`

## Context and Problem Statement

A rare, extreme draw can put a conditional Monte Carlo quantile far from the sample mean. How can both CVaR paths reliably bracket the root?

## Considered Options

* Use the extreme component quantiles and bisect in a transformed coordinate.
* Use a fixed multiple of the standard deviation or expand around a PINV seed.
* Enforce a CDF-residual tolerance. It can reject a correct root at floating-point resolution.

## Decision Outcome

Chosen option: `bracket_raw` in `finance/_conditional.py` (legacy `_mc` imports retained): $[\min_i q_i,\max_i q_i]$ with $q_i=\tilde\mu+\tilde\gamma Y_i+\tilde\sigma\sqrt{Y_i}\,\Phi^{-1}(\alpha)$, then 60-step bisection in $x=c+h\sinh t$ (FIN-5). `eqx.error_if` on a NaN `value_reduced`; divergent moments return infinity (works under `jit` / `vmap`). No CDF-residual tolerance. `quantile_cmc` (behind `CVaR.value`, gradients, Hessians) uses the same bracket; its PINV seed and 8 outward doublings are removed.

## Evidence and Later History

Each component CDF is $\le\alpha$ at $\min q_i$ and $\ge\alpha$ at $\max q_i$, so $\hat F$ brackets $\alpha$ for every sample. No fixed $k$ in $E[X]\pm k\,\mathrm{std}$ works: one draw $Y=10^6$ among $n-1$ draws $Y=1$ at $\alpha=1/(2n)$ puts the root $\sqrt n$ std below the mean (31.6 at $n=10^3$, 141 at $2\cdot 10^4$). Review sample: $\pm 20$ gave $10^7$, this bracket gives $1000017.5498\ldots$ A CDF-residual check rejects correct roots: $Y_1=10^{-12}$, $\tilde\sigma=10^{-9}$ leaves $|\hat F-\alpha|=6\times 10^{-10}$ at float resolution. The PINV-seeded bracket stopped at $-2.6\times10^5$ on the review sample (`CVaR.value` $=10^7$). Dropping the PINV table took `CVaR.value` from 6.0 s to 89 ms and fused `value_grad_hess_w` from 70 ms to 9.4 ms (NIG, $n=2\cdot10^4$, CPU).
