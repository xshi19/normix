---
id: "DEC-5"
section: "2026-07 review Phase 0 (DEC-1 … DEC-5)"
order: 5
title: "Quantile-table reuse (gates E3)"
status: accepted
recorded: "2026-07-20"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# DEC-5 — Quantile-table reuse (gates E3)

## Context and Problem Statement

Repeated quantile queries can rebuild the same interpolation table. How can callers reuse it without adding mutable distribution state?

## Considered Options

* Return a frozen table with the common lookup and sampling methods.
* Cache the table on the distribution.
* Expose a raw pair of grids. Rejected because callers would need to manage interpolation.

## Decision Outcome

Chosen option: Frozen `QuantileTable(eqx.Module)` in `utils/rvs.py` — fields `u_grid`, `x_grid`; methods `cdf(x)`, `ppf(q)`, `rvs(n, seed)` — returned by `quantile_table()` on the PINV-backed distributions (`Univariate*` mixin, GIG, InverseGaussian). `build_pinv_table` stays the raw functional core; per-call `cdf`/`ppf` semantics unchanged (still stateless), repeated workloads hold the table.

## Evidence and Later History

Each `cdf`/`ppf` call today rebuilds a 4000-point Bessel-heavy table; modules are immutable (F1) so self-caching is out, but a small pytree table is jit/vmap-safe and closes over cleanly in scanned loops. Documented `(u_grid, x_grid)` tuple reuse rejected: no uniform accessor across GIG / IG / `Univariate*`, and it pushes `jnp.interp` bookkeeping (`left=0, right=1`) onto every caller. GIG's degenerate-regime `cdf`/`ppf` delegation is B4's concern and must not regress. `solvers_and_bessel.md` § 5.1
