---
id: "FIN-1"
section: "Finance"
order: 1
title: "Diversification (ENB) shape"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# FIN-1 — Diversification (ENB) shape

## Context and Problem Statement

Variance and general risk measures use different inputs but both need a torsion strategy. Which parts should share an interface?

## Considered Options

* Use two concrete diversification measures and a common torsion interface.
* Add a `DiversificationMeasure` abstraction.
* Defer the iterative unconstrained minimum-torsion variant.

## Decision Outcome

Chosen option: Two concrete measures, no `DiversificationMeasure` ABC: `VarianceENB(torsion)` (Y-free, diagonalizes `model.cov()`; also `evaluate_covariance` for bare matrices) and `GeneralizedENB(risk, torsion)` (optional `scenarios`, quadrature by default; assembles $H_{r^2}=2\nabla r\nabla r^\top+2rH_r$ from **one** `value_grad_hess_w`, promoted to `RiskMeasure` as raising default). `Torsion` strategy ABC (`MinimumTorsion` closed-form $D{=}I$ default, `PCATorsion`; iterative unconstrained-$D$ MT deferred). Shared private core normalizes $p=d_kv_k^2/w^\top Hw$ (simplex by construction); `enb` is NaN on material indefiniteness or $r\le 0$. Result pytree `ENBResult(enb, p, risk, v, d, T, eigenvalues)`. Guards: legacy `LOG_EPS` entropy clamp (BC1 migration), relative `TORSION_SPECTRAL_FLOOR`; `HESSIAN_DAMPING` unused (bias).

## Evidence and Later History

Measure ABC has no polymorphic consumer and the two Y signatures honestly differ; `Torsion` has two polymorphic consumers. Amends the 2026-04 plan sketch. Arena synthesis: `../archive/plans/finance_architecture.md` § Phase F; theory corrections in `docs/theory/enb.md` / `generalized_enb.md`.
