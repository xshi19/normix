---
id: "DEC-2"
section: "2026-07 review Phase 0 (DEC-1 … DEC-5)"
order: 2
title: "Computed-accessor spelling (gates D1, D2)"
status: accepted
recorded: "2026-07-20"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# DEC-2 — Computed-accessor spelling (gates D1, D2)

## Context and Problem Statement

Some accessors construct a subordinator or compute a matrix, while others simply return stored parameters. How should the API distinguish them?

## Considered Options

* Use methods for computed values and properties for stored parameters.
* Keep properties for computed values.

## Decision Outcome

Chosen option: **Method everywhere**: abstract `subordinator()` on `MarginalMixture`; `NormalMixture` forwards `self._joint.subordinator()`; `FactorNormalMixture` renames its field to `_subordinator` and returns it; the `_UnivariateNormalMixtureMixin` property is deleted (inherits the marginal method). `MultivariateNormal.sigma` property → `sigma()` method.

## Evidence and Later History

The joint/marginal accessor *constructs* a fresh subordinator per call and `sigma()` computes L Lᵀ — conventions avoid `@property` for computed values, so uniformity lands on the method spelling. An eqx field and a method cannot share a name, so the factor field goes private (mirrors `NormalMixture._joint`). Stored-parameter forwarders (`mu`, `gamma`, `alpha`, …) stay properties. `mixtures.md` § 4.1
