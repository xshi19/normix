---
id: "DEC-3"
section: "2026-07 review Phase 0 (DEC-1 … DEC-5)"
order: 3
title: "`fit()` defaults mechanism (gates D3)"
status: accepted
recorded: "2026-07-20"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# DEC-3 — `fit()` defaults mechanism (gates D3)

## Context and Problem Statement

Several mixture families customize fitter defaults. How can callers override them through a common `fit` signature?

## Considered Options

* Merge each family’s defaults under the caller’s arguments.
* Repeat the signature and default handling in family overrides.

## Decision Outcome

Chosen option: Classmethod `_fit_defaults() -> dict` per family, merged **under** user kwargs by the single base signature `MarginalMixture.fit(X, *, alpha_min=None, **fitter_kwargs)`; the three VG/NInvG/GH `fit` overrides are deleted. VG/NInvG: `{'e_step_backend': 'cpu'}`; GH: `{'e_step_backend': 'cpu', 'regularization': 'det_sigma_one'}`; base: `{}`.

## Evidence and Later History

One signature; `track_ll`, `eta_update`, `m_step_kwargs` become reachable on every family without dropping to `BatchEMFitter`; `BatchEMFitter.__init__` stays the single source of default values (base `fit` no longer re-lists them). `alpha_min` stays an explicit kwarg (needs `self.d` to resolve). `em_framework.md` § 1.1
