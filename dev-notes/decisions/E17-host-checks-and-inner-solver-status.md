---
id: "E17"
section: "EM numerical robustness (VG inverse-moment / unbounded-likelihood)"
order: 5
title: "Host checks and inner-solver status"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "NB-05 (2026-12-07, session-reported) for the GH exception change only"
reopen-when: "Reopen GH exception handling only if a further numerical exception gets an explicit recovery contract."
supersedes: ["E16"]
superseded-by: []
---

# E17 — Host checks and inner-solver status

## Context and Problem Statement

This decision replaces [E16](E16-large-location-support-invalid-mle.md) only for unknown backend strings. How should fitters surface invalid concrete inputs and solver failures while preserving traced execution?

## Considered Options

* Validate backend names at the public boundary, check concrete samples and report solver failure separately.
* Treat an unknown backend as JAX or hide a failed GH solve by continuing with the previous GIG.

## Decision Outcome

Chosen option: Concrete `fit` data must be non-empty and finite (`BatchEMFitter` and `IncrementalEMFitter`). A dense fit without a scatter prior warns when $n \le d$ for $n$ positive-weight observations in $d$ dimensions ([NB-06](../design/em_framework.md#scatter-support-e17)). A traced sample skips the check. `backend`, `e_step_backend`, and `m_step_backend` accept only `'jax'` and `'cpu'`; any other string raises `ValueError` at the public boundary (not inside a jitted Newton loop). `Gamma.from_expectation` rejects a concrete η unless it has length 2, is finite, has $E[X]>0$, and has $E[\log X] < \log E[X]$. A traced η skips that Jensen check. `EMResult.solver_failed` is separate from `diverged`. A non-finite subordinator after the M-step sets `solver_failed` and keeps the last finite model. On the Python loop, `SolverDidNotConverge` or `ValueError` does the same. A CPU GH warm GIG solve that raises either exception propagates to that handler, in both full and factor GH. Every other exception propagates out of EM. A finite GIG outside the clamp still falls back to the previous subordinator and is not a failure. NB-05 (2026-12-07, session-reported) removed the inner catch that had kept the previous GIG and let EM continue.

## Evidence and Later History

Silent NaN models and an unknown backend that meant JAX hid failed solves (2026-09-05 review, items 4.2, 4.3, 7.3, 7.4). The digamma loop stays unchecked so `jit` of a valid η still traces. [GH exception scope](../design/em_framework.md#gh-exception-scope-e17).
