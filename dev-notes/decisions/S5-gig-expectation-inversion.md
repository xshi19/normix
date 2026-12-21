---
id: "S5"
section: "Solvers and Bessel"
order: 5
title: "GIG η→θ"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "Reopen automatic offload only if Xiang says so. Revisit the masked loop only with evidence that it compiles and finishes."
supersedes: []
superseded-by: []
---

# S5 — GIG η→θ

## Context and Problem Statement

GIG expectation coordinates have different scales. How should inversion handle initial guesses and execution placement while preserving JAX tracing? See the [backend alternatives](../design/solvers_and_bessel.md#s9-backend-decisions).

## Considered Options

* Rescale the target and use backend-specific warm and cold starts.
* Offload the accelerator solve through `pure_callback`. Rejected.
* Use a masked `fori_loop` for multistart. The timeout was inconclusive.
* The `cpu_legacy` route was superseded.

## Decision Outcome

Chosen option: η-rescaled; constructor defaults to `jax/newton`, with cached warm starts and an interior InverseGaussian seed first for cold starts. CPU cold starts use L-BFGS-B.

## Evidence and Later History

Balance moment units before inversion. JAX cold starts preserve S11 traceability without evaluating all 15 seeds. Execution placement follows S9. Rejected: accelerator `pure_callback` offload ([PR #141](https://github.com/xshi19/normix/pull/141) [closing comment](https://github.com/xshi19/normix/pull/141#issuecomment-6297078498)). Masked `fori_loop` multistart (`perf/gig-gpu-latency-b`, same PR body) timed out; inconclusive. Current multistart is `lax.while_loop`. Supersedes `cpu_legacy` through `normix_numpy` (`cd32363`, removed in `6e650ae`; [PR #16](https://github.com/xshi19/normix/pull/16), [PR #22](https://github.com/xshi19/normix/pull/22)). The JAX GIG solve jaxpr must contain no host-callback primitives. `tests/test_no_host_callbacks.py` enforces that ([PR #149](https://github.com/xshi19/normix/pull/149), `b90c2c5`). `solvers_and_bessel.md` § 2.2 and § 4.1.
