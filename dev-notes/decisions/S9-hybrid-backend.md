---
id: "S9"
section: "Solvers and Bessel"
order: 9
title: "Hybrid backend"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "Reopen automatic offload only if Xiang says so. Revisit the masked loop only with evidence that it compiles and finishes."
supersedes: []
superseded-by: []
---

# S9 — Hybrid backend

## Context and Problem Statement

Callers choose where JAX runs. Which calculations can use CPU routines, and how should callers request that path?

## Considered Options

* Make the hybrid path explicit and preserve device placement on the JAX path.
* Automatic offload was rejected. The separate masked-loop experiment was inconclusive.

## Decision Outcome

Chosen option: Explicit `backend='cpu'` hybrid; `backend='jax'` preserves caller-selected JAX execution

## Evidence and Later History

Quad forms stay in JAX; the selected CPU path handles Bessel and GIG inversion. CPU E-step under S10 is ~18× slower than AMOS `kve` on $N=2552$; Newton iterations / LL do not regress. `_fit_defaults` changes belong to DEC-3. [Superseded `kve` callback; rejected #141 offload; masked-loop timeout](../design/solvers_and_bessel.md#s9-backend-decisions). TFP rejection is S8.
