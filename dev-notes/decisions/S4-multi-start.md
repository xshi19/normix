---
id: "S4"
section: "Solvers and Bessel"
order: 4
title: "Multi-start"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# S4 — Multi-start

## Context and Problem Statement

A cold solve may need several seeds. How should each backend search them and choose a result?

## Considered Options

* Try ordered starts in JAX until a finite result converges, with a lowest-objective fallback.
* Evaluate all starts on the CPU path.

## Decision Outcome

Chosen option: Cached JAX `lax.while_loop`: ordered starts, first finite converged result; lowest finite objective if none converges. Python `for` over all CPU starts.

## Evidence and Later History

Avoid solving every seed after convergence; applies to Newton, L-BFGS and BFGS. [Cold-start evidence](../archive/investigations/2026-09-05/numerics-followup.md#round-5-cold-start-performance).
