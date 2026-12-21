---
id: "S3"
section: "Solvers and Bessel"
order: 3
title: "Newton implementation"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# S3 — Newton implementation

## Context and Problem Statement

Newton minimization needs a caller-provided Hessian and a reusable JIT compilation. How should the solver provide both?

## Considered Options

* Implement the iteration with `lax.while_loop` and cache the compiled solver.
* Use a JAX library minimizer. None supports the required Hessian interface.

## Decision Outcome

Chosen option: Hand-rolled `lax.while_loop`; module-level JIT cache

## Evidence and Later History

No JAX library has Newton minimizer with custom Hessian
