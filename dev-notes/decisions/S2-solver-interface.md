---
id: "S2"
section: "Solvers and Bessel"
order: 2
title: "Solver interface"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "Reopen with a change to the solver interface."
supersedes: []
superseded-by: []
---

# S2 — Solver interface

## Context and Problem Statement

The optimizer can transform variables to enforce bounds. Which coordinates should distributions use for derivatives, including on retries?

## Considered Options

* Supply the gradient and Hessian in natural coordinates and let the solver apply the chain rule.

## Decision Outcome

Chosen option: `grad_fn` + `hess_fn` (both θ-space) — solver applies chain rule

## Evidence and Later History

Distributions never see φ-space. All CPU starts, including the final retry, retain both callbacks; [audit regression](../design/solvers_and_bessel.md#multistart-retry-callbacks-s2).
