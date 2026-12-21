---
id: "C3"
section: "Conventions"
order: 3
title: "Sufficient statistics field naming"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# C3 — Sufficient statistics field naming

## Context and Problem Statement

Sufficient statistics have different shapes and must support pytree operations. How should callers identify individual moments?

## Considered Options

* Name each field for its expectation and keep the fields in theory order.

## Decision Outcome

Chosen option: descriptive (`E_inv_Y`, `E_X_inv_Y`, …) in theory order

## Evidence and Later History

Heterogeneous shapes, `tree.map` works naturally
