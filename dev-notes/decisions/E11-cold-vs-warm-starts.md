---
id: "E11"
section: "EM and η-update rules"
order: 12
title: "Cold vs warm η→θ"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# E11 — Cold vs warm η→θ

## Context and Problem Statement

An expectation inversion may start from a model or from the target alone. Which initial natural parameters should each path supply?

## Considered Options

* Use a cold start for the constructor and the current natural parameters for an instance fit.
* Use multiple cold starts for GIG.

## Decision Outcome

Chosen option: `from_expectation(theta0=None)` defaults to `jnp.zeros_like(eta)`; instance `fit` uses `natural_params()`

## Evidence and Later History

GIG overrides cold start with multistart
