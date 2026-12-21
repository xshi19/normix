---
id: "C6"
section: "Conventions"
order: 6
title: "JAX version for this repo"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "Bump the constraints on a deliberate upgrade."
supersedes: []
superseded-by: []
---

# C6 — JAX version for this repo

## Context and Problem Statement

Dependency resolution can move the development and benchmark environments to a different JAX release. How should the project control upgrades?

## Considered Options

* Constrain JAX and jaxlib in uv while retaining the published lower bound.
* Put the version in the ASV matrix.

## Decision Outcome

Chosen option: uv `constraint-dependencies`: `jax==0.9.1`, `jaxlib==0.9.1`. Published dep stays `jax>=0.4.38`.

## Evidence and Later History

Stops `uv lock --upgrade` / ASV from silently moving JAX. Not an ASV `matrix.req` axis. Bump the constraints on a deliberate upgrade. `../archive/plans/asv_benchmarking.md`
