---
id: "S6"
section: "Solvers and Bessel"
order: 6
title: "`BregmanResult` typing"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# S6 — `BregmanResult` typing

## Context and Problem Statement

The scalar fields of `BregmanResult` must pass through a `lax.scan` carry. How narrowly can their types be specified?

## Considered Options

* Allow `Any` for those scalar fields.

## Decision Outcome

Chosen option: Loose `Any` for scalars

## Evidence and Later History

Survives `lax.scan` carries
