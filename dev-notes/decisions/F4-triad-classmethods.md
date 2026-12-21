---
id: "F4"
section: "Foundational"
order: 4
title: "Triad classmethods"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# F4 — Triad classmethods

## Context and Problem Statement

Solvers evaluate the log-partition and its first two derivatives at trial natural parameters. The CPU path needs the same operations.

## Considered Options

* Provide a triad of classmethods and a CPU counterpart.

## Decision Outcome

Chosen option: `_grad_log_partition`, `_hessian_log_partition`, plus CPU triad

## Evidence and Later History

`exponential_family.md` § 2
