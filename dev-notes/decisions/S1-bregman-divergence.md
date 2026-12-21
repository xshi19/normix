---
id: "S1"
section: "Solvers and Bessel"
order: 1
title: "Bregman divergence"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# S1 — Bregman divergence

## Context and Problem Statement

Should the optimizer require its objective to be an exponential-family log-partition?

## Considered Options

* Accept a generic function `f`.
* Require a `log_partition_fn`.

## Decision Outcome

Chosen option: Generic `f` (not `log_partition_fn`)

## Evidence and Later History

Decouple optimization from EFs — `solvers_and_bessel.md` § 1
