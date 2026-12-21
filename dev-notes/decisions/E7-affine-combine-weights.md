---
id: "E7"
section: "EM and η-update rules"
order: 7
title: "`affine_combine` weight forms"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# E7 — `affine_combine` weight forms

## Context and Problem Statement

An affine update can apply to a whole statistic, to individual fields or through a linear operator. Which weights should it accept?

## Considered Options

* Accept scalars, matching pytrees and callables.

## Decision Outcome

Chosen option: scalar / stats-shape pytree / callable

## Evidence and Later History

Per-field shrinkage, custom linear ops; `em_framework.md` § 3.1
