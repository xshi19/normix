---
id: "F10"
section: "Foundational"
order: 10
title: "Module-level functions"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# F10 — Module-level functions

## Context and Problem Statement

Where should users find the operations that belong to a distribution?

## Considered Options

* Expose classmethods or staticmethods on the distribution.
* Expose module-level functions.

## Decision Outcome

Chosen option: **forbidden**; classmethods or staticmethods

## Evidence and Later History

Keeps the interface on the class
