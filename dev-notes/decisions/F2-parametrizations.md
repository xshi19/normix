---
id: "F2"
section: "Foundational"
order: 2
title: "Parametrizations"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# F2 — Parametrizations

## Context and Problem Statement

Classical, natural and expectation parameters describe the same family. How should callers construct a distribution from each form?

## Considered Options

* Give each distribution class a constructor for each parametrization.

## Decision Outcome

Chosen option: One class, three constructors

## Evidence and Later History

`from_classical`, `from_natural`, `from_expectation` — see `exponential_family.md`
