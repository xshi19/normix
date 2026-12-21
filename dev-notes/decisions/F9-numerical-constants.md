---
id: "F9"
section: "Foundational"
order: 9
title: "Numerical constants"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# F9 — Numerical constants

## Context and Problem Statement

Numerical thresholds occur in multiple implementations. Where should their definitions live?

## Considered Options

* Keep the definitions together in `utils/constants.py`.
* Define numerical literals at individual call sites.

## Decision Outcome

Chosen option: Centralised in `utils/constants.py`

## Evidence and Later History

No scattered magic numbers
