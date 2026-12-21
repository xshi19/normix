---
id: "M4"
section: "Mixtures"
order: 4
title: "Factor analysis"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# M4 — Factor analysis

## Context and Problem Statement

Factor analysis uses ten complete-data statistics and Woodbury solves. Where does it belong in the mixture hierarchy?

## Considered Options

* Make the factor model a sibling of `NormalMixture`.
* Subclass `NormalMixture`.

## Decision Outcome

Chosen option: **Sibling** of `NormalMixture`, not subclass

## Evidence and Later History

10-stat complete data; Woodbury — `mixtures.md` § 6
