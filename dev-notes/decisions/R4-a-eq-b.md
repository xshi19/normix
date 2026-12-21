---
id: "R4"
section: "Covariance regularisations (after each M-step)"
order: 4
title: "`'a_eq_b'`"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# R4 — `'a_eq_b'`

## Context and Problem Statement

How should the M-step rescale a model when the caller requests equal GIG rates? BC6 covers exact GH faces.

## Considered Options

* Equalize the positive rates along the same orbit and retain the family-specific cases.

## Decision Outcome

Chosen option: For positive rates, rescale GIG so $a = b = \sqrt{ab}$ (orbit invariant); NIG: $\mu_{IG} = 1$; no-op for VG / NInvG / MVN. See BC6 for exact GH faces.

## Evidence and Later History

`em_framework.md` § 5.2
