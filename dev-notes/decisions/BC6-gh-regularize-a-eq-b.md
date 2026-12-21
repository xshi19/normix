---
id: "BC6"
section: "Numerical boundaries"
order: 6
title: "GH `regularize_a_eq_b`"
status: accepted
recorded: "2026-12-13"
decided: "2026-12-13"
authority: "Xiang Shi (owner), 2026-12-13, session-reported, no durable source"
reopen-when: "Reopen if regularization must report an unattainable target explicitly or the EM call contract changes."
supersedes: []
superseded-by: []
---

# BC6 — GH `regularize_a_eq_b`

## Context and Problem Statement

The R4 rescaling assumes positive GIG rates. What should GH do on a face where one rate vanishes?

## Considered Options

* Leave the model unchanged on either exact face.
* Raise on unattainable targets or clip a rate. Either interrupts EM or changes the law.

## Decision Outcome

Chosen option: Extend R4 on exact faces. Return the model unchanged when one rate is zero. Implementation pending B3.

## Evidence and Later History

[Rescaling on faces](../design/em_framework.md#gh-faces-bc6)
