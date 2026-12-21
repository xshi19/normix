---
id: "BC4"
section: "Numerical boundaries"
order: 4
title: "Gamma mode"
status: accepted
recorded: "2026-12-13"
decided: "2026-12-13"
authority: "Xiang Shi (owner), 2026-12-13, session-reported, no durable source"
reopen-when: "Reopen if a public mode API requires an attained interior maximum."
supersedes: []
superseded-by: []
---

# BC4 — Gamma mode

## Context and Problem Statement

Where should the mode lie when a Gamma density peaks at the endpoint? The same convention applies on the GIG Gamma face.

## Considered Options

* Return zero by convention.
* Leave the open-support maximizer undefined.

## Decision Outcome

Chosen option: Return zero by endpoint convention for $0<\alpha\le1$, including the GIG Gamma face.

## Evidence and Later History

[Mode and grid seeds](../design/exponential_family.md#gamma-mode-bc4)
