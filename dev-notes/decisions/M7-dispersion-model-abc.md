---
id: "M7"
section: "Mixtures"
order: 7
title: "`DispersionModel` ABC"
status: proposed
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "When at least three dispersion storage variants are needed."
supersedes: []
superseded-by: []
---

# M7 — `DispersionModel` ABC

## Context and Problem Statement

Dense and factor models use different dispersion storage. Would a shared abstract base class help with the [two current variants](../design/mixtures.md#65-why-not-a-dispersionmodel-abc-yet)?

## Considered Options

* Introduce a `DispersionModel` ABC for both variants.
* Defer the abstraction and keep the two implementations separate.

## Decision Outcome

Chosen option: **deferred**

## Evidence and Later History

Only two storage variants today — `mixtures.md` § 6.5
