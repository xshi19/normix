---
id: "BC3"
section: "Numerical boundaries"
order: 3
title: "Strict constructors"
status: accepted
recorded: "2026-12-13"
decided: "2026-12-13"
authority: "Xiang Shi (owner), 2026-12-13, session-reported, no durable source"
reopen-when: "Reopen with a valid parameter that cannot be preserved or an explicit change to the fitting objective."
supersedes: ["F6"]
superseded-by: []
---

# BC3 — Strict constructors

## Context and Problem Statement

A constructor clamp can change the requested distribution. This replaces the clamp clause of [F6](F6-constraints.md) and leaves EF-06 in force.

## Considered Options

* Preserve valid parameters, reject invalid ones and apply model bounds during fitting.
* Clamp parameters in constructors, as specified for unmigrated paths.

## Decision Outcome

Chosen option: Supersedes the F6 clamp clause. Preserve valid values exactly. Reject invalid inputs eagerly or with traced `eqx.error_if`. Model bounds belong in the M-step with binding counts.

## Evidence and Later History

[Scope and transition](../design/exponential_family.md#constructor-constraints-bc3)
