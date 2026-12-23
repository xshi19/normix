---
id: "BC7"
section: "Numerical boundaries"
order: 7
title: "Boundary autodiff"
status: accepted
recorded: "unknown"
decided: "2026-12-19"
authority: "Xiang Shi (owner), 2026-12-19, session-reported, no durable source"
reopen-when: "Reopen BC7 if a public observable needs a different derivative domain or transformation guarantee."
supersedes: []
superseded-by: ["BC8"]
---

# BC7 — Boundary autodiff

## Context and Problem Statement

A correct value on a boundary face can still lose the derivative into the interior. Which derivatives must survive a change of formula?

## Considered Options

* Preserve tangential and inward derivatives in the original coordinates and check both differentiation modes.

## Decision Outcome

Chosen option: Preserve tangential and inward derivatives in the original coordinates. Check both differentiation modes through each supported order.

## Evidence and Later History

[Autodiff at distribution boundaries](../design/exponential_family.md#autodiff-at-distribution-boundaries-bc7)

On 2026-12-21, [BC8](BC8-divergent-pole-autodiff-scope.md) narrowed only the higher-order AD guarantee at divergent poles. All other BC7 clauses remain in force.
