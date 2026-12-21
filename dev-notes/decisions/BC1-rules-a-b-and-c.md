---
id: "BC1"
section: "Numerical boundaries"
order: 1
title: "Rules A, B and C"
status: accepted
recorded: "2026-12-13"
decided: "2026-12-13"
authority: "Xiang Shi (owner), 2026-12-13, session-reported, no durable source"
reopen-when: "Reopen BC1 if an observable needs a different domain or a demonstrated error bound conflicts with the stated budget."
supersedes: []
superseded-by: []
---

# BC1 — Rules A, B and C

## Context and Problem Statement

Which inputs may a boundary formula change, and how should it distinguish a missing moment from an invalid law? The baseline applies while repair PRs migrate existing implementations.

## Considered Options

* Preserve the inputs, bound each approximation and classify the original parameters once.

## Decision Outcome

Chosen option: Preserve inputs. Bound each asymptotic switch and derivative. Classify the original parameters once. For finite off-domain parameters, $\psi=+\infty$ and normalized moments and Fisher entries are NaN. MD1 stands.

## Evidence and Later History

[Contract, evidence and alternatives](../design/exponential_family.md#numerical-boundary-contract-bc1)
