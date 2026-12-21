---
id: "S7"
index-label: "S7 (D4)"
section: "Solvers and Bessel"
order: 7
title: "`jaxopt` migration"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "When JAXopt breaks."
supersedes: []
superseded-by: []
---

# S7 — `jaxopt` migration

## Context and Problem Statement

Upstream maintenance ended while normix still needs JAX-native quasi-Newton solvers. When should the project [migrate](../design/exponential_family.md#42-d4--keep-jaxopt-for-now)?

## Considered Options

* Retain JAXopt for L-BFGS and BFGS.
* Migrate to a replacement implementation.

## Decision Outcome

Chosen option: Keep JAXopt for JAX-native L-BFGS and BFGS.

## Evidence and Later History

Upstream ended maintenance. The import filter suppresses its maintenance warning. For the migration options see `exponential_family.md` § 4.2
