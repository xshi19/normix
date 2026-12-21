---
id: "M6"
section: "Mixtures"
order: 6
title: "Parameter facade"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# M6 — Parameter facade

## Context and Problem Statement

How can callers replace parameters of an immutable mixture and access the parameters specific to its subordinator?

## Considered Options

* Expose `replace` on `NormalMixture` and forward subordinator parameters in each subclass.

## Decision Outcome

Chosen option: `replace(**)` on `NormalMixture`; subordinator forwarders per subclass

## Evidence and Later History

`mixtures.md` § 4
