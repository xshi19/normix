---
id: "E8"
section: "EM and η-update rules"
order: 8
title: "`Shrinkage`"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# E8 — `Shrinkage`

## Context and Problem Statement

How can a caller apply shrinkage to an existing update rule?

## Considered Options

* Wrap the rule in `Shrinkage`.
* The dedicated `ShrinkageUpdate` was replaced.

## Decision Outcome

Chosen option: Combinator wrapping any base rule (replaces `ShrinkageUpdate`)

## Evidence and Later History

`em_framework.md` § 4
