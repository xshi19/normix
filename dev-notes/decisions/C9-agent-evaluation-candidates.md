---
id: "C9"
section: "Conventions"
order: 9
title: "Agent evaluation candidates"
status: accepted
recorded: "2026-12-28"
decided: "2026-12-28"
authority: "Project owner, 2026-12-28, session-reported, no durable source"
reopen-when: "Revisit if case selection misses recurring errors or fills the evaluation set with duplicate tasks."
supersedes: []
superseded-by: []
---

# C9 — Agent evaluation candidates

## Context and Problem Statement

How should a lesson from a real mistake survive changes to the model or its instructions?

## Considered Options

* Consider a repeatable agent evaluation when a mistake reveals a useful decision.
* Add a permanent instruction for every mistake. Not selected because unrelated tasks would bear the cost.
* Require several occurrences before considering a case. Not selected because a single failure can expose a consequential decision.

## Decision Outcome

Chosen option: When a real mistake teaches a lesson, consider turning it into a repeatable agent evaluation. A candidate can be redundant or unsuitable.

## Evidence and Later History

The project owner endorsed this principle on 2026-12-28. See [learning from verified mistakes](../design/agent_instructions_design.md#learning-from-verified-mistakes).

The endorsement covers considering a case. It does not approve a specific task, scoring threshold or change to a product contract.
