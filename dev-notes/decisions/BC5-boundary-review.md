---
id: "BC5"
section: "Numerical boundaries"
order: 5
title: "Boundary review"
status: accepted
recorded: "2026-12-13"
decided: "2026-12-13"
authority: "Xiang Shi (owner), 2026-12-13, session-reported, no durable source"
reopen-when: "Reopen if a shared skill covers those project-specific judgments."
supersedes: []
superseded-by: []
---

# BC5 — Boundary review

## Context and Problem Statement

Boundary reviews require project-specific checks of domains, approximations and derivatives. Where should reviewers find the procedure?

## Considered Options

* Keep one normix skill and point to it from both instruction files.
* Duplicate the review procedure across the instruction files.

## Decision Outcome

Chosen option: One normix-owned `normix-boundaries` skill with pointers in `AGENTS.md` and `REVIEW.md`.

## Evidence and Later History

[Enforcement and review](../design/exponential_family.md#boundary-review-bc5)
