---
id: "M1"
section: "Mixtures"
order: 1
title: "Mixture design"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# M1 — Mixture design

## Context and Problem Statement

The joint law has exponential-family structure that its marginal lacks. How should the API express that distinction?

## Considered Options

* Use separate joint and marginal classes.

## Decision Outcome

Chosen option: Joint + Marginal classes

## Evidence and Later History

Joint **is** an EF, marginal is not — `mixtures.md` § 1
