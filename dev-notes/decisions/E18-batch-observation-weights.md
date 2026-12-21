---
id: "E18"
section: "EM and η-update rules"
order: 11
title: "Batch observation weights"
status: accepted
recorded: "2026-11-15"
decided: "2026-11-15"
authority: "Owner task, 2026-11-15, session-reported, no durable source"
reopen-when: "Reopen if frequency-weight uncertainty estimates need replicated counts, or if weighted online observations become a separate requested feature."
supersedes: []
superseded-by: []
---

# E18 — Batch observation weights

## Context and Problem Statement

How should observation weights affect a batch fit and its count-dependent update rules? The scope excludes incremental EM.

## Considered Options

* Normalize weights and pass the effective sample size to count-dependent rules.
* Use the sum of raw weights as the sample count. This would depend on weight units.

## Decision Outcome

Chosen option: Optional `sample_weight` normalized to sum to one; weighted sufficient statistics, conjugacy mean LL, centering, and initialization. Count-dependent eta rules receive $n_{\mathrm{eff}}=(\sum w)^2/\sum w^2$; relative `Shrinkage.tau` stays unchanged. `None` retains the original reductions. Incremental EM is unchanged.

## Evidence and Later History

Extends E3/E16/E17 without changing loop or backend selection. Owner task, 2026-11-15, session-reported, no durable source. [Scope, alternatives, evidence, reopening](../design/em_framework.md#weighted-batch-em-e18).
