---
id: "E5"
section: "EM and η-update rules"
order: 5
title: "η-update rule abstraction"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# E5 — η-update rule abstraction

## Context and Problem Statement

Update rules range from affine combinations of statistics to predictors. How can a common interface accommodate both?

## Considered Options

* Give all rules a call interface and affine rules an additional weights method.

## Decision Outcome

Chosen option: Two layers: `EtaUpdateRule.__call__` + `AffineRule.weights`

## Evidence and Later History

Future ML-style predictors plug in; `em_framework.md` § 3
