---
id: "E9"
section: "EM and η-update rules"
order: 9
title: "Sufficient statistics"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "Reopen only for an approved coordinate migration."
supersedes: []
superseded-by: []
---

# E9 — Sufficient statistics

## Context and Problem Statement

Mixtures and GIG expose moments in [different orders](../design/em_framework.md#gig-statistic-conversion). How can the conversion preserve both layouts?

## Considered Options

* Keep the statistics pytrees in theory order and convert at the GIG boundary.
* Reorder a public layout, which would change positional access.

## Decision Outcome

Chosen option: Pytree (`NormalMixtureEta`, `FactorMixtureStats`) in **theory order**; private GIG pack/unpack helpers in `fitting/eta.py`

## Evidence and Later History

First 6 fields shared across families. GIG arrays keep log/inverse/forward order; adapters preserve both contracts (Option C). `em_framework.md` § GIG statistic conversion
