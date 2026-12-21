---
id: "DEC-4"
section: "2026-07 review Phase 0 (DEC-1 … DEC-5)"
order: 4
title: "`finance/projection.py` placement (gates D4)"
status: accepted
recorded: "2026-07-20"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# DEC-4 — `finance/projection.py` placement (gates D4)

## Context and Problem Statement

The finance helper forwards directly to a projection method already available on the model. Which public entry point should remain?

## Considered Options

* Expose projection through `model.project(w)` alone.
* Keep the forwarding helper in `finance/projection.py`.

## Decision Outcome

Chosen option: **Delete** the module and `project_portfolio`; `model.project(w)` is the only spelling.

## Evidence and Later History

The function forwards to the method with zero added logic ("no wrapper that only forwards"). The finance plan's "start as a function, move into the core later" clause is resolved: `NormalMixture.project` landed in Phase D and is universally useful. Tutorials, user guide, tests, and `finance/__init__` update with D4 in roadmap Phase 6.
