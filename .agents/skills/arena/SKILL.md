---
name: arena
description: >-
  Prepare an independent comparison of design candidates when the user explicitly requests arena.
  Include the task, grounding, artifact shape and private evaluation criteria.
disable-model-invocation: true
---

# Arena

Use the [external review requirements](../../../dev-notes/design/agent_instructions_design.md#external-review).
Give each candidate the same goal, constraints, evidence and deliverable.
Reserve the rubric for evaluation. Keep independent proposals separate until synthesis.

Report “ready for external review” until the independent written synthesis covers the reviewed revision.
Record the chosen base, contributions, rejected alternatives and missing or substituted reviews.

## Numerical choices

A comparison can identify candidate solvers, backends or tolerances.
Use [benchmark evidence](../../../dev-notes/skill-overlays/principles.md#benchmark-evidence) to choose among candidates that satisfy the contract.
Reviewer agreement alone cannot establish accuracy or speed.
