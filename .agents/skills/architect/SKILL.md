---
name: architect
description: >-
  Design types, interfaces and module boundaries before structural changes.
  Use for explicit design requests or changes to backend selection, device placement or transformation guarantees.
  Skip routine implementations that preserve these contracts.
---

# Architect

A stable signature can hide a new execution contract. Check what changes for callers before writing code.

## Phase A: Ground

Trace callers and data flow through the affected code and [architecture](../../../dev-notes/ARCHITECTURE.md).
Use the [index](../../../dev-notes/design/design.md) to find governing ADRs, related decisions and [topical rationale](../../../dev-notes/design/index.md).
For ownership, layering or execution changes, use [why](../why/SKILL.md) to recover rejected alternatives and reopening conditions.
Separate performance targets from required behavior. Record the user goal, constraints, evidence and any authority to revise them.

Done when the brief identifies each applicable decision and flags unresolved changes.

## Phase B: Sketch and hand off

Prepare the [external review package](../../../dev-notes/design/agent_instructions_design.md#external-review) with the Phase A evidence.
Ask for distinct designs grounded in real call sites. Compare state ownership, supported paths and what callers must know.
Do not run candidates locally. Stop at “ready for external review” until the independent written synthesis returns.

Done when the package includes the design task, both templates and a private rubric.

## Phase C: Agree

Present the returned synthesis and proposed decision changes before implementation.
For additional scrutiny of a high-risk sketch, use [interrogate](../interrogate/SKILL.md).
Reuse existing authorization. Ask only about unresolved changes to the contract.

Done when user authorization covers the design and any contract changes.

## Phase D: Implement and record

Replace the sketch’s `NotImplementedError` bodies. Surface deviations and resolve them against the agreed caller requirements.
Benchmark numerical choices only among candidates that preserve those requirements.
Follow [decision-records](../decision-records/SKILL.md) and its [project notes](../../../dev-notes/skill-overlays/decision-records.md).
Record rejected alternatives in the rationale. Update public design docs when users need the reasoning.

Done when the implementation matches the agreement and the ADR, generated index and rationale agree.

## Phase E: Revisit a failing design

Watch for repeated workarounds, duplicated state or callers that must know internal rules.
Mathematical edge cases alone do not justify a redesign.
Return to Phase A with evidence from implementation. Remove unnecessary structure before repeating Phase B.

Done when the revised sketch resolves the repeated failure with less complexity.
