---
name: interrogate
description: >-
  Challenge a diff or design on request or when changing normix/utils/bessel.py,
  GIG or GH solvers, the EM fitter or a custom JVP.
  Use for adversarial review, stress tests and requested cross-family review.
  Skip routine documentation or typing changes.
---

# Interrogate

Review the requested scope. Report a verdict without applying fixes.

## Scope and intent

Use the named files or `git diff master...HEAD` on a feature branch. Identify the base and reviewed revisions.
Include the surrounding class, its base and the numerical derivation or tech note.
State the user goal and its source. Cite the governing ADRs at the base revision and their topical rationale.
Include related unchanged decisions and relevant rejected alternatives.

Distinguish the proposed mechanism from the requirement. Record authority for contract changes or mark them unresolved.
A proposed ADR change cannot authorize itself.

Done when a reviewer can challenge the mechanism against the original constraints.

## Choose the review tier

Escalate changes to `normix/utils/bessel.py`, GIG or GH solvers, the EM fitter or any `@jax.custom_jvp` function.
Also escalate sign errors, incorrect Bessel steps and requests for cross-family review.
Prepare the [external review package](../../../dev-notes/design/agent_instructions_design.md#external-review). Include the evidence requirements below.

Do not spawn local reviewers on escalation. Stop at “ready for external review” until the independent synthesis returns.
Escalate the sketch or the diff once unless the user requests both.

For other reviews, fill the [reviewer template](references/reviewer-prompt.md) with the same intent and evidence for each lens.
Follow the active host’s [Codex](../../../dev-notes/agent-hosts/codex.md#adversarial-review) or [Cursor](../../../dev-notes/agent-hosts/cursor.md#adversarial-review) instructions.

Done when the review state identifies the checks run and any outstanding external review.

## Verify findings

Trace the public call path. Check mathematical claims against the derivation or cited reference.
For numerical work, apply [numerical-review](../numerical-review/SKILL.md) and the [project checks](../../../dev-notes/skill-overlays/principles.md#verification-and-refactoring).
For plans, run a prototype or probe the current tree.

Rerun every reported failure against the reviewed revision, even when only one lens found it.
Keep a finding only when your rerun demonstrates a violation of the goal or contract.
Merge duplicates by cause. Explain dismissals, including unavailable or unsuccessful reproductions. Cite any decision that resolves a dispute.

Done when each retained finding includes the command, inputs, script if needed, observed output and expected behavior with its source.

## Output

Report the revision, goal, constraints, proposed mechanism, authority and review state.
Separate test results, preliminary checks and independent review evidence.
Group findings under **Act on**, **Consider**, **Noted** and **Dismissed**. Explain user impact and tradeoffs.
The user decides what to merge. Move declined action items to **Noted**.
