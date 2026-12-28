---
name: capture-eval
description: >-
  Turn a verified mistake, correction or near miss into a candidate agent evaluation during a retrospective or on request.
  Use for reusable decision errors. Skip unverified review claims and routine product test writing.
---

# Capture an evaluation candidate

Apply [C9](../../../dev-notes/decisions/C9-agent-evaluation-candidates.md) after verifying the incident.
One example can justify a candidate. Keep the product regression test and the original task in scope.

## Decide what to capture

- Identify the decision the agent faced and the information available at that point.
- Separate the observed failure from any suspected cause. Check the applicable contract and authority at that revision.
- Ask what a future agent could plausibly get wrong even with the regression test in place.
- If nothing distinguishes a good response from a bad one, skip the candidate. State the reason on request.
- If a case already covers this decision, suggest a variant. Mark duplicate checks as unknown when the catalog is unavailable.

## Prepare a private handoff

Use the [candidate template](references/candidate.md). Separate the task from the evaluator's evidence.
Preserve necessary user constraints. Remove hindsight, solution hints, private data and identifying details from the task.
A public incident is a regression case. Changing constants alone cannot make it a secret holdout.

Give the maintainer the draft in the conversation unless they specify a private destination.
Keep cases, hidden checks and reference solutions outside the evaluated repository.
Do not publish, change acceptance criteria or claim adoption from this workflow.

Done when a reviewer can reconstruct the decision, distinguish success from failure and identify missing evidence.
