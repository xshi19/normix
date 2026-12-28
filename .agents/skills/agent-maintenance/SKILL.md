---
name: agent-maintenance
description: >-
  Maintain or audit normix docs, rules and skills. Use for new modules,
  distributions, constants or decisions, stale guidance, conflicting rules
  and requests to reflect after a long or corrective session.
---

# Agent Maintenance

Read the target and related files first. Follow the applicable `maintain-*.mdc` rule in `.cursor/rules/`.
Check existing entries for stale advice. Link to each fact at its source.
See [agent instructions design](../../../dev-notes/design/agent_instructions_design.md) for ownership.
Use [unslop](../unslop/SKILL.md) for prose.

## Triggers

### New Module or File Added Under `normix/`

Update the module tree in `dev-notes/ARCHITECTURE.md`.
Change the `AGENTS.md` context map only for new work areas or changed routes.
For distributions, also follow the checklist below.

### New Distribution Added

- Add a short catalog entry to `.cursor/rules/project-overview.mdc`.
- Update the module tree and storage table in `dev-notes/ARCHITECTURE.md`.
- Record any new [design decision](#design-decision-made).
- Add tests under `tests/` per `.cursor/rules/testing-guidelines.mdc`.
- Add a page under `docs/distributions/`. Link it from `docs/distributions/index.md`.
- Add an `automodule` block in `docs/api/distributions.rst`.
- Add missing derivations to `docs/theory/`. Put public worked examples in `docs/tutorials/`.
- Reserve `notebooks/` for private studies. Follow `.cursor/rules/notebook-guidelines.mdc`.

### Editing Published Docs (Tutorials / Theory / Design / User Guide)

Follow `.cursor/rules/docs-cross-links.mdc` and the relevant theory or design maintenance rule.
Cite papers, algorithms, asymptotics, samplers and risk measures via `{ref}`.
Add missing bibliography keys to `docs/references.md`.
Link each package's first prose mention to its official docs.
Check names against the implementation, especially TDR and Multi-Cycle ECM.
Keep `dev-notes/` links out of public docs, README and docstrings. Promote public material to `docs/` first.

### New Numerical Constant

Define the value in `normix/utils/constants.py`. Update the constants table in `dev-notes/ARCHITECTURE.md`.

### Design Decision Made

Read [decision-records](../decision-records/SKILL.md) and the [normix attachment](../../../dev-notes/skill-overlays/decision-records.md).
Edit the governing ADR under `dev-notes/decisions/`.
Record rejected or inconclusive alternatives even if no implementation lands.
Keep accepted constraints in force while replacements remain proposals.

Regenerate the `dev-notes/design/design.md` index per the attachment.
Update the topical rationale per `.cursor/rules/maintain-design-docs.mdc`.
Update `dev-notes/ARCHITECTURE.md` for structural changes, `docs/design/` for public rationale and `.cursor/rules/` for coding constraints.

### Agent Makes a Recurring Mistake

Require evidence of at least two occurrences. If a rule failed to prevent recurrence, strengthen enforcement.
Choose the first mechanism that prevents the mistake.

- **Architecture.** Remove invalid paths through ownership, boundaries or a single source of truth.
- **Types.** Make the invalid state impossible to express.
- **Lint.** Name the supported alternative in the diagnostic.
- **Behavior tests.** Verify the public contract across internal refactors.
- **Guidance.** Reserve rules and skills for decisions that require judgment.

Prove each new check rejects a real past mistake and accepts the correction.
Record the evidence, chosen mechanism and why stronger options failed or did not fit.

### Advancing a Plan Phase

Update the plan under `dev-notes/plans/`. Move completed plans to `dev-notes/archive/plans/`.
If modules change, update `dev-notes/ARCHITECTURE.md`.

### New Multi-Step Workflow Identified

Check existing skills first. Add a skill only for a complex workflow or one that recurs more than three times.
Follow `.cursor/rules/maintain-skills.mdc`. Keep pinned copies intact. Put local additions in `dev-notes/skill-overlays/`.

### Rule Growing Beyond ~150 Lines

Split the rule or move details to `dev-notes/`. Keep implementation details out of rules.
Update the rules table in `.cursor/rules/maintain-cursor-rules.mdc`.

### Rules May Be Contradicting

Read all files under `.cursor/rules/`. Check conflicts against explicit user decisions and accepted ADRs.
Check dates and supersession links. Recency alone confers no authority.
Report unresolved conflicts. Replace duplicate guidance with pointers.

### After a Long or Corrective Session (Reflect)

Reflect on request, after a complex reusable task, or after user corrections or dead ends. Skip trivial sessions.
Identify repeated corrections, successful alternatives and missing, stale or untriggered guidance.
Separate observed failures from inferred causes and unverified reviews.
For a verified mistake, use [capture-eval](../capture-eval/SKILL.md) to consider a repeatable agent evaluation.
Apply the [enforcement order](#agent-makes-a-recurring-mistake) before adding prose.
Route each lesson to its trigger above. List accepted and rejected proposals with reasons for exclusions.
Apply proposed rule or skill edits only with user approval.
