---
name: how
description: >-
  Explain current behavior, subsystem architecture, placement, and layering.
  Use for walkthroughs, "how does X work?" and requests for architectural critique.
  Use why for motivation or design history.
---

# How

Use one investigator. Answer a narrow question inline.
For a subsystem, follow the active host's instructions for [Codex](../../../dev-notes/agent-hosts/codex.md#explanations) or [Cursor](../../../dev-notes/agent-hosts/cursor.md#explanations).
If the scope is unclear, state your interpretation and proceed.

## Explain output

Read the relevant topic from `dev-notes/design/index.md`, the layout in `dev-notes/ARCHITECTURE.md`, and published rationale in `docs/design/`.
Trace the actual code from the entry point to the result.
Explain the key types and data flow with file and function citations.
Point out traps such as traced fields, backend differences or evaluation of both `jnp.where` branches.
Use `show-me` for visual explanations. If the user requests simple wording, apply `unslop` after checking the full explanation.

## Critique mode

Only include a critique when the user asks for one. Keep the explanation self-contained and present it first.
Have the same investigator check abstraction costs, pytree access patterns, constructor validation, extensibility and consistency with sibling modules.
Cite the relevant ADRs from `dev-notes/design/design.md` for findings and dismissals.
Group findings under Act on, Consider, Noted or Dismissed.
