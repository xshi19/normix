---
id: "C4"
section: "Conventions"
order: 4
title: "Workflow skills (pstack adoption)"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "Revisit attachment placement if the shared installer gains an explicit overlay hook or host discovery rules change. Reopen the skill directory choice if either host stops scanning `.agents/skills/`."
supersedes: []
superseded-by: []
---

# C4 — Workflow skills (pstack adoption)

## Context and Problem Statement

Which engineering workflows should live in project skills, and where should local guidance for shared skills live?

## Considered Options

* Pin the shared skills and keep project guidance in separate attachments.
* The project retired the consolidated `principles` skill and in-repo model panels.

## Decision Outcome

Chosen option: `architect` (Phase B requires [independent external review](../design/agent_instructions_design.md#external-review)), `interrogate` (Cursor Grok 4.7 lens reviewers, independent synthesis for cross-family reviews), `how`/`why` (single-agent), `tdd`, `unslop` (+ registers), `figure-it-out`; pinned shared principles with project attachments in `dev-notes/skill-overlays/`; `reflect` merged into `agent-maintenance`

## Evidence and Later History

Survey and verdicts (archived): `../archive/references/pstack_skills_review.md`; learnings promoted to `agent_instructions_design.md`; remaining loops/orchestrator work: `../plans/loops_and_orchestration.md`. In-repo model panels are retired. The consolidated `principles` skill was superseded on 2026-11-04; [attachment decision and authority](../design/agent_instructions_design.md#attachment-decision-2026-11-04). Normix-owned skills live under `.agents/skills/` ([single skill directory](../design/agent_instructions_design.md#single-skill-directory-2026-11-04)).
