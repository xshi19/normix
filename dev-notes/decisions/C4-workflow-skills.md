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
* Share each workflow and separate host instructions, or maintain a copy of each workflow for each host.
* The project retired the consolidated `principles` skill and in-repo model panels.

## Decision Outcome

Chosen option: Share workflow skills across hosts with separate [execution instructions](../design/agent_instructions_design.md#host-support). `architect` Phase B and escalated `interrogate` reviews require [independent external synthesis](../design/agent_instructions_design.md#external-review). Use one investigator for `how` and `why`. Keep `tdd`, `unslop` and `figure-it-out` as separate skills. Reflection belongs in `agent-maintenance`. Project attachments to pinned skills live in `dev-notes/skill-overlays/`.

## Evidence and Later History

Survey and verdicts (archived): `../archive/references/pstack_skills_review.md`; learnings promoted to `agent_instructions_design.md`; remaining loops/orchestrator work: `../plans/loops_and_orchestration.md`. In-repo model panels are retired. The consolidated `principles` skill was superseded on 2026-11-04; [attachment decision and authority](../design/agent_instructions_design.md#attachment-decision-2026-11-04). Normix-owned skills live under `.agents/skills/` ([single skill directory](../design/agent_instructions_design.md#single-skill-directory-2026-11-04)).

2026-12-27 clarification (project owner, session-reported, no durable source).
The owner approved shared workflows with Codex as the primary host and Cursor desktop as backup.
Separate copies of each skill would let evidence requirements diverge between hosts.
Move reviewer settings out of individual skills so one host can change its tools without changing the other.
The [Cursor review](../agent-hosts/cursor.md#adversarial-review) still uses three distinct lenses.
The [Codex pass](../agent-hosts/codex.md#adversarial-review) stays preliminary.
Neither local procedure satisfies the independent review requirement.
