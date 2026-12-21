---
id: "C5"
section: "Conventions"
order: 5
title: "Visual explanation skill (humanlayer `show-me`)"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# C5 — Visual explanation skill (humanlayer `show-me`)

## Context and Problem Statement

How should `show-me` deliver a visual explanation, and where should a durable artifact live? C7 covers Codex delivery.

## Considered Options

* Choose the smallest useful view and promote durable material to the appropriate documentation tree.
* Use HTML only when simpler views are insufficient.

## Decision Outcome

Chosen option: Adapted `show-me` skill: smallest-view hierarchy; HTML last resort; Cursor-aware delivery (desktop Open in Browser, cloud screenshot bridge, no iOS HTML). Conversation-scoped artifacts — promote to `docs/` or `dev-notes/` if they should last. Codex delivery is C7.

## Evidence and Later History

Survey: `../references/humanlayer_skills_review.md`; skill: `.agents/skills/show-me/`; control-loop harvest: `../plans/loops_and_orchestration.md`
