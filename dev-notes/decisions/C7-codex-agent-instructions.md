---
id: "C7"
section: "Conventions"
order: 7
title: "Codex follow-up on agent instructions"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# C7 — Codex follow-up on agent instructions

## Context and Problem Statement

How should Codex handle large comment reviews, visual artifacts and explicit skill invocation alongside Cursor?

## Considered Options

* Protect functional comments, use one read-only reviewer for large diffs and deliver visual artifacts by link.

## Decision Outcome

Chosen option: Functional comments are never delete candidates. A large comment diff uses one read-only Comment Sicko reviewer (Cursor `Task` + `grok-4.7-xhigh`; Codex agent `comment_sicko`, parent model, parent sandbox). Show-me on Codex uses a writable path and an ordinary link. Length caps live in `rule-authoring.mdc`. `figure-it-out` stays explicit-only.

## Evidence and Later History

`.agents/skills/no-comments/SKILL.md`; `.codex/agents/comment-sicko.toml`; `agent_instructions_design.md` § Host support. Subagents: https://learn.chatgpt.com/docs/agent-configuration/subagents
