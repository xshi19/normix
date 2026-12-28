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

Chosen option: Preserve functional comments. A large comment diff requires one read-only Comment Sicko reviewer. Follow the [Codex](../agent-hosts/codex.md#comment-review) or [Cursor](../agent-hosts/cursor.md#comment-review) instructions. Show-me on Codex uses a writable path and an ordinary link. Length caps live in `rule-authoring.mdc`. `figure-it-out` stays explicit-only.

## Evidence and Later History

`.agents/skills/no-comments/SKILL.md`; `.codex/agents/comment-sicko.toml`; `agent_instructions_design.md` § Host support. Subagents: https://learn.chatgpt.com/docs/agent-configuration/subagents

2026-12-27 clarification (project owner, session-reported, no durable source).
The owner approved separating host instructions from common review rules.
Keep reviewer selection and tool arguments in each host's instructions under [C4](C4-workflow-skills.md).
The large-diff threshold, protected comments and permission to apply edits remain common to both hosts.
