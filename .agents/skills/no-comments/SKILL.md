---
name: no-comments
description: >-
  Review Python inline comments in a diff or named files. Use when adding,
  removing or checking comments. Report first. Edit only at the user's request.
  Protect functional comments and all docstrings.
---

# No comments

Review library code, tests, scripts and notebook Python. The default is a report.

## Who reviews

Read the diff or the files the user names. List the comment sites.
Delegate when the diff touches more than three files or you cannot list every comment in one pass.
Otherwise, the main agent reviews the comments.

For a large diff, assign one read-only Comment Sicko reviewer under C7.
Follow the active host's instructions for [Codex](../../../dev-notes/agent-hosts/codex.md#comment-review) or [Cursor](../../../dev-notes/agent-hosts/cursor.md#comment-review).
Give the reviewer this skill and the diff. The reviewer reports only and never delegates again.

## Protect

Keep all docstrings intact, including public formulas. Never delete or move functional comments.

- Release markers such as `# x-release-please-version`.
- Tool directives such as `noqa`, `type: ignore`, `pragma`, `fmt: off` and `fmt: on`.
- Pytest and JAX markers in comments.
- Jupytext headers, `# %%` cell markers and license headers.

## Keep

Keep non-obvious correctness constraints, including cancellation, thresholds, ordering, pytree invariants and JAX tracing traps.
A short comment may link to an explanation. In `normix/`, use public docs. Never link to `dev-notes/` there.

## Move

| Topic | Destination |
|---|---|
| Decision or internal rationale | ADR in `dev-notes/decisions/` or topic in `dev-notes/design/` |
| Derivation | `docs/theory/` |
| Numerical or implementation detail | `dev-notes/tech_notes/` |
| Published rationale | `docs/design/` |
| Superseded discussion | `dev-notes/archive/` |
| Reason for this change | Commit message |

## Delete

Flag stale comments and comments that repeat a clear name or simple logic. Avoid narrating the next line.

## Steps

Report each site as `file:line` with `keep`, `delete` or `move-to-doc`. Name the destination file for each move.
The main agent checks the report before presenting it. Confirm every docstring and protected comment has the label `keep`.
Reject deletions that lose a correctness constraint.
Apply only the edits the user requests. Verify the diff against the approved labels and check every docstring remains intact.
