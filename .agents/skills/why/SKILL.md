---
name: why
description: >-
  Trace design choices, rejected alternatives and the origins of numerical thresholds.
  Use before reviving a removed mechanism or changing backend behavior.
  Use how for current behavior.
---

# Why

Investigate inline by default. Use one investigator without parallel searches.
For broad searches, follow the active host's instructions for [Codex](../../../dev-notes/agent-hosts/codex.md#explanations) or [Cursor](../../../dev-notes/agent-hosts/cursor.md#explanations).
Treat proposed explanations as hypotheses. Code structure alone cannot establish intent.

## Source order

Follow the sources in order until the record answers the question. Always complete the reversal check when applicable.

- Follow the ADR and rationale links in `dev-notes/design/design.md`.
- Find the topical design through `dev-notes/design/index.md`.
- Check earlier proposals in `dev-notes/archive/design/` and `dev-notes/archive/plans/`.
- Check `dev-notes/tech_notes/` for numerical evidence.
- Trace commits with `git log --follow -p` and `git blame`. Read the PR discussion and merged diff.
- Check the published rationale in `docs/design/`.

### Before proposing a reversal

Trace the removal commit and later replacements. Distinguish owner rejection, supersession and failed experiments.
Report the original reason, scope, authority and reopening conditions. Identify the assumption that changed.
An old implementation or unmerged proposal carries no current authority.

## Output

Name the question and decision. Cite ADR IDs, document sections, commits or PRs for each recorded claim.
When accounts conflict, compare dates and present both. Prefer the merged diff and final archived record over drafts.
Label inferences and explain their evidence. Qualify indirect claims and mark missing history or authority as unknown.
List the sources consulted, including unsuccessful searches. Name the sources you did not reach.
