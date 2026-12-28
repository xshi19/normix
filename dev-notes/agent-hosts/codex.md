# Codex

Use the section linked from the active skill. The [shared review policy](../design/agent_instructions_design.md#external-review) governs external hand-offs.

## Explanations

For `how` and `why`, investigate and answer in this session.
Use the repository files and history available here. A second pass by the same model adds no independent reviewer.

## Comment review

For a large diff, request one `comment_sicko` reviewer by name.
Use the built-in `explorer` only if [the configured reviewer](../../.codex/agents/comment-sicko.toml) is unavailable.
Give it the diff, the skill and a report-only assignment. Wait for its report.

Keep the parent model and sandbox. The reviewer instructions alone cannot enforce read-only access.
For enforced read-only access, start from a read-only parent.

## Adversarial review

For the default `interrogate` pass, apply the relevant lenses sequentially with the host model.
Start the report with “Preliminary. One model. Not cross-family review.”
List the lenses checked and their findings. Omit reviewer counts, consensus claims and agreement maps.
For escalation, follow the shared hand-off procedure. Do not substitute additional local passes.

## Visual delivery

Put text views in the reply. Use a call tree, file tree, diff or pseudocode when diagram rendering is uncertain.
Use display math for equations. Prefer HTML for side-by-side formulas when the client cannot render inline math.
Write the HTML outside the repository in a writable location the user can open.
Prefer the session's artifact directory or `/tmp/show-me/` when accessible.
Return an ordinary Markdown link to the absolute file path.
