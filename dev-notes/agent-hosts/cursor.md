# Cursor

Use the section linked from the active skill. The [shared review policy](../design/agent_instructions_design.md#external-review) governs external hand-offs.

For delegated inspections, use Cursor `Task` with `subagent_type: generalPurpose`, `readonly: true` and model `grok-4.7-xhigh`.
If that configuration is unavailable, report the missing capability. Do not silently substitute another model or claim completion.

## Explanations

Answer small questions directly. For a subsystem `how`, delegate investigation and explanation to one read-only agent.
Keep bulk file reads with that agent. A broad `why` may also use one read-only investigator.
Keep a single investigation per question.

## Comment review

For a large diff, delegate one read-only Comment Sicko review using the configuration above.
Give it the skill and diff. Wait for its report. Only the lead may apply authorized changes.

## Adversarial review

For the default `interrogate` tier, start three read-only reviewers in one message using the configuration above.
Give each the same contract and a different lens from the [reviewer template](../../.agents/skills/interrogate/references/reviewer-prompt.md).
Report each reviewer's lens, model and finding count. Attribute findings to the reviewers who raised them.

In the agreement map, mark agreement by at least two reviewers and list disagreements.
Agreement cannot establish correctness or replace independent cross-family review.
For escalation, prepare the external package without starting these reviewers.

## Visual delivery

Use chat LaTeX or the classic Markdown preview for math. Inline preview support varies.
Prefer Mermaid `flowchart`, `sequenceDiagram`, `stateDiagram`, `classDiagram`, `erDiagram` or `xychart` in chat.
Use HTML or a screenshot when a diagram must survive a thread switch.

On desktop, save local HTML under `/tmp/show-me/` when available. Use **Open in Browser** on the file.
Avoid pasting a `file://` URL into the omnibar. For local files, use the Mermaid UMD build.

On cloud agents, write HTML under `/opt/cursor/artifacts/` and PNGs under its `screenshots/` directory.
Render both desktop (1280 px) and mobile (390 px at 2× scale) views.
Embed the PNGs in the reply for desktop and iOS users. Include them in an authorized PR when relevant.
Use a bounded Chrome timeout. Virtual-time budgets can stall cloud captures.

```bash
timeout 60 google-chrome --headless=new --disable-gpu --hide-scrollbars \
  --timeout=20000 --window-size=1280,1800 \
  --screenshot=/opt/cursor/artifacts/screenshots/view-desktop.png \
  file:///opt/cursor/artifacts/view.html
```
