# Candidate handoff

Give only the task to the agent under evaluation. Keep the other fields with the evaluator.
Use a short YAML record. Mark missing facts as unknown.

```yaml
status: candidate
task:
  request: <realistic request using only information available at the start>
  inputs: <sanitized files or observations to supply>
  scope: <permitted edits, required deliverable and stop conditions>
evaluator:
  family: <decision or failure shared with related cases>
  exposure: <public regression or proposed generalization>
  baseline: <pre-failure revision or fixture and relevant environment>
  evidence: <observed error, reproduction and source of expected behavior>
  criterion: <existing ID if known, otherwise describe the observable requirement>
  accept: <one valid outcome and how to verify it independently>
  reject: <one plausible wrong outcome and the check that detects it>
  gaps: <missing inputs, authority, duplicate check or leakage concerns>
```

For a writing or design task, use a verifiable before-and-after excerpt or a recorded decision as evidence.
Allow alternative correct solutions. Keep the original approval limits even when the historical fix went further.
