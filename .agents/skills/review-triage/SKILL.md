---
name: review-triage
description: "Triage code review findings before fixing them: require evidence tied to the contract, classify each finding, cap review-fix rounds, and record rejected or deferred items. Use when an AI or human reviewer reports findings on a change, before applying review fixes, or when review rounds keep adding work."
license: MIT
---

# Review Triage

Triage review findings before any fix. Reviewer output is a set of claims to check, not a list of changes to make.

## Evidence threshold

- Every finding cites the exact contract or spec clause, including its qualifiers and domain limits; the smallest public reproduction; and a real path to user impact.
- Label a finding `Blocker` only when it both violates the promised contract scope and has a concrete user-impact path. Otherwise lower its severity or mark it unconfirmed.
- A finding without a reproduction, or resting on behavior the contract does not promise, is an evidence gap, not a defect.
- Separate issues the change introduced from issues that were already there. Pre-existing issues are reported on their own and do not block the change unless the owner says so.

## Triage gate before fixing

- Do not feed raw reviewer output into fixes. First classify each finding as `real bug`, `contract ambiguity`, or `edge case / nit`.
- For each finding, recommend `accept`, `reject`, or `defer`, and estimate the diff size of the fix.
- On `contract ambiguity`, ask the owner or author which behavior the contract promises. Do not let a reviewer silently expand the contract.
- Fix only accepted findings, and keep each fix to the accepted scope.

## Round cap

- Allow at most 2 rounds of review followed by fixes.
- If substantive issues remain after 2 rounds, or a fix introduces a new mechanism or a regression, stop patching and re-audit the architecture or the premise of the change.
- Re-review only the diff since the last round. Do not reopen findings that were rejected or deferred unless there is new evidence.

## Complexity and diff-size alarm

- If addressing one review item needs a new mechanism, or noticeably bloats the module, reject that patch.
- Revisit the contract or the design instead of layering local workarounds. Report the tradeoff to the owner.

## Record decisions

- Record rejected and deferred findings with their rationale, in `decision-records` or in the PR notes, so later reviews do not raise them again without new evidence.
- Pair with `decision-records` to record rejected or deferred scope and contract boundaries.
- Pair with `numerical-review` for the evidence standard on numerical code.
