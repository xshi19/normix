---
name: decision-records
description: "Record an architecture decision: the choice, rejected or inconclusive alternatives, who had authority, and when to reopen it. Also find the record that already governs a design. Use when writing an ADR, preserving an alternative that was not selected, or checking prior decisions before a design change."
license: MIT
---

# Decision Records (ADR)

## Before proposing a design change

- Search canonical decisions and topical rationale by subsystem, mechanism, and synonyms; follow supersession links, scope, and reopening conditions. Recency does not confer authority; obsolete history is not a veto.
- If pstack is installed, run `why` first when asked why a formula or design was chosen to find the existing record.
- An accepted record binds new work; a proposed one does not. When a record is only partly superseded, its unreplaced scope stays binding until that scope is itself superseded. If a change conflicts with an accepted record, name the conflict: follow the record, or propose a replacement and wait for the responsible authority. Never silently violate or override it.
- Before opening or finalizing a PR that changes architecture, check the records for each touched subsystem or domain.

## Format

- Reuse the repository's existing format, frontmatter, and index. If none exists, use `docs/decisions/NNNN-short-title.md`, a small index, and [references/template.md](references/template.md), which follows the [MADR 4.0](https://adr.github.io/madr/) minimal template with lightweight YAML frontmatter; otherwise skip the template.
- One decision per file. Keep each record short and link long derivations, benchmarks, or measurements instead of pasting them.
- Preserve significant rejected and inconclusive alternatives even when nothing lands. Routine edits without enduring rationale need no record.

## Content and authority

- Keep scope, reason, authority by role/source, and reopening conditions explicit. Separate recording, decision, and evidence dates; unknowns stay unknown. Measurements need revision, conditions, and a reproducible artifact.
- Accept, reject, retire, or supersede only with explicit responsible-authority evidence. A PR, merge, passing checks, or edited record alone supplies none; explicit approval within a PR can.
- Reuse authorization already given. For a current conversation decision, record role/date and `session-reported, no durable source`. A report of an earlier decision stays unconfirmed until authority is established; the drafter is not automatically the decision-maker.
- Distinguish `chosen`, `rejected`, `not selected`, `inconclusive`, and `superseded` alternatives. Record why, dated evidence, and reconsideration conditions. A timeout does not refute an approach; an empirical result does not authorize a decision.

## Superseding

- An accepted constraint remains active while its replacement is proposed. After explicit acceptance, link both records: `supersedes` in the new one and `superseded-by` in the old one. Mark the old one superseded with date/source, state any unreplaced scope, and update the index. Never delete a record.
- Correct typos and links in place; date later evidence as addenda. Preserve original rationale and make current status, scope, alternatives, and reopening conditions discoverable.

## Check

- If the repository has an ADR linter or check command, run it after writing or editing a record and fix structural, link, and supersession issues before finishing.
