# decision-records: normix attachment

Read this file with [`decision-records`](../../.agents/skills/decision-records/SKILL.md).

## Layout

- One record per decision: `dev-notes/decisions/<ID>-<slug>.md`, following the skill's [`references/template.md`](../../.agents/skills/decision-records/references/template.md).
- Keep the existing prefixed IDs (`F6`, `BC7`, `E17`, `FIN-3`, `S2`, `DEC-1`, ...). A new decision takes the next free number under its prefix. Never reuse or renumber an ID.
- Quote every ID in `supersedes` and `superseded-by`, for example `["E16"]`.
- `recorded` is the date the record file was written. `decided` is the decision date stated in the source; write `unknown` when the source gives none. Git history dates are commit dates, not decision dates.
- Relative links inside a record resolve from `dev-notes/decisions/`.
- The generator reads `section`, `order`, `title`, and the optional `index-label` from each record, the Choice cell from the line after `Chosen option:`, and the Why / Detail cell from the first paragraph under `## Evidence and Later History`. Keep both cells on one line.

## Index

`dev-notes/design/design.md` is the generated index. Its decision tables keep the original columns; the Decision cell of each row links to its record. Edit the records, then regenerate:

```bash
uv run --frozen python scripts/generate_adr_index.py
```

## Check

```bash
uv run --frozen pytest tests/test_decision_records.py
```

The check validates frontmatter, ID uniqueness and references, supersession symmetry, and that the index matches the records.
