# dev-notes

Agent and developer internal documentation for normix. **Not published** to
https://xshi19.github.io/normix/ — nothing in this tree is built by Sphinx.

> Material here is **not published** to the docs website. Do not link to
> `dev-notes/` from `docs/`, from `normix/` docstrings, or from `README.md`.
> If a doc here should be public, promote it to `docs/` (typically
> `design/`) first, then update incoming links.

## Index

| Path | Contents |
|---|---|
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Module hierarchy, distribution storage, constants table |
| [`design/`](design/) | Full design rationale (decision table, agent instructions, topical docs) |
| [`skill-overlays/`](skill-overlays/) | Project attachments to shared skills; routed from `AGENTS.md`, outside skill discovery |
| [`plans/`](plans/) | Migration and roadmap plans |
| [`tech_notes/`](tech_notes/) | Deep dives (Bessel, GIG solvers, EM profiling, conversions) |
| [`research/`](research/) | Working notes for research (subordinator tracking; [formal verification reports](research/formal_verification/README.md)). Published MyST: `docs/research/` |
| [`investigations/`](investigations/) | Open performance notes. Closed notes: [`archive/investigations/`](archive/investigations/) |
| [`reviews/`](reviews/) | Package review notes |
| [`references/`](references/) | External library surveys |
| [`archive/`](archive/) | Implemented proposals, completed plans, closed investigations, and acted-on surveys (historical) |

## See also

- Published docs source: `docs/` (built to the public website)
- Agent context map: `AGENTS.md`
- Docs refactor plan: [`plans/docs_refactor.md`](plans/docs_refactor.md)
- Diagnostic roadmap, steps A–F: [`plans/diagnostic_roadmap.md`](plans/diagnostic_roadmap.md)
- JIT-compilable fitting roadmap: [`plans/jit_fit_roadmap.md`](plans/jit_fit_roadmap.md)
