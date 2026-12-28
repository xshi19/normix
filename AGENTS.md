# normix

`normix/` implements Generalized Hyperbolic distributions as exponential families in JAX and Equinox.
`tests/` contains the package tests. Sphinx builds `docs/` into `docs/_build/`.
`dev-notes/` holds internal design records and working notes.

## Checks

Run these checks from the repository root.

- `uv run ruff check normix/ tests/`
- `uv run pytest tests/` (excludes `slow`, `stress`, `integration`, and `gpu`)
- `uv run make -C docs html`

See [check coverage](docs/development/lint-rules.md).

## Design philosophy

The priorities, in order, are elegance, numerical efficiency and robustness, mathematical clarity, and simplicity.
Use the analytical formulas for NIG, VG, and NInvG.
The [design decisions](dev-notes/design/design.md) cover immutable distributions, single-observation methods,
parameter conversions, the log-partition triad, and solver derivatives in natural coordinates.

## Context map

Read the matching files before working in each area.
Resolve paths from the repository root and skill-local references from the skill directory.

| When | Read |
|---|---|
| Distribution catalog and public API | `.cursor/rules/project-overview.mdc` |
| Module layout, design rationale, and plans | `dev-notes/ARCHITECTURE.md`, `dev-notes/design/index.md`, `dev-notes/README.md` |
| Published theory, design, or references | `docs/theory/`, `docs/design/`, `docs/references.md` |
| ASV benchmarks and dashboard | `asv_bench/README.md` |
| Edit instructions | `.cursor/rules/rule-authoring.mdc` |
| Python code, including tests and scripts | `.cursor/rules/coding-conventions.mdc` |
| Comment Python, or review comments | `.agents/skills/no-comments/SKILL.md` and, for large diffs on Codex, `.codex/agents/comment-sicko.toml` |
| Add or change tests | `.cursor/rules/testing-guidelines.mdc` |
| Change a boundary or floor | `.agents/skills/normix-boundaries/SKILL.md`, `dev-notes/design/exponential_family.md` § 4.3 |
| Run, select, or profile tests | `.agents/skills/running-tests/SKILL.md` |
| Add a distribution, module, constant, or design decision | `.agents/skills/agent-maintenance/SKILL.md` |
| Record, change, or supersede a design decision | `.agents/skills/decision-records/SKILL.md`, `dev-notes/skill-overlays/decision-records.md` |
| Triage review findings before fixing them | `.agents/skills/review-triage/SKILL.md`, `dev-notes/skill-overlays/review-triage.md` |
| Capture a verified mistake as a candidate agent evaluation | `.agents/skills/capture-eval/SKILL.md` |
| Fix a reproducible bug | `.agents/skills/tdd/SKILL.md` |
| Change Bessel, GIG/GH solvers, EM, or custom JVPs | `.agents/skills/interrogate/SKILL.md` |
| Change class boundaries, abstractions, backend selection, device placement, or transformation guarantees | `.agents/skills/architect/SKILL.md` |
| Explain behavior or trace design history | `.agents/skills/how/SKILL.md` or `.agents/skills/why/SKILL.md` |
| Design, verification, refactoring, benchmarks, or shared engineering skills | `dev-notes/skill-overlays/principles.md` and its matching shared skill |
| Audit numerical tests with mutation testing | `.agents/skills/mutation-testing/SKILL.md` and `dev-notes/skill-overlays/mutation-testing.md` |
| Prove a Lean claim, translate with jax-lean, or edit formal coverage | `.agents/skills/normix-formal-verify/SKILL.md` |
| Edit prose, docstrings, rules, skills, or PR descriptions | `.agents/skills/unslop/SKILL.md` |
| Edit public docs, internal docs, README, or docstring links | `.cursor/rules/docs-cross-links.mdc` |
| Edit tutorials, build docs, or publish docs | `.agents/skills/docs-publish/SKILL.md` |
| Work in `notebooks/` | `.cursor/rules/notebook-guidelines.mdc` |
| Commit, prepare a PR, or release | `.agents/skills/git-conventions/SKILL.md` |
| Edit AGENTS.md or ARCHITECTURE.md | `.cursor/rules/maintain-agents-md.mdc` or `.cursor/rules/maintain-architecture-md.mdc`, respectively |
| Edit theory or design/technical/reference notes | `.cursor/rules/maintain-theory-docs.mdc` or `.cursor/rules/maintain-design-docs.mdc`, as applicable |
| Edit rules or skills | `.cursor/rules/maintain-cursor-rules.mdc` or `.cursor/rules/maintain-skills.mdc`, respectively |
| Request a visual explanation | `.agents/skills/show-me/SKILL.md` |
| Explicitly request a custom playbook | `.agents/skills/figure-it-out/SKILL.md` (`allow_implicit_invocation: false`) |
| Prepare an external design or review package | [External review requirements](dev-notes/design/agent_instructions_design.md#external-review). Read `.agents/skills/arena/SKILL.md` when the user explicitly requests `arena`. |

### Skills and overlays

`.agents/skills/README.md` lists project skills and pinned shared skills under `.agents/skills/`.
Change a shared skill upstream in `xshi19/xshi-skills`; never edit a pinned copy. Read the matching plain Markdown attachment in `dev-notes/skill-overlays/` alongside its shared skill.
Invocation settings live with each skill. For host-specific steps, read the introduction and linked section for [Codex](dev-notes/agent-hosts/codex.md) or [Cursor](dev-notes/agent-hosts/cursor.md).
See [host support](dev-notes/design/agent_instructions_design.md#host-support) for discovery and hand-offs.
A workflow pointer does not authorize publishing or releasing.
