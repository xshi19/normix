# Agent Instructions Design

> How we structure AGENTS.md, docs/, .cursor/rules/, and skills to maximize
> agent effectiveness in the normix codebase.

## Motivation

As AI coding agents (Cursor, Claude Code, Codex) become primary contributors
to normix, the quality of their output depends less on the model and more on
the **environment we give them**: what context they see, when they see it, and
how they know when they're done.

This document codifies the design principles, structure, and maintenance
discipline for our agent-facing knowledge system.

### References

| Source | Key Insight |
|---|---|
| [Harness Engineering (OpenAI, Feb 2026)](https://openai.com/index/harness-engineering/) | AGENTS.md = table of contents, not encyclopedia; progressive disclosure; enforce architecture mechanically; repository knowledge is the system of record |
| [How To Be A World-Class Agentic Engineer (nonsensee, Mar 2026)](https://nonsensee.medium.com/how-to-be-a-world-class-agentic-engineer-413783d24388) | Context is everything — give only what's needed; CLAUDE.md is a nested directory of where to find context; rules = preferences, skills = recipes; start barebones, iterate, consolidate |
| [Lessons from Building Claude Code: How We Use Skills (Anthropic, Mar 2026)](https://x.com/trq212/status/2033949937936085378) | Skills are folders, not just files; progressive disclosure via file system; gotchas sections are highest signal; don't state the obvious; don't railroad the agent |
| [pstack plugin (poteto, 2026)](https://github.com/cursor/plugins/tree/main/pstack) | Workflow skills with narrow triggers; a principles library cited by name from workflows. Adapted into normix skills 2026-07 — survey archived at `../archive/references/pstack_skills_review.md` (decision row C4). In-repo model panels from that adaptation are retired. |
| [poteto, *Loops You Can Trust* (Jun 2026)](https://x.com/poteto/article/2069824386283319343) | Verification is the limiting step — build it before the loop; demand artifacts, not claims; build the lever; loops earn autonomy only after they earn trust. Drives `../plans/loops_and_orchestration.md` |
| [humanlayer/skills (2026)](https://github.com/humanlayer/skills) | Smallest-view visual explanations (`show-me`); control-loop vocabulary (sensor / controller / actuator, memory file, PR bounding). Adapted 2026-08 — survey at `../references/humanlayer_skills_review.md` (decision row C5 in `design.md`) |

---

## Principles

### 1. Map, Not Manual

> "Give the agent a map, not a 1,000-page instruction manual."
> — OpenAI Harness Engineering

`AGENTS.md` is a **table of contents**. The length cap is in
`.cursor/rules/rule-authoring.mdc`. It tells the agent *where to look*, not
*everything it needs to know*. Deep knowledge lives
in `docs/`, `.cursor/rules/`, and skills. The agent reads deeper context only
when it needs it.

### 2. Progressive Disclosure

Context arrives in layers. Which layer loads by itself depends on the host.
See § Host support.

```
Layer 0   AGENTS.md                  Startup map on Cursor and on Codex.
Layer 1   .cursor/rules/*.mdc        Cursor: glob match, or alwaysApply.
                                     Codex: read from the AGENTS.md route.
Layer 2   dev-notes/design/*.md      Read on demand for a design decision.
Layer 3   dev-notes/tech_notes/*.md  Read on demand for a numerical problem.
Layer 4   .agents/skills/            Normix-owned skills and pinned copies. Both hosts read bodies on demand.
          dev-notes/skill-overlays/  Plain project attachments, read through AGENTS.md routes.
          dev-notes/agent-hosts/     Execution instructions for the active host, linked by workflow.
```

Each layer adds context **only when relevant**. An agent fixing a test never
loads the Bessel feasibility study. An agent writing a new distribution
never loads notebook guidelines.

### 3. Context Is Everything

> "You want to give your agents only the exact amount of information they need
> to do their tasks and nothing more."
> — nonsensee

Every rule, doc, and skill must earn its place. Redundant, contradictory, or
stale content actively degrades agent performance. When adding new content,
ask: *does this push the agent out of its default behavior in a useful way?*
If the agent would already do the right thing, don't add a rule for it.

### 4. Rules Encode Preferences, Skills Encode Recipes

**Rules** (`.cursor/rules/*.mdc`) tell the agent *what* to do and *what not*
to do — coding style, naming, numerical patterns, test structure.

**Skills** tell the agent *how* to accomplish a multi-step workflow — running
benchmarks, adding a new distribution, debugging Bessel convergence.

Keep these concerns separated. A skill should not re-state coding conventions;
it should reference the rule.

### 5. Enforce Mechanically, Not Verbally

Prefer mechanisms that prevent a recurring mistake over reminders that an agent can skip.
The enforcement order lives in [Agent Makes a Recurring Mistake](../../.agents/skills/agent-maintenance/SKILL.md#agent-makes-a-recurring-mistake).

Prose rules are fragile. Tests are self-enforcing.

### 6. Single Source of Truth

Every fact appears in exactly one place. Other documents **point** to it.

| Fact | Canonical Location | Others Point To It |
|---|---|---|
| Module hierarchy | `../ARCHITECTURE.md` | `AGENTS.md`, `design.md` |
| Coding conventions | `.cursor/rules/coding-conventions.mdc` | `AGENTS.md` context map |
| Distribution catalog | `.cursor/rules/project-overview.mdc` | `AGENTS.md` |
| Numerical constants | `normix/utils/constants.py` | `.cursor/rules/coding-conventions.mdc` |
| Accepted decisions | [ADRs](../decisions/) | [Generated index](design.md) and topical rationale |
| Host-specific workflow steps | [Codex](../agent-hosts/codex.md), [Cursor](../agent-hosts/cursor.md) | Links from the relevant skills |
| Mathematical derivations | `../../docs/theory/*.md` | `AGENTS.md`, `../ARCHITECTURE.md` |
| Bessel implementation | `../tech_notes/bessel_*.md` | `../ARCHITECTURE.md` |
| Instruction length caps | `.cursor/rules/rule-authoring.mdc` | `maintain-agents-md.mdc`, `maintain-cursor-rules.mdc`, this file |

Duplicating facts across files leads to contradictions when one is updated
and the other isn't.

---

## Skills Architecture (2026-07, post-pstack)

Adopting the pstack skill library (survey and verdicts:
`../archive/references/pstack_skills_review.md`; decision row C4 in
`design.md`) settled three structural questions worth recording.

### Shared skills and project attachments

The four priorities stay in `AGENTS.md`.
Generic engineering guidance lives in the pinned skills under `.agents/skills/`.
Project additions live in [project attachments](../skill-overlays/principles.md) and [mutation-testing attachments](../skill-overlays/mutation-testing.md).
These plain Markdown files have no skill frontmatter and sit outside every skill discovery directory.
The engineering attachment maps each topic to its shared skill and project-specific section.

`AGENTS.md` routes both hosts to the relevant attachment and shared skill.
Workflow references also point directly to attachment sections.
This is an instruction to read files, not an automatic overlay merge or a second skill catalog.
The tradeoff is maintaining explicit routes when shared skills or project requirements change.

### Host discovery and installer ownership

The official documentation establishes these boundaries:

- Codex reads project instructions through `AGENTS.md`.
  See [Codex instructions](https://developers.openai.com/codex/guides/agents-md).
- Codex discovers repository skills under `.agents/skills` and follows skill-directory symlinks.
  Duplicate skill names do not merge.
  See [Codex skills](https://developers.openai.com/codex/skills).
- Cursor desktop discovers project skills under `.agents/skills/`.
  See [Cursor skills](https://cursor.com/docs/skills).
  That page also names a second project skills directory.
  This repo does not use that second directory.
  Each normix skill is listed once.
- Cursor supports `AGENTS.md` and scoped `.cursor/rules/*.mdc` rules.
  Referenced files are read with tools; a path does not inline their contents.
  See [Cursor rules](https://cursor.com/docs/rules).

The pinned skills contain no project-overlay hook.
A link inside their `SKILL.md` files would require editing vendored content.
Adding an unreferenced sibling attachment would not establish a read trigger.

At the recorded pin, [install.sh](https://github.com/xshi19/xshi-skills/blob/e1442246b89b13eeee62a8e84fedcc0d41ede361/install.sh) copies selected skill directories.
It leaves existing non-symlink entries untouched and does not write `.agents/skills/README.md`.
That README is repository-maintained provenance, so routing there is feasible.
Neither host documents it as startup instructions; `AGENTS.md` remains the direct route.

### Attachment decision (2026-11-04)

Status: chosen under owner authorization for the PR #168 docs-only migration.
Authority: current owner instruction, session-reported, no durable source.
Evidence date and decision date: 2026-11-04.
The evidence is the official documentation and pinned installer linked above.

This supersedes C4's consolidated `principles` skill and its mutation-testing reference.
Project-skill directories from this step are superseded by § Single skill directory.
The shared pin, invocation policies, and external hand-off contracts remain in effect.

The owner requires project attachments outside discoverable skill directories and forbids edits to pinned copies.
`dev-notes/skill-overlays/` meets those constraints within the existing internal documentation tree.
An equivalent `.agents/overlays/` directory was not selected because this workspace denied writes under `.agents/`.
README-only routing was not selected because it adds an indirection without a documented startup guarantee.
Duplicated wrapper skills were rejected because they enlarge the catalog and repeat generic guidance.

Revisit attachment placement if the shared installer gains an explicit overlay hook or host discovery rules change.
The symlink layout from this step is superseded by § Single skill directory.

### Single skill directory (2026-11-04)

Status: chosen under owner authorization for this docs-only move.
Authority: current owner instruction, session-reported, no durable source.
Evidence date and decision date: 2026-11-04.
This supersedes the project-skill locations in the attachment decision above.

Normix-owned skills are real directories under `.agents/skills/`.
Do not add a second copy of a normix skill.
Do not add symlinks under `.agents/skills/`.
Symlinks into a second skills directory were rejected.
Pinned copies stay the directories that `install.sh` wrote.

The directory migration preserved the invocation flags in use at the time.
Keep [invocation policies](#discovery-smoke) consistent across hosts.
Reopen this choice if either host stops scanning `.agents/skills/`.

### Workflow skills: narrow triggers, recorded outputs

- Keep triggers, required evidence and completion criteria in each skill.
  Link to [host instructions](#host-support) only for steps whose execution differs.
- [Architect](../../.agents/skills/architect/SKILL.md) covers structural changes and changes to execution contracts.
  Phase B requires [external review](#external-review). Phase C checks authorization before implementation.
  Record approved decisions in ADRs and regenerate the index.
- [Interrogate](../../.agents/skills/interrogate/SKILL.md#choose-the-review-tier) defines when to escalate.
  The same escalation conditions and evidence requirements apply on both hosts.
  Routine reversible work can proceed within an established contract.

### Visual artifacts (show-me, 2026-08)

[Show-me](../../.agents/skills/show-me/SKILL.md) chooses the smallest useful view under C5 and C7.
Use HTML for comparisons that simpler views cannot convey. Keep conversation artifacts outside the repository.
Promote durable explanations to `docs/` or `dev-notes/`. See the [original survey](../references/humanlayer_skills_review.md).

### Completion criteria in skill bodies

Each numbered step or phase of a workflow skill states what "done"
looks like in one line. Borrowed from humanlayer's loop skills;
encoded in `.cursor/rules/maintain-skills.mdc`. The criterion is a
checkable predicate, not a restatement of the step.

---

## Structure

Detailed rules for each document type live in their own `.cursor/rules/` files.
In Cursor, a rule loads when its glob matches, or when `alwaysApply` is true.
In Codex, the agent reads the one rule the route names.
This avoids loading every maintenance rule for one edit.

| Document | Maintenance Rule |
|---|---|
| `AGENTS.md` | `.cursor/rules/maintain-agents-md.mdc` |
| `../ARCHITECTURE.md` | `.cursor/rules/maintain-architecture-md.mdc` |
| Design docs (this dir), `../tech_notes/`, `../references/` | `.cursor/rules/maintain-design-docs.mdc` |
| `../../docs/theory/` | `.cursor/rules/maintain-theory-docs.mdc` |
| `.cursor/rules/*.mdc` | `.cursor/rules/maintain-cursor-rules.mdc` |
| `.agents/skills/` | `.cursor/rules/maintain-skills.mdc` |

### Maintenance Workflows

Maintenance triggers and periodic reviews are codified in the
`agent-maintenance` skill (`.agents/skills/agent-maintenance/`).

### Commit Conventions

Git commit conventions for docs and all other changes are codified in the
`git-conventions` skill (`.agents/skills/git-conventions/`).

---

## Information Flow

```
                         AGENTS.md
                    startup map + pointers
                               |
         +---------------------+---------------------+
         |                     |                     |
         v                     v                     v
  .cursor/rules/        dev-notes/            .agents/skills/
  Cursor: glob or       design/               normix-owned skills
  alwaysApply.          tech_notes/           and pinned copies
  Codex: read from      references/
  the AGENTS.md route.  ARCHITECTURE.md
                        read on demand
         |
         v
       docs/
       design/ theory/ research/ tutorials/
       published site
```

**The agent's journey for a typical task:**

1. Cursor starts with `AGENTS.md`, `project-overview.mdc`, and `rule-authoring.mdc`.
   Codex starts with `AGENTS.md`. Codex then reads other files from that route.
2. In Cursor, opening a `.py` file injects `coding-conventions.mdc`.
   In Codex, read that rule from the route before editing Python.
3. Needs to understand GIG optimization → reads `../tech_notes/gig_eta_to_theta.md`
4. Needs to add a new distribution → follows the `agent-maintenance`
   skill's "New Distribution Added" trigger list
5. Proposes a new ABC layer → `architect` for external review, agreement and an ADR.
6. Needs a side-by-side math comparison → `show-me` and the active host's delivery instructions.
7. Commits → uses `git-conventions` skill

At no point does the agent load everything. Context grows only as needed.

---

## Host support

Codex is the primary host. Cursor desktop is the backup.
Both use the same skills, ADRs, evidence requirements and review thresholds.
Read the introduction and the relevant section in the active host's instructions.
Check project discovery separately when using a terminal client.

| Workflow | Codex | Cursor |
|---|---|---|
| `how`, `why` | [Explanations](../agent-hosts/codex.md#explanations) | [Explanations](../agent-hosts/cursor.md#explanations) |
| `interrogate` default tier | [Preliminary pass](../agent-hosts/codex.md#adversarial-review) | [Three reviewers](../agent-hosts/cursor.md#adversarial-review) |
| `no-comments` | [Comment review](../agent-hosts/codex.md#comment-review) | [Comment review](../agent-hosts/cursor.md#comment-review) |
| `show-me` | [Visual delivery](../agent-hosts/codex.md#visual-delivery) | [Visual delivery](../agent-hosts/cursor.md#visual-delivery) |

When delegating, give each worker the goal, ownership, relevant ADRs, input files, required checks and expected output.
State which changes the user authorized. Report missing capabilities and any checks that remain open.
Local review cannot replace [independent external synthesis](#external-review).

### Cursor

- A rule with `alwaysApply: true` loads in every session.
  Today those rules are `project-overview.mdc` and `rule-authoring.mdc`.
- Cursor attaches scoped rules when a file in context matches their `globs`.
- A skill `description` is in the skill list. The body loads when the skill is selected.
- `disable-model-invocation: true` blocks implicit selection. The file stays readable.

### Codex

- In this checkout, project startup text is the root `AGENTS.md`.
  Codex can also load a global file and a nested `AGENTS.md`.
  This checkout has no nested `AGENTS.md`.
  Codex does not evaluate `.mdc` frontmatter.
- Read each selected rule or skill body from the route in `AGENTS.md`.
- Normix-owned skills are real directories under `.agents/skills/`.
  The initial catalog can vary by client version. Use the root routes for required context.
  Do not keep a second copy of a normix skill.
- Project additions to shared skills live in `dev-notes/skill-overlays/` and load through the `AGENTS.md` routes.
- `.agents/skills/` also holds pinned copies of shared skills from `xshi19/xshi-skills`.
  The pin, the vendored list, and the normix-owned list are in `.agents/skills/README.md`.
  Change a shared skill only by a pull request to that repo.
- `figure-it-out` and `arena` require explicit invocation on both hosts.
  The [external review requirements](#external-review) still apply when preparing a package without `arena`.
- Project [custom agents](https://learn.chatgpt.com/docs/agent-configuration/subagents) live in `.codex/agents/`.
- Set `allow_implicit_invocation: false` in `agents/openai.yaml` to block implicit selection.
  It does not hide the file.
  The startup catalog can omit that skill.

### Discovery smoke

Run the [instruction checks](../../tests/test_agent_instructions.py) from the repository root.
The default CI suite includes these tests. Use `-s` to print the expected project skills by invocation policy.

```bash
uv run --frozen pytest -qs tests/test_agent_instructions.py
```

The checks read the skill inventory, invocation flags, root routes, project attachments, Cursor rules and Codex reviewer configuration.
They also verify each workflow's links to the corresponding sections in both hosts' instructions.
Both hosts allow implicit selection by default.
For explicit invocation only, set `disable-model-invocation: true` in `SKILL.md` and `policy.allow_implicit_invocation: false` in `agents/openai.yaml`.

Static checks cannot prove which skills a client loads or selects.
After a client upgrade, open a fresh session at the repository root in Codex and Cursor desktop.
Compare each client's skill picker with both printed groups. Ignore personal and bundled skills.

Check that an ordinary review request leaves `arena` inactive.
Check that an explicit `$arena` in Codex or `/arena` in Cursor selects it.
Record the client version and any missing or unexpected skills.

### External review

Prepare the evidence required by the calling skill.

**Architect Phase B.** Include the design task and the Phase A grounding.
Include `.agents/skills/architect/references/runner-prompt.md` and `.agents/skills/architect/references/rationale-template.md`.
Include a rubric of 3–6 gradeable criteria.

Candidates do not see the rubric.
Name a concrete row, such as S2.
Write "the sketch keeps `grad_fn` in θ-space per row S2".
Do not write "the code is correct".

**Interrogate escalation.** Include the diff, the touched class, and its base.
Include the theory or tech-note page.
Include the goal, constraints, proposed mechanism and authority from [Scope and intent](../../.agents/skills/interrogate/SKILL.md#scope-and-intent).
Require reproducible findings and lead verification under [Verify findings](../../.agents/skills/interrogate/SKILL.md#verify-findings).
Identify the base and head revisions.
Include pre-change decision rows, related unchanged rows, and relevant rejected alternatives.

An external reviewer provides an independent written synthesis.
For a design comparison, it identifies the chosen design, elements adopted from other candidates, and rejected alternatives.
For a review, it names the reviewers, reviewed revision, constraints checked, and findings.
A draft PR, CI success, or a prepared package is not that synthesis.
If the diff changes afterward, identify which findings still apply and what needs renewed review.

Report “ready for external review” until the written synthesis is available for the reviewed revision.

`architect`, `interrogate`, and `arena` point here. Do not copy this contract into those skills.

---

## Anti-Patterns to Avoid

| Anti-Pattern | Why It Fails | Do This Instead |
|---|---|---|
| Monolithic AGENTS.md (>300 lines) | Context bloat; agent can't find what matters | Keep it as a map; move detail to rules/docs |
| Duplicating facts across files | Contradictions after partial updates | Single source of truth + pointers |
| Rules that state the obvious | Wastes context; agent already knows this | Focus on project-specific, non-obvious conventions |
| Over-specified skills ("run this exact command") | Brittle; breaks when commands change | State goals and constraints, not exact steps |
| Never updating rules | Stale rules cause worse behavior than no rules | Treat rules as living code; maintain them |
| Too many rules loaded at once | Context pollution → confused agent | In Cursor, use globs. In Codex, read only the routed rule. |
| Rules contradicting each other | Agent picks one arbitrarily, often wrong | Periodic consolidation; single source of truth |

---

## Learning from verified mistakes

[C9](../decisions/C9-agent-evaluation-candidates.md) asks whether a real error exposes a decision worth testing again.
A product test can catch a wrong result. An agent evaluation can also check whether the agent found the right evidence,
respected the task scope and recognized when no change was needed.

The [capture-eval skill](../../.agents/skills/capture-eval/SKILL.md) prepares a candidate during reflection or on request.
One verified observation can justify a candidate. Adding recurring reminders follows the separate [enforcement order](#5-enforce-mechanically-not-verbally).
Keeping every lesson in the prompt would make unrelated tasks read those reminders.

Keep evaluation standards independent of the instructions under test.
Shortening a skill can leave its intended behavior intact. A change in the required behavior needs its own authority.
Keep evaluator materials outside the candidate workspace so a handoff cannot reveal the answer.

## Evolution

This design is intentionally minimal. As the project grows:

- **Add rules only when an agent makes a recurring mistake.** Don't
  preemptively write rules for problems that haven't occurred.
- Apply the [skill creation criteria](../../.cursor/rules/maintain-skills.mdc#before-creating-a-new-skill) before adding a workflow.
- **Consolidate periodically.** When rules exceed ~10 files or skills exceed
  ~15, review for redundancy and contradictions.
- **Measure.** Track which rules and skills are actually invoked. Remove
  those that aren't used.
