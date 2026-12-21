---
id: "C8"
section: "Conventions"
order: 8
title: "Research notebooks"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# C8 — Research notebooks

## Context and Problem Statement

Exploration, preserved experiments and published demos need different storage conventions. Which notebook workflow supports each use?

## Considered Options

* Use Jupyter for scratch work and jupytext for preserved notebooks.
* Use marimo for scratch work. Rejected because Cursor autocomplete was unavailable.

## Decision Outcome

Chosen option: Two-tier Jupyter workspace. Scratch `.ipynb` stays gitignored. Preserved notebooks are jupytext percent `.py`. Published demos stay in `docs/tutorials/`.

## Evidence and Later History

marimo rejected for that scratchpad: no Cursor autocomplete. The preserved `notebooks/em_shrinkage_demo.py` stays. `../plans/docs_refactor.md` Phase 4; `../../notebooks/README.md`. [PR #66](https://github.com/xshi19/normix/pull/66).
