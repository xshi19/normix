---
id: "F11"
section: "Foundational"
order: 11
title: "Concentration $\\sqrt{ab}$"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "Match the xshi-math page."
reopen-when: "Reopen if the xshi-math page changes the symbol."
supersedes: []
superseded-by: []
---

# F11 — Concentration $\sqrt{ab}$

## Context and Problem Statement

The GIG concentration needs a symbol distinct from the expectation parameters. The scope is documentation and notes.

## Considered Options

* Follow the xshi-math convention for concentration.
* Keep the expectation-parameter symbol for concentration as well. Rejected.
* Rename the varentropy variable. Rejected.

## Decision Outcome

Chosen option: $\omega$, not $\eta$

## Evidence and Later History

Scale is $\delta=\sqrt{b/a}$. $\eta$ stays $\nabla\psi$. Docs and notes only; no code identifier. xshi-math and `gradient_fitting_comparison.md` already use $\omega$. Rejected: keep $\eta$ for $\sqrt{ab}$; rename varentropy's $z$ to $\omega$. Authority: match the xshi-math page. Reopen if that page changes the symbol. `tech_notes/gig_concentration_symbol.md`.
