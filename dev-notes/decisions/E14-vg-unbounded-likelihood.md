---
id: "E14"
section: "EM numerical robustness (VG inverse-moment / unbounded-likelihood)"
order: 3
title: "VG unbounded likelihood"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# E14 — VG unbounded likelihood

## Context and Problem Statement

At the VG mode the likelihood can diverge even with finite EM updates. How can a caller restrict the estimand?

## Considered Options

* Leave the Gamma shape unrestricted by default.
* Allow the caller to choose a lower bound through `alpha_min`.

## Decision Outcome

Chosen option: Opt-in `fit(alpha_min=…)` clamps the Gamma shape (`ghyp` fix-λ analogue); VG-only, default `None` = no change (F4)

## Evidence and Later History

The b_post floor keeps EM *finite* but not *bounded*: for `α ≤ d/2` the VG density diverges at `x=μ`. `alpha_min` restricts the estimand. Threaded as a static `m_step_kwargs` entry; resolves `'density'`→`d/2+ε`, `'inverse_moment'`→`d/2+1+ε`. The margin $\varepsilon=$ `ALPHA_MIN_MARGIN` is 0.1 in both policies. VG alone needs it (unique `b=0` family); NInvG/NIG/GH have prior `b>0`. `tech_notes/vg_em_inverse_moment_singularity.md` § 5
