---
id: "DEC-1"
section: "2026-07 review Phase 0 (DEC-1 … DEC-5)"
order: 1
title: "Divergence dispatch (gates B1)"
status: accepted
recorded: "2026-07-20"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# DEC-1 — Divergence dispatch (gates B1)

## Context and Problem Statement

A curved subfamily can lose a direction of divergence even when both operands have the same type. Which representation preserves the chord and its moments?

## Considered Options

* Lift both operands to a faithful ambient family and obtain moments from the source family.
* Lift only mismatched types. This misses same-family failures.
* Differentiate the boundary partition to obtain the moments. The measured derivative was inaccurate.

## Decision Outcome

Chosen option: Tier 2 canonicalizes **both** operands into their *divergence gauge* — the ambient family whose ψ is faithful on the θ-chord (GIG for the subordinator tree, `JointGeneralizedHyperbolic` for the joint-mixture tree) — via hook `_divergence_lift()` (default `self`; sub-families reuse `to_gig()` / `to_joint_generalized_hyperbolic()` at `boundary_eps = 0`). Lifting is **unconditional**, not type-mismatch-triggered: same-family VG/NInvG pairs are wrong today too (curved embeddings). Mismatched gauges (e.g. MVN vs GH tree) raise `TypeError`; same gauge with different `d` raises `ValueError`. KL sources η_p from the source family's **closed forms** via the tail-split hook `_divergence_eta() → (eta_fin, m, v)` with η = eta_fin + m·v exact for finite and infinite m; Tier-1 sibling computes KL = ψ(θ_q) − ψ(θ_p) − Δθᵀeta_fin + m·A with A = max(−Δθᵀv, 0) and a double-`jnp.where` so +∞ appears **only** when the infinite moment couples to a nonzero chord coefficient. Never the E13 floor inside divergences. Public Tier-2 methods stay overridable; the hooks are the default extension points.

## Evidence and Later History

Same-family VG divergences are silently **zero** in the μ direction (H² measured 0.0 vs truth 0.081): the b=0 constraint θ₂ = −½μᵀΛμ is *curved* in θ, so VG's restricted ψ never reads θ₂ and Hellinger midpoints/KL chords lose that direction. Faithfulness criterion: **a sub-family ψ restriction is divergence-faithful iff its embedding is θ-affine** (NIG, Gamma, InvGamma, IG affine; VG, NInvG curved). Lifted H² is exact at `boundary_eps = 0` via GIG's degenerate ψ branch (≤ 1e-10 vs quadrature; ε > 0 would *add* error); boundary ∇ψ autodiff is garbage (E[1/Y] slot: 12896 vs truth 1.0), so ψ lifts but moments come from closed forms (E13 precedent). Full rationale + arena synthesis + measured targets: `exponential_family.md` § 5
