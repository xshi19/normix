---
id: "MD3"
section: "Moment and density-power domains"
order: 3
title: "Consistent moment existence and boundary conditional moments"
status: accepted
recorded: "2026-12-21"
decided: "2026-12-21"
authority: "Xiang Shi (owner), 2026-12-21, session-reported, no durable source"
reopen-when: "Equivalent embeddings disagree on a moment domain or a fitting objective requires different conditional statistics."
supersedes: []
superseded-by: []
---

# MD3 — Consistent moment existence and boundary conditional moments

## Context and Problem Statement

Changing the representation of a law can change which mixing moments appear in a formula.
A zero drift can remove a divergent term, and a zero posterior rate can put the conditional law exactly on a GIG face.

## Considered Options

* Determine existence from the law and use the exact conditional statistics on each face.
* Require every ambient mixing moment for every component. This discards finite moments of symmetric coordinates.
* Replace a zero posterior rate with a positive rate. This can turn an infinite inverse-gamma mean into a finite E-step statistic.

## Decision Outcome

Chosen option: Require equivalent embeddings to agree on moment existence component by component (B1). Use the same exact boundary conditional moments on JAX and CPU (B2).

### Consequences

**B1.** Gamma and inverse-gamma laws agree with their GIG faces. VG, NIG and NInvG agree with their GH embeddings, including factor and univariate forms.
Check the required powers of the mixing variable for each drift component before applying [MD1](MD1-moments-and-density-powers.md).
For example, a symmetric coordinate needs a finite half moment for its mean.

**B2.** For an inverse-gamma posterior with shape $h$ and scale $r$, the mean is $r/(h-1)$ for $h>1$ and $+\infty$ otherwise.
The log and reciprocal moments remain finite. A strictly positive rate stays in the interior.
The [VG E-step floor](E12-posterior-gig-map.md) and [EM prior statistics](E13-prior-moment-reconstruction.md) retain their separate scopes.

## Evidence and Later History

The [mixture moment conditions](../../docs/theory/gh.md#moments) depend on the drift. The [conditional law](../../docs/theory/em_algorithm.md) determines which posterior statistics remain finite.

On 2026-12-21 the PR #204 review retained the [embedding tests](../../tests/test_moment_existence_consistency.py) and [conditional moment tests](../../tests/test_conditional_expectation_boundary.py) for both decisions.
