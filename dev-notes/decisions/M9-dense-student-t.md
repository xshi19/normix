---
id: "M9"
section: "Mixtures"
order: 9
title: "Dense Student-t"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "Revisit sharing when another family needs the same four-block statistic. Revisit acceleration if the near-Gaussian iteration count limits applications."
supersedes: []
superseded-by: []
---

# M9 — Dense Student-t

## Context and Problem Statement

Dense Student-t needs a joint and a marginal representation. Which operations can it share with the skew families while keeping its constrained fit?

## Considered Options

* Share location and scatter operations between the dense families.
* Inherit from NInvG or implement only the marginal. The linked decision explains the drawbacks of each.

## Decision Outcome

Chosen option: `JointStudentT` and `StudentT` share only the location and scatter machinery with the skew families.

## Evidence and Later History

Bounded ECM and scalar projections use four finite expectation blocks for all $\nu>0$. [Decision and alternatives](../design/mixtures.md#dense-student-t-m9).
