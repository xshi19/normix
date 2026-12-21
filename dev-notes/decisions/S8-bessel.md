---
id: "S8"
section: "Solvers and Bessel"
order: 8
title: "Bessel"
status: accepted
recorded: "unknown"
decided: "unknown"
authority: "unknown"
reopen-when: "none identified"
supersedes: []
superseded-by: []
---

# S8 — Bessel

## Context and Problem Statement

How should both backends evaluate Bessel functions after failures at extreme GIG parameters?

## Considered Options

* Use one moment-quadrature kernel on both backends.
* Use TFP’s `log_bessel_kve`. Rejected after crashes.
* Use a callback to SciPy. Superseded.

## Decision Outcome

Chosen option: Single moment-quadrature kernel, JAX and numpy backends (S10); `backend='jax'\|'cpu'` API unchanged

## Evidence and Later History

`kve` overflow fallback was also wrong. `kve` is a test oracle. TFP `log_bessel_kve` rejected: segfaults on extreme GIG $(v,z)$; TFP 0.25 is incompatible with JAX ≥ 0.9.1 ([PR #12](https://github.com/xshi19/normix/pull/12), `9ebfe3b`, `../tech_notes/tfp_bessel_crash_investigation.md`). `pure_callback` to `scipy.kve` superseded (`ca70328`, `5fc7a27`, removed in `3fd1385`). `solvers_and_bessel.md` § 3.1 and § 4.1.
