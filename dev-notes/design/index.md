# Design Documentation Index

> Living design docs for normix. Implemented proposals and historical
> migration plans are in `../archive/design/` (read-only). Plans for
> work that hasn't started yet are in `../plans/`.

## How this folder is organised

| File | What it covers |
|---|---|
| [`design.md`](design.md) | Design philosophy + canonical decision table (the "why" lookup) |
| [`exponential_family.md`](exponential_family.md) | EF base class, log-partition triad, Bregman solver interface, MVN promotion (D3), `jaxopt` migration (D4) |
| [`mixtures.md`](mixtures.md) | Joint vs Marginal split (D2), `MarginalMixture` ABC, parameter facade, `from_expectation` η→model map, factor-analysis sibling family |
| [`em_framework.md`](em_framework.md) | Model/Fitter separation, η-update rule layers, `Shrinkage` combinator + penalised EM theory, the four covariance regularisations (`none` / `det_sigma_one` / `det_sigma_x` / `a_eq_b`) |
| [`solvers_and_bessel.md`](solvers_and_bessel.md) | Bregman solver internals, GIG η-rescaling, Bessel moment kernel and CPU/GPU hybrid, RVS generation |
| [`agent_instructions_design.md`](agent_instructions_design.md) | How AGENTS.md, rules, skills, and design docs work together to give coding agents the right context |

## Quick lookups

| Question | Where to read |
|---|---|
| Which floors and boundary values are valid? | [BC1–BC5 and the F6 transition](exponential_family.md#numerical-boundary-contract-bc1), [GH faces (BC6)](em_framework.md#gh-faces-bc6) |
| Why weighted quadrature for portfolio risk? | `../../docs/design/quadrature_scenarios.md`; row FIN-5 |
| Why two classes for each mixture distribution? | `mixtures.md` § 1 |
| Why is the joint a public exponential family? | `mixtures.md` § 2 |
| Why three classmethod tiers for the log-partition? | `exponential_family.md` § 2 |
| Why do divergences lift to GIG/GH gauge coordinates? | `exponential_family.md` § 5 |
| Why is `subordinator()` a method everywhere? | `mixtures.md` § 4.1 |
| How do per-family `fit()` defaults work? | `em_framework.md` § 1.1 |
| What does `'det_sigma_x'` regularisation do? | `em_framework.md` § 5 |
| Why does `'a_eq_b'` matter beyond `'det_sigma_one'`? | `em_framework.md` § 5.2 |
| Why is `Shrinkage` a combinator, not subclasses? | `em_framework.md` § 4.3 |
| When do public moments and EM reference statistics differ? | [E13](em_framework.md#prior-moment-reconstruction-e13) |
| Why hand-rolled Newton instead of `optimistix`? | `solvers_and_bessel.md` § 1.2 |
| Why CPU backend for Bessel and GIG solve? | `solvers_and_bessel.md` § 3–4 |
| Why not marimo for research notebooks? | `design.md` row C8; `../plans/docs_refactor.md` Phase 4 |
| Is `jax.grad(log_kv)` the same as `log_kv_moments.d_arg`? | `solvers_and_bessel.md` § 3.1; `../../docs/tutorials/core/03_bessel_and_log_kv.md` |
| Why not Adam / L-BFGS on the observed NLL? | `../../docs/design/why_not_gradient_descent.md`; row E15 |
| How is the PINV quantile table reused? | `solvers_and_bessel.md` § 5.1 |
| Where do rules vs skills vs docs belong? | `agent_instructions_design.md` |
| How do Cursor and Codex load instructions, and what evidence completes external review? | `agent_instructions_design.md` § Host support |
| What symbol is $\sqrt{ab}$? | `../tech_notes/gig_concentration_symbol.md`; row F11 |
| Visual explanation artifacts (show-me HTML)? | `agent_instructions_design.md` § Visual artifacts; skill `.agents/skills/show-me/` |

## See also

- `../ARCHITECTURE.md` — module hierarchy, distribution storage table,
  numerical constants table.
- `../../docs/theory/` — GIG, GH, varentropy, EM, and online-EM library contracts (derivations on xshi-math); other pages are mathematical derivations.
- `../tech_notes/` — deep dives (Bessel survey, GIG benchmarks,
  EM profiling, JAX overhead, gradient-fitting vs EM/MLE, GIG
  concentration symbol).
- `../plans/` — work not yet done or in progress.
- `../archive/plans/` — completed plans (JAX migration, review roadmap,
  `finance_architecture.md`).
- `../archive/design/` — implemented proposals retained for historical
  context (`em_covariance_extensions.md`, `penalised_em.md`,
  `log_partition_triad.md`, `solver_redesign.md`).
