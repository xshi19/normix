# Roadmap 1 — Diagnostic report

This plan is section 7, "What I would do next, in order", of the read-only diagnostic report of 12 December 2026.

## Step A. Make the first five minutes trustworthy

Replace the failing front-page example with a verified one. Assert that
the fit succeeded before using the result. Explain the difference between
scatter and covariance.

Add a Student t example covering estimation, projection, quantiles and risk.
Run that workflow against the installed wheel in the release smoke test.

Anyone copying the example should get a successful fit, a useful diagnostic and a
result they can reproduce independently within the stated tolerance.

## Step B. Finish Student t without reopening settled design decisions

Keep the hierarchy from #200 and #201 and the review fixes in `579b220c`.
Retain fixed and bounded degrees of freedom, scalar support and analytical
conditional averages.

Validate inputs and reject conflicting fit options. Stop silently ignoring
normalisation requests. Prevent overflow in the log density at extreme observations.
Add analytical Student t expected shortfall and test its derivative with
respect to portfolio weights.

## Step C. Repair the shared numerical boundaries

Write the regression tests first. Keep them separate from the implementation
changes. Preserve exact branches, numerical safeguards and tested analytical
derivatives.

| Proposed test | Required outcome |
|---|---|
| `test_cauchy_covariance_survives_exact_conversion` | Student t, NInvG and GH all report that the variance does not exist. |
| `test_t_moment_domains_agree_across_embeddings` | All representations agree on which moments exist. |
| `test_invg_posterior_boundary_cpu_jax` | CPU and JAX agree exactly on the conditional moments, including infinities. |
| `test_unit_rescaling_preserves_gh_boundary` | Unit rescaling leaves the GH rates and density unchanged. |
| `test_univariate_type_survives_fit_and_rescaling` | The scalar interface survives fitting and rescaling. |
| `test_student_t_subspace_collapse` | The fit exposes scatter collapse onto a subspace. |
| `test_student_t_projected_expected_shortfall` | Projected expected shortfall agrees with an independent analytical calculation. |
| `test_student_t_fit_rejects_conflicting_options` | Conflicting options raise a clear input error. |

## Step D. Finish the general fitting architecture

Use one `EMResult` for eager and [compiled fits](jit_fit_roadmap.md).
Share the rules for accepting updates and handling failures across implementations.

Apply the symmetry constraint at initialisation, in conditional calculations,
in both the normal and mixer updates, and when constructing priors.
Enforce the same constraint in every short candidate fit during GH initialisation.
Define how to convert a skewed shrinkage prior or reject it explicitly.

Start with dense models and complete-data joint models. Then extend the
constrained updates to factor models.

## Step E. Conduct the smallest credible volatility experiment

Compare four models first.

1. A scalar Gaussian fitted directly with exponential weighting.
2. A scalar Student t fitted directly.
3. A multivariate Student t projected onto the actual index weights.
4. A multivariate Student t using the inferred common scale.

Once the common evaluation works, add symmetric NInvG, NIG, VG and GH.
Report each outcome separately.

- Prediction of future observed returns.
- Recovery of a known hidden scale in simulations.
- Estimation of contemporaneous index variance.
- Forecasts of future realised index variance.
- Frequency of failed fits and active parameter bounds.

Score a positive variance forecast $\hat v$ against a positive observed
variance proxy $v$ with QLIKE loss,

$$
L(v,\hat v) = \frac{v}{\hat v} - \log\frac{v}{\hat v} - 1.
$$

The loss is zero for a perfect forecast. Its usefulness with a noisy proxy
depends on the assumptions about measurement error.

Make forecast dates, weights, rejected fits, data revisions and uncertainty
estimates reproducible. Judge success on previously untouched dates. The
extra cross-sectional information should improve a measure that matters
for the intended index.

## Step F. Simplify the maintenance process

Keep the Ruff rules and mathematical checks. Where ambiguity caused
failures, use typed, exhaustive handling of fit outcomes and supported
options. Remove contradictory rules and duplicate inventories.

Keep expert numerical review for changes to solvers, distribution boundaries
and derivatives. Shorten review for routine documentation and tests.
Check whether a user can now complete a previously failing task correctly.
