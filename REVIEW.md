# Review

Merging is not releasing. The release pull request creates the tag and runs `publish.yml`. A revert cannot retrieve the uploaded wheel.

## What must stay true

The worst failure is a finite wrong density or log-likelihood for GH, VG, NIG, or normal-inverse-gamma. A moment outside its domain must not be finite, as with the normal-inverse-gamma mean.

`log_kv` and `log_kv_moments` are the production Bessel calls. Marginal GH `log_prob` calls `log_kv`. The E-step uses prior and posterior normalizers. `scipy.special.kv` and `kve` are test oracles.

Keep closed forms for NIG, VG, and normal-inverse-gamma. For conversions a class exposes, `from_classical`, `from_natural`, and `from_expectation` name one law. Gamma and GIG `__init__` take classical parameters. Marginal GH has no `from_natural`. Distribution objects stay immutable. Solver gradients and Hessians stay in natural coordinates.

Batch EM stops on an Aitken gap of the mean log-likelihood, or the penalized objective for scalar MAP shrinkage. Incremental EM runs `max_steps` and returns `converged=None`.

`log_prob` is one observation. Batch it with `jax.vmap` in float64. The JAX GIG solve has no host callback. `jit` can hide a concrete `fit` check.

`none`, `det_sigma_one`, `det_sigma_x`, and `a_eq_b` must not change `log_prob`. `GeneralizedHyperbolic.fit` defaults to `det_sigma_one`, not `none`. `BatchEMFitter` defaults to `none`. `B_POST_FLOOR` applies only at prior scale zero.

## High risk and low risk

High risk: `normix/utils/bessel.py`, distributions, the log-partition triad, solvers, and `normix/fitting/`.

Lower risk: a test that keeps its oracle, marker, and tolerance; notebooks and prose. A looser tolerance is not routine. A move to `slow`, `stress`, `integration`, or `gpu` changes coverage. `benchmarks/quadrature_reference.py` is an oracle. `asv_bench/results/` feeds the dashboard.

Ask Xiang before `.github/workflows/`, release-please, secrets, the public API, a design row, backend dispatch, or automatic GIG CPU offload. Design rows live in `docs/design/` and `dev-notes/design/design.md`.

## What a pull request must show

Run `uv run ruff check normix/ tests/`.
Run `uv run pytest tests/ -q`.
That run skips `slow`, `stress`, `integration`, and `gpu`.

When it applies, paste the docs build, a figure or `benchmarks/compare.py` delta, a convergence plot, or the Lean build and axiom audit under `formal/`.

For numerics, paste `asv continuous` from `asv_bench/README.md` (`Bessel|GIGFromExpectation`, factor 1.5). The hosted path-filtered job is CPU-only. A local run may include CUDA on Linux. That line checks speed, not correctness.

At a boundary, use SciPy or `tests/data/bessel_reference.json`. `test_regularization_preserves_log_prob` only checks that a rescale leaves `log_prob` unchanged. The same file also checks the determinant target.

Finite output can hide a shared bug or a skipped marker. In Docs, external links are advisory. `Docs (full re-execution)` fails a broken link before the release site deploys.

## What to ignore

Enforce Ruff, `L_Sigma`, and public return annotations. Ignore personal names and unforced refactors.

## If a bad merge lands

On `master`, CI runs Ruff, `pytest tests/ -q`, wheel smoke, docstring example, and `plotting-tests`. The README runner skips a placeholder block. Docs runs `scripts/check_doc_links.sh` and `sphinx-build -W`, then deploys. `leak-check` and release-please run.

If `master` breaks, hold the release pull request. Revert the bad squash SHA in a revert pull request. Confirm the failed check is green on the new `master`. Think before merging the release pull request.

Whoever merges owns that merge. Watch CI, Docs, leak-check, and `plotting-tests` on that SHA until they finish. Design guard (job `advise`) is advisory and runs on the pull request only. Propose the fix or the revert, and write any handoff in the pull request. Log the pull request, the break, and the step that should catch it in `dev-notes/reviews/mistakes.md`.
