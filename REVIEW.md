# Review

Merging is not releasing. The release pull request creates the tag and runs `publish.yml`. A revert cannot retrieve the uploaded wheel.

## What must stay true

The worst failure is a finite but wrong density or log-likelihood. Watch the moment boundaries too. Symmetric normal-inverse-gamma with shape `alpha = 1/2` is Cauchy, and its mean is infinite, not `mu`.

Keep the closed forms for GH special cases. Converting parameters or rescaling a mixture must preserve its marginal density.

The E-step mean log-likelihood should agree with the mean marginal log-likelihood on the same data. Batch EM reports convergence against the objective it fits. Incremental EM reports completion of a fixed step budget.

## High risk and low risk

High risk: `normix/utils/bessel.py`, distributions, the log-partition triad, solvers, and `normix/fitting/`.

Lower risk: a test that keeps its oracle, marker, and tolerance; notebooks and prose. A looser tolerance is not routine. A move to `slow`, `stress`, `integration`, or `gpu` changes coverage. `benchmarks/quadrature_reference.py` is an oracle. `asv_bench/results/` feeds the dashboard.

Test changes: if a pull request changes or removes an existing assertion, loosens a tolerance, adds `skip`, `xfail`, or `importorskip`, or moves a test out of the default run, the reviewer lists each change separately with its reason. The merge card states these changes.

Ask Xiang before `.github/workflows/`, release-please, secrets, the public API, a design row, backend dispatch, or automatic GIG CPU offload. Design rows live in `docs/design/` and `dev-notes/design/design.md`.

## What a pull request must show

Run `uv run ruff check normix/ tests/`.
Run `uv run pytest tests/ -q`.
That run skips `slow`, `stress`, `integration`, and `gpu`.

When it applies, paste the docs build, a figure or `benchmarks/compare.py` delta, a convergence plot, or the Lean build and axiom audit under `formal/`.

For numerics, paste `asv continuous` from `asv_bench/README.md` (`Bessel|GIGFromExpectation`, factor 1.5). The hosted path-filtered job is CPU-only. A local run may include CUDA on Linux. That line checks speed, not correctness.

For boundary changes, follow `.agents/skills/normix-boundaries/SKILL.md`. Require independent references and backend agreement in `tests/test_boundary_contract.py`. Check both marginal density and target constraints after rescaling.

Finite output can hide a shared bug or a skipped marker. In Docs, external links are advisory. `Docs (full re-execution)` fails a broken link before the release site deploys.

Under `jit`, tracing skips the empty and nonfinite sample check in `fit`, so validate samples first. Traced weights keep runtime validation.

The pull request lists the values, assumptions, and design choices the change relies on that the task did not specify. If there are none, say so.

## What to ignore

Enforce Ruff, `L_Sigma`, and public return annotations. Ignore personal names and unforced refactors.

## If a bad merge lands

On `master`, CI runs Ruff, `pytest tests/ -q`, wheel smoke, docstring example, and `plotting-tests`. The README runner skips a placeholder block. Docs runs `scripts/check_doc_links.sh` and `sphinx-build -W`, then deploys. `leak-check` and release-please run.

If `master` breaks, hold the release pull request. Revert the bad squash SHA in a revert pull request. Confirm the failed check is green on the new `master`. Think before merging the release pull request.

Whoever merges owns that merge. Watch CI, Docs, leak-check, and `plotting-tests` on that SHA until they finish. Design guard (job `advise`) is advisory and runs on the pull request only. Propose the fix or the revert, and write any handoff in the pull request. Log the pull request, the break, and the step that should catch it in `dev-notes/reviews/mistakes.md`.
