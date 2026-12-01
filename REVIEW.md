# Review

Merging is not releasing. Publishing a release to PyPI is separate and irreversible. Think before it.

This file is guidance only. It adds no script and no workflow.

## What must stay true

The worst failure is a finite wrong density, log-likelihood, or moment for GH, VG, NIG, or normal-inverse-gamma. A crash is easier to see.

`log_kv` and `log_kv_moments` are the only production Bessel path. A bad value at a small argument, a large argument, or a large order enters the GIG log-partition. That error then enters the GH density and the GH EM objective. Keep `scipy.special.kv` and `kve` as test oracles.

Keep the closed forms for NIG, variance-gamma, and normal-inverse-gamma. `from_classical`, `from_natural`, and `from_expectation` must name the same law. A round trip can share one bug in both directions. Solver gradients and Hessians stay in natural coordinates.

EM stops on the Aitken gap of the mean log-likelihood. Reported convergence on the wrong likelihood is severe. Distribution objects stay immutable.

`log_prob` takes one observation. Batch it with `jax.vmap`. Keep float64 on. The JAX GIG solve must not use a host callback. A concrete `fit` check can disappear under `jit`.

The fit modes `none`, `det_sigma_one`, `det_sigma_x`, and `a_eq_b` only move the scale orbit. They must leave `log_prob` unchanged, and they stay off unless `fit` selects them. Apply `B_POST_FLOOR` only when the prior GIG scale is exactly zero. Ask before changing `__all__`, a stored field, or `fit`. Do not edit the version by hand.

## High risk and low risk

High risk: `normix/utils/bessel.py`, distribution modules, the log-partition triad, η→θ solvers, and `normix/fitting/`.

Low risk: tests that keep their oracles and tolerances, `asv_bench/` result files, `benchmarks/`, `notebooks/`, and prose in `docs/` or `dev-notes/`.

Ask Xiang before you start on `.github/workflows/`, release-please, secrets, the public API, or a design row in `dev-notes/design/design.md`.

## What a pull request must show

Paste the command and the full result.

Run `uv run ruff check normix/ tests/`.
Run `uv run pytest tests/ -q`.
That pytest command skips `slow`, `stress`, `integration`, and `gpu`.

For a numerical change, paste before and after from `cd asv_bench && uv run asv continuous --factor 1.5 --split -b 'Bessel|GIGFromExpectation' master HEAD`.
That command is the CPU tripwire. It is not the release trend.

Compare a boundary case with an independent reference. Use SciPy for Gamma, inverse-gamma, and inverse-Gaussian. Use `tests/data/bessel_reference.json` for `log_kv`. Use `tests/test_regularizations.py` when the scale orbit moves.

A finite log-density is not evidence of correctness. Trust the pasted output and the independent reference. The same output cannot catch a test that encodes the bug, a shared round-trip error, a skipped marker, or a GPU timing shift. The ASV line is a CPU speed check at factor 1.5, not a correctness check. `design-guard` and the external link check do not fail the build.

## What to ignore

Ignore style that Ruff does not select. The selected rules are F, E9, B, BLE001, S110, S112, RUF100, TID251, and NPY.

Ignore a naming bikeshed and a refactor that no failing check requires.

## If a bad merge lands

On `master`, CI runs Ruff, `pytest tests/ -q`, the wheel smoke test, the README blocks, and the module-docstring fit. Docs CI runs `scripts/check_doc_links.sh` and `sphinx-build -W`, then deploys the site. `leak-check` and release-please also run. ASV runs on the pull request, not again after the merge.

Revert the squash commit on `master` before anyone merges the release pull request. A `docs` commit still opens or updates that pull request. After the tag, the PyPI publish is outside this repository.

The repo's maintaining agent watches the first post-merge signal and proposes a fix or a revert. If that watch misses the failure, add a short entry to `dev-notes/reviews/mistakes.md`.
