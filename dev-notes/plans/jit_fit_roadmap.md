# Roadmap 3 — JIT-compilable fitting

This plan is the change list for making `BatchEMFitter.fit` compilable,
together with the decisions of 4 December 2026. The agreed order is
A1, B1, B2, C, D1, D2, E, F. A2 was placed immediately after B2 on
7 December 2026.

B1 and B2 here are not the diagnostic report's B1 and B2 on moment existence
and inverse-gamma conditional moments.

Use one small draft PR per step. See
[EM framework §6.3](../../docs/design/em_framework.md#63-planned-jittable-fit)
for the public fit contract.

## A1. Pin today's behaviour

Limit A1 to documentation and tests. Clarify the JIT support described in
the [capabilities guide](../../docs/user_guide/capabilities.md) and the EM
framework. The `'cpu'` backend uses host NumPy/SciPy and cannot trace.
The `'jax'` backend traces and runs on the arrays' device.

- Save golden outputs for NIG, VG and GH across unweighted, weighted and
  `track_ll` fits. Check Python field types, zero iterations, divergence and
  solver failure in `tests/test_em_regression.py`.
- Document and test both history quirks. A failed attempt gives different
  log-likelihood lengths in the scan and Python loop. With `verbose=1` and
  `track_ll=False`, the scan returns the last accepted objective alone.
- Add strict expected failures in `tests/test_jit_contract.py` for an outer
  `jit` around JAX/JAX `fit`, MCECM, `eta_update` and GH `default_init`.

## B1. Extract the core

Split `_fit_scan` into a pure, fixed-shape `_em_core` and an eager finaliser.
Cache the core at module scope with `eqx.filter_jit`. Keep the scan equations,
the Python loop and the public API. Restore location once with `_restore_location`.

The finaliser trims histories, casts scalars and prints. Measure
`elapsed_time` through `block_until_ready`. This may include compilation
on a cache miss.

Unify histories in both drivers. Record one `param_changes` entry per attempt.
Only `track_ll` enables `log_likelihoods`, with one entry per attempt and
NaN on failure. Both tracked histories have length `n_iter`. Use `verbose`
only for printing.

Except for these history changes, match the A1 results bit for bit. Check
all outcomes, accepted and failed rows, zero budget and large locations.
Check field types and a pickle round trip while `EMResult` is still a dataclass.

## B2. Expose `fit(trim=False)` and one `EMResult`

Make `EMResult` an `eqx.Module` with a static `padded` field. Keep
`BatchEMFitter.fit(..., trim=True)` as the eager default. Add `trim=False`
on the scan path. Require `e_step_backend='jax'` and `m_step_backend='jax'`
for `trim=False`. Reject `verbose >= 2` in this mode.

Return `padded=True`, scalar arrays for the count and flags, and
`elapsed_time=None`. Use buffers of shape `(max_iter,)`. Mark the first
`n_iter` entries with `mask` and pad the rest with NaN. Limit tracing to
the built-in histories and defer a public `trace_fn`. Add host-side
`trim()` and `plot()`. Document the change to `eqx.tree_equal` semantics for `==`.

- Return the whole padded result under an outer `jit`. Compare the model,
  flags, count and masked histories with eager fitting. Check NaN tails,
  `trim()` equivalence apart from timing, two-lane `vmap` and the plotting example.
- Check eager Python types, history lengths, field order, `dataclasses.replace`,
  immutability, equality and pickle round trips for both forms. Check that
  `padded` stays out of the pytree leaves and incremental `converged` stays `None`.
- Check eager CPU fields and reject `trim=False` with either CPU backend.

## A2. Tracer guard

If either backend is `'cpu'`, reject traced inputs at entry to `BatchEMFitter.fit`.
Raise a `ValueError` naming the backend. Test traced models, data and weights
with a CPU E-step or M-step, including GH. Verify that eager CPU fits still succeed.

## C. GH warm starts

Call the core from both dense and factor GH `default_init` methods. Update
their docstrings. Rank candidates by the log-likelihood of each returned model.
Test both methods under an outer `jit`, with and without weights. Check
the factor rank and verify that each fit selects the same candidate as before.

## D1. MCECM in the core

Support MCECM in `fit(trim=False)` by dispatching to `_mcecm_step` in the core.
Check the order of regularisation and use of the first E-step's objective.
Compare final models with the Python loop, including weighted fits and factor models.

## D2. Carry eta state without mutating the fitter

Pass the recentred `eta_update` rule through preparation, updates and penalties
in both drivers. Carry its state in the loop. Require traceable custom rules
for `trim=False` and give a clear error otherwise. Keep the Python path for
eager custom rules.

Test every built-in rule, nested and per-field shrinkage, weighted effective
counts, translated and factor priors, and a custom rule with a host-only branch.
Reuse the same fitter after an exception.

## E. Early exit and differentiation

Share the logic for each attempted step across both loops. By default,
`fit(trim=False)` uses `differentiable=False` and stops early with
`lax.while_loop` and preallocated buffers.
With `differentiable=True`, use `lax.scan` and freeze the state after stopping
so reverse mode can differentiate the whole fit.

Compare both loops on convergence, budget exhaustion, divergence and solver
failure. Check scan gradients against finite differences and the reverse-mode
error for the raw while loop. Test different stopping times under `vmap`
and cache reuse at fixed shapes.

## F. Backend defaults

Benchmark explicit E-step and M-step backend pairs on CPU and CUDA in
`asv_bench/benchmarks/em.py` and `benchmarks/bench_gh_paths.py`. Separate
compilation from warm timings. Compare iteration counts, log-likelihoods
and fitted parameters. Document the results in the solver notes.

Keep the backend defaults, including `m_step_backend='cpu'`. Any change
requires a separate PR and explicit approval.
