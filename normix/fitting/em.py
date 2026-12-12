"""EM fitters for normix distributions.

Model knows math, fitter knows iteration.

``BatchEMFitter`` is batch EM with a dual-loop architecture (``lax.scan``
when both backends are JAX, otherwise a Python for-loop).
``IncrementalEMFitter`` is online / mini-batch EM with pluggable eta
update rules.
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, replace
from typing import Any, NamedTuple, Optional

import equinox as eqx
import jax
import jax.numpy as jnp

from normix.exponential_family import _check_backend, _normalize_sample_weight, _weighted_mean
from normix.fitting.shrinkage_targets import _em_reference_eta
from normix.fitting.solvers import SolverDidNotConverge
from normix.fitting.eta import NormalMixtureEta, StudentTEta
from normix.fitting.eta_rules import AffineUpdate, Shrinkage
from normix.mixtures.marginal import _FullCovarianceMixture



def _materialize_incremental_subkeys(key: jax.Array, max_steps: int) -> jax.Array:
    """Stack PRNG keys for each incremental step via a sequential ``split`` chain.

    Matches RNG usage of iterating ``jax.random.split`` in a Python loop, so a
    :func:`~jax.lax.scan` replay uses the same subkeys batching over steps.
    """
    if max_steps <= 0:
        return jnp.empty((0, *key.shape), dtype=key.dtype)
    rows: list[jax.Array] = []
    k = key
    for _ in range(max_steps):
        k, sk = jax.random.split(k)
        rows.append(sk)
    return jnp.stack(rows)


def _translate_location_moments(eta, center: jax.Array):
    """Express moments of the shifted observation in coordinates about zero."""
    shifted = eqx.tree_at(lambda e: e.origin, eta, eta.origin - center)
    return shifted.rebase(jnp.zeros_like(eta.origin))


def _recenter_eta_update(model, rule, center: jax.Array):
    """Translate a prior into the fit coordinates using its explicit origin.

    Factor latent moments are recomputed from the translated six statistics
    at the centered model. Rules without an ``eta0`` are unchanged.
    """
    if rule is None or not hasattr(rule, "eta0"):
        return rule
    base = _recenter_eta_update(model, rule.base, center)
    if rule.eta0 is None:
        return type(rule)(base, _em_reference_eta(model), rule.tau)
    eta0 = _translate_location_moments(rule.eta0, center)
    if hasattr(eta0, "E_ZZT") and hasattr(model, "_z_stats_from_six"):
        s7, s8, s9, s10 = model._z_stats_from_six(
            eta0.E_inv_Y, eta0.E_Y, eta0.E_X,
            eta0.E_X_inv_Y, eta0.E_XXT_inv_Y,
        )
        eta0 = eqx.tree_at(
            lambda e: (
                e.E_XZT_inv_sqrtY, e.E_Z_inv_sqrtY, e.E_Z_sqrtY, e.E_ZZT,
            ),
            eta0,
            (s7, s8, s9, s10),
        )
    return type(rule)(base, eta0, rule.tau)


def _has_scatter_prior(rule) -> bool:
    """Does the update explicitly blend prior second moments into the scatter?"""
    if isinstance(rule, Shrinkage):
        if _has_scatter_prior(rule.base):
            return True
        scatter = getattr(rule.tau, "E_XXT_inv_Y", rule.tau)
    elif isinstance(rule, AffineUpdate) and rule.a is not None:
        scatter = rule.a.E_XXT_inv_Y
    else:
        return False
    if isinstance(scatter, jax.core.Tracer):
        return True
    scatter = jnp.asarray(scatter)
    if isinstance(rule, Shrinkage):
        if scatter.ndim == 2 and scatter.shape[0] == scatter.shape[1]:
            positive = jnp.diag(scatter) > 0
        else:
            positive = scatter > 0
        return bool(scatter.size) and bool(jnp.all(positive))
    square = (
        scatter.ndim == 2
        and scatter.shape[0] == scatter.shape[1]
        and scatter.shape[0] > 0
        and bool(jnp.all(jnp.isfinite(scatter)))
    )
    if not square:
        return False
    scatter = 0.5 * (scatter + scatter.T)
    return bool(jnp.linalg.eigvalsh(scatter)[0] > 0)


def _validate_fit_data(
    X: jax.Array, sample_weight: Optional[jax.Array] = None, *, model=None, eta_update=None,
) -> Optional[jax.Array]:
    """Validate observations and weights, and check sample support for a dense fit.

    Return normalized weights. The scatter warning needs concrete data and
    weights. Traced weights retain their runtime domain check.
    """
    if isinstance(X, jax.core.Tracer):
        return _normalize_sample_weight(sample_weight, X.shape[0])
    if X.ndim == 0 or X.size == 0 or X.shape[0] == 0:
        raise ValueError("fit received an empty sample")
    finite = jnp.all(jnp.isfinite(X))
    if isinstance(finite, jax.core.Tracer):
        return _normalize_sample_weight(sample_weight, X.shape[0])
    if not bool(finite):
        raise ValueError("fit requires every observation to be finite")
    weights = _normalize_sample_weight(sample_weight, X.shape[0])
    if isinstance(model, _FullCovarianceMixture) and not isinstance(weights, jax.core.Tracer):
        n = X.shape[0]
        if weights is not None:
            n = int(jnp.count_nonzero(jnp.asarray(sample_weight, dtype=jnp.float64) > 0))
        if n <= model.d and not _has_scatter_prior(eta_update):
            warnings.warn(
                f"With n={n} positive-weight observations in d={model.d} dimensions, "
                "the centered sample scatter is singular. Use covariance shrinkage, "
                "a factor model, or more data to estimate the dispersion.",
                UserWarning, stacklevel=2,
            )
    return weights


def _inexact_finite(tree) -> jax.Array:
    """True when every floating leaf of ``tree`` is finite."""
    ok = jnp.ones((), dtype=jnp.bool_)
    for leaf in jax.tree.leaves(tree):
        dtype = getattr(leaf, "dtype", None)
        if dtype is not None and jnp.issubdtype(dtype, jnp.inexact):
            ok = ok & jnp.all(jnp.isfinite(leaf))
    return ok


def _mixing_finite(model) -> jax.Array:
    """True when the subordinator parameters are finite."""
    return _inexact_finite(model.subordinator())


_OK, _SOLVER_FAILED, _DIVERGED = 0, 1, 2


def _finish_fit(result: "EMResult", center: jax.Array, options: dict) -> "EMResult":
    """Restore location and report an active degrees-of-freedom bound."""
    model = result.model.replace(mu=result.model.mu + center)
    bound = None
    if hasattr(model, "_active_nu_bound") and result.n_iter and not result.solver_failed:
        bound = model._active_nu_bound(options)
    return replace(result, model=model, nu_bound=bound)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EMResult:
    """Result of an EM fitting procedure.

    ``converged``, ``diverged``, and ``solver_failed`` are separate.
    Tolerance met is ``converged=True``. A non-finite normal-block change
    or objective is ``diverged=True``: the last finite model is kept.
    A non-finite mixing distribution after the M-step is
    ``solver_failed=True``, again with the last finite model kept.
    On the Python loop, :class:`~normix.fitting.solvers.SolverDidNotConverge`
    or ``ValueError`` sets the same flag.
    Incremental EM applies the same rule to every update.
    Exhausting ``max_iter`` leaves all three false. They are not
    opposites.

    For Student-t fits, ``nu_bound`` is ``"lower"`` or ``"upper"`` when
    the estimate reaches an endpoint. Otherwise it is ``None``.

    On the batch scan path, ``elapsed_time`` measures wall-clock seconds
    from the core call until all its outputs are ready. It includes
    compilation on a cache miss.
    """
    model: Any                              # fitted distribution (eqx.Module)
    log_likelihoods: Optional[jax.Array]    # (n_iter,) conjugacy mean LL, or None
    param_changes: jax.Array                # (n_iter,) hybrid-RMS diagnostic
    n_iter: int
    converged: Optional[bool]               # None for IncrementalEMFitter (no convergence criterion)
    elapsed_time: float                     # wall-clock seconds
    diverged: bool = False                  # True when a non-finite iterate was reverted
    solver_failed: bool = False             # True when mixing parameters were non-finite
    nu_bound: str | None = None


# ---------------------------------------------------------------------------
# BatchEMFitter
# ---------------------------------------------------------------------------

class BatchEMFitter:
    """
    Batch EM / MCECM algorithm with dual-loop architecture.

    **EM** (default): E-step → M-step (all params) → regularize.

    **MCECM**: E-step → M-step (normal params only) → regularize →
    E-step → M-step (subordinator only).

    Convergence is the Aitken remaining gap of the mean log-likelihood
    :math:`\\ell_n` (nats per observation) from the E-step conjugacy
    identity; stop when :math:`\\ell_\\infty - \\ell_{t+1} <` ``tol``.
    Three consecutive :math:`\\ell` values are required, so the earliest
    stop is ``n_iter=3``. Hybrid-scale RMS on
    :meth:`~normix.mixtures.marginal.MarginalMixture.em_convergence_params`
    is recorded in :attr:`EMResult.param_changes` as a diagnostic, not
    the stop. Covariance regularisations leave the density unchanged, so
    they share this criterion. Under scalar-:math:`\\tau` MAP shrinkage
    the tracked sequence is the penalised objective.

    Loop selection is automatic:
      - lax.scan when both backends are 'jax', verbose <= 1, algorithm='em',
        and no eta_update rule
      - Python for-loop otherwise

    Parameters
    ----------
    algorithm : str
        'em' (default) or 'mcecm'.
    max_iter : int
        Maximum number of iterations.
    tol : float
        Convergence tolerance on the Aitken remaining gap of
        :math:`\\ell_n` in nats per observation. ``tol=1e-3`` means the
        extrapolated remaining improvement is less than :math:`10^{-3}`
        nats/obs.
    verbose : int
        0 = silent, 1 = summary, 2 = per-iteration table.
    regularization : str
        Strategy applied after each M-step:

        * ``'none'`` — no regularization.
        * ``'det_sigma_one'`` — enforce :math:`|\\Sigma| = 1` (the
          original GH convention; equivalent to
          ``regularize_det_sigma(target_log_det=0)``).
        * ``'det_sigma_x'`` — enforce :math:`|\\Sigma| = |\\Sigma_0|`
          where :math:`\\Sigma_0` is the dispersion of the *initial*
          model passed to :meth:`fit`. Useful when comparing GH /
          FactorGH parameters against VG / NIG / NInvG, which leave
          :math:`|\\Sigma|` at the empirical scale.
        * ``'a_eq_b'`` — rescale the GIG subordinator so
          :math:`a = b = \\sqrt{ab}`. Trivial no-op for VG / NInvG /
          MultivariateNormal.
    e_step_backend : str
        'jax' (default) or 'cpu'.
    m_step_backend : str
        'jax' or 'cpu' (default, faster for GIG).
    m_step_method : str
        'newton' (default), 'lbfgs', or 'bfgs'.
    eta_update : EtaUpdateRule or None
        Optional eta combination rule (e.g. ``Shrinkage(IdentityUpdate(),
        eta0, tau)``). When set, the E-step output is transformed before
        the M-step.
    track_ll : bool
        When ``True``, record the per-iteration conjugacy mean
        log-likelihood (the Aitken sequence) in
        :attr:`EMResult.log_likelihoods`. A failed attempt records NaN.
        With tracking disabled the field is ``None`` at every verbosity.
        The accepted values are :math:`\\ell_n(\\theta_t)` at the
        E-step parameters, not a second Bessel pass through
        :meth:`~normix.mixtures.marginal.MarginalMixture.marginal_log_likelihood`.
    m_step_kwargs : dict or None
        Extra keyword arguments forwarded verbatim to every ``m_step`` /
        ``m_step_subordinator`` call (in addition to ``backend`` and
        ``method``). Used to thread estimand controls such as the VG
        ``alpha_min`` shape bound down to the subordinator's
        ``from_expectation``. Values must be static (e.g. Python floats) to
        stay compatible with the ``lax.scan`` path. ``None`` = no extras.
    """

    _REGULARIZATIONS = ('none', 'det_sigma_one', 'det_sigma_x', 'a_eq_b')

    def __init__(
        self,
        *,
        algorithm: str = 'em',
        max_iter: int = 200,
        tol: float = 1e-3,
        verbose: int = 0,
        regularization: str = 'none',
        e_step_backend: str = 'jax',
        m_step_backend: str = 'cpu',
        m_step_method: str = 'newton',
        eta_update=None,
        track_ll: bool = False,
        m_step_kwargs: Optional[dict] = None,
    ):
        if algorithm not in ('em', 'mcecm'):
            raise ValueError(f"algorithm must be 'em' or 'mcecm', got {algorithm!r}")
        if regularization not in self._REGULARIZATIONS:
            raise ValueError(
                f"regularization must be one of {self._REGULARIZATIONS}, "
                f"got {regularization!r}")
        _check_backend(e_step_backend, name="e_step_backend")
        _check_backend(m_step_backend, name="m_step_backend")
        self.algorithm = algorithm
        self.max_iter = max_iter
        self.tol = tol
        self.verbose = verbose
        self.regularization = regularization
        self.e_step_backend = e_step_backend
        self.m_step_backend = m_step_backend
        self.m_step_method = m_step_method
        self.eta_update = eta_update
        self.track_ll = track_ll
        self.m_step_kwargs = dict(m_step_kwargs) if m_step_kwargs else {}
        # Test hook (1-based step). ``tests/test_em_regression.py``.
        self._force_nonfinite_at_step: int | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(
        self, model, X: jax.Array, *, sample_weight: Optional[jax.Array] = None,
    ) -> EMResult:
        """
        Run batch EM or MCECM. Auto-selects lax.scan or Python loop.

        Parameters
        ----------
        model : MarginalMixture
            Initial marginal distribution.
        X : jax.Array
            Data array, shape ``(n, d)``.
        sample_weight : jax.Array, optional
            Finite, nonnegative observation weights, shape ``(n,)``,
            with positive total weight. Normalized to sum to one for
            sufficient statistics, centering, and log-likelihood.
            Eta update rules receive the effective sample size
            :math:`(\\sum_i w_i)^2 / \\sum_i w_i^2` as ``batch_size``.
            ``None`` retains the unweighted path.

        Returns
        -------
        EMResult with fitted model, convergence diagnostics, and timing.

        ``X`` is centered at its sample mean before any statistic is
        accumulated, and that mean is added back onto ``mu``. ``gamma``,
        ``Sigma``, and the subordinator are unchanged by the shift. A
        model-based shrinkage target uses a finite reference in these
        coordinates. An explicit prior is translated to the fit coordinates.

        Warns
        -----
        UserWarning
            A full-covariance fit without a scatter prior has at most as
            many positive-weight observations as dimensions. Student-t fits
            also check for excessive weight at a single observation.

        """
        X = jnp.asarray(X, dtype=jnp.float64)
        sample_weight = _validate_fit_data(
            X, sample_weight, model=model, eta_update=self.eta_update)
        if hasattr(model, "_prepare_fit"):
            model = model._prepare_fit(X, sample_weight, self.m_step_kwargs,
                                       scatter_prior=_has_scatter_prior(self.eta_update))
        return self._fit_validated(model, X, sample_weight)

    def _fit_validated(self, model, X, sample_weight) -> EMResult:
        """Fit a validated sample with normalized observation weights."""
        center = _weighted_mean(X, sample_weight)
        X = X - center
        model = model.replace(mu=model.mu - center)
        saved_rule = self.eta_update
        self.eta_update = _recenter_eta_update(model, saved_rule, center)
        try:
            dist_name = type(model).__name__

            target_log_det = None
            if self.regularization == 'det_sigma_x':
                target_log_det = jnp.asarray(
                    model.log_det_sigma(), dtype=jnp.float64)

            use_scan = (
                self.algorithm == 'em'
                and self.e_step_backend == 'jax'
                and self.m_step_backend == 'jax'
                and self.verbose <= 1
                and self.eta_update is None
            )

            if use_scan:
                if self.verbose >= 1:
                    print(
                        f"EM [lax.scan] {dist_name}: "
                        f"backend=jax, tol={self.tol:.0e}, "
                        f"max_iter={self.max_iter}"
                    )
                result = self._fit_scan(model, X, target_log_det, sample_weight)
            else:
                if self.verbose >= 1:
                    self._print_header(dist_name)
                result = self._fit_loop(model, X, target_log_det, sample_weight)
        finally:
            self.eta_update = saved_rule
        return _finish_fit(result, center, self.m_step_kwargs)

    # ------------------------------------------------------------------
    # Pure EM / MCECM step (no prints, no float(), no list.append())
    # ------------------------------------------------------------------

    def _step(self, model, X, eta_state=None, *, target_log_det=None, sample_weight=None):
        """One iteration (EM or MCECM).

        Returns ``(new_model, max_change, eta_state, objective)``.
        ``objective`` is :math:`\\ell_n(\\theta_t)` from the E-step (MCECM:
        first E-step of the cycle), plus the MAP penalty when
        ``_penalized_objective`` applies.
        """
        if self.algorithm == 'mcecm':
            return self._mcecm_step(
                model, X, eta_state, target_log_det=target_log_det, sample_weight=sample_weight)
        return self._em_step(
            model, X, eta_state, target_log_det=target_log_det, sample_weight=sample_weight)

    def _em_step(self, model, X, eta_state=None, *, target_log_det=None, sample_weight=None):
        """One EM iteration: E → (eta_update) → M(all) → regularize.

        Returns ``(model, max_change, eta_state, objective)``.
        """
        prev_params = model.em_convergence_params()

        weight_kwargs = {} if sample_weight is None else {'sample_weight': sample_weight}
        estep = model.e_step(X, backend=self.e_step_backend, **weight_kwargs)
        eta, log_lik = estep.eta, estep.log_lik
        objective = self._penalized_objective(model, log_lik)

        if eta_state is not None:
            eta_prev, rule_state, step = eta_state
            eta, rule_state = self.eta_update(
                eta_prev, eta, step,
                X.shape[0] if sample_weight is None else 1.0 / jnp.sum(sample_weight ** 2),
                rule_state)
            eta_state = (eta, rule_state, step + 1)

        model = model.m_step(
            eta, backend=self.m_step_backend, method=self.m_step_method,
            **self.m_step_kwargs)
        model = self._regularize(model, target_log_det)

        max_change = _param_change(model.em_convergence_params(), prev_params)
        return model, max_change, eta_state, objective

    def _mcecm_step(self, model, X, eta_state=None, *, target_log_det=None, sample_weight=None):
        """One MCECM iteration: E → M_normal → regularize → E → M_subordinator.

        Returns ``(model, max_change, eta_state, objective)``. The
        objective is :math:`\\ell_n` from the first E-step of the cycle.
        """
        prev_params = model.em_convergence_params()

        weight_kwargs = {} if sample_weight is None else {'sample_weight': sample_weight}
        estep = model.e_step(X, backend=self.e_step_backend, **weight_kwargs)
        eta, log_lik = estep.eta, estep.log_lik
        objective = self._penalized_objective(model, log_lik)

        if eta_state is not None:
            eta_prev, rule_state, step = eta_state
            n_eff = X.shape[0] if sample_weight is None else 1.0 / jnp.sum(sample_weight ** 2)
            eta, rule_state = self.eta_update(eta_prev, eta, step, n_eff, rule_state)
            eta_state = (eta, rule_state, step + 1)

        model = model.m_step_normal(eta)
        model = self._regularize(model, target_log_det)

        eta = model.e_step(X, backend=self.e_step_backend, **weight_kwargs).eta
        if eta_state is not None and isinstance(eta, StudentTEta) and self._shrinks_reference_only():
            eta, _ = self.eta_update(eta_prev, eta, step, n_eff, rule_state)
        model = model.m_step_subordinator(
            eta, backend=self.m_step_backend, method=self.m_step_method,
            **self.m_step_kwargs)

        max_change = _param_change(model.em_convergence_params(), prev_params)
        return model, max_change, eta_state, objective

    def _shrinks_reference_only(self) -> bool:
        r"""True for :class:`~normix.fitting.eta_rules.Shrinkage` of an identity update.

        Only then can a refreshed E-step be shrunk again without a second
        running-average update.
        """
        from normix.fitting.eta_rules import IdentityUpdate, Shrinkage
        rule = self.eta_update
        return isinstance(rule, Shrinkage) and isinstance(rule.base, IdentityUpdate)

    def _map_penalty_applies(self, model) -> bool:
        r"""True when ``_penalized_objective`` adds the MAP term.

        Scalar-:math:`\tau` :class:`~normix.fitting.eta_rules.Shrinkage`
        wrapping :class:`~normix.fitting.eta_rules.IdentityUpdate` on a
        model that exposes joint :math:`(\theta,\psi)` and a matching target.
        Factor mixtures have no joint :math:`\theta`, so the penalty is skipped.
        """
        rule = self.eta_update
        if rule is None:
            return False
        from normix.fitting.eta_rules import IdentityUpdate, Shrinkage
        if not isinstance(rule, Shrinkage):
            return False
        if not isinstance(rule.base, IdentityUpdate):
            return False
        if type(rule.tau) is type(rule.eta0):
            return False
        joint = getattr(model, '_joint', None)
        return joint is not None and isinstance(rule.eta0, (NormalMixtureEta, StudentTEta))

    def _penalized_objective(self, model, log_lik: jax.Array) -> jax.Array:
        r"""MAP objective :math:`\ell_n + \tau(\theta\cdot\eta_0 - \psi)` when it is maximised.

        See ``_map_penalty_applies``. Otherwise returns :math:`\ell_n`.
        """
        if not self._map_penalty_applies(model):
            return log_lik
        rule = self.eta_update
        eta0 = rule.eta0
        joint = model.replace(mu=model.mu - eta0.origin)._joint
        eta0_flat = eta0._joint_vector()
        theta = joint.natural_params()
        psi = joint.log_partition()
        return log_lik + rule.tau * (jnp.dot(theta, eta0_flat) - psi)

    def _objective_should_increase(self, model) -> bool:
        """True when a negative :math:`\\Delta` is an EM bug, not an η-update artefact."""
        if self.eta_update is None:
            return True
        from normix.fitting.eta_rules import IdentityUpdate
        if isinstance(self.eta_update, IdentityUpdate):
            return True
        return self._map_penalty_applies(model)

    def _fit_scan(
        self, model: Any, X: jax.Array, target_log_det: jax.Array | None,
        sample_weight: jax.Array | None = None,
    ) -> EMResult:
        """Time the compiled scan and trim the result on the host."""
        config = dict(
            algorithm=self.algorithm, max_iter=self.max_iter, track_ll=self.track_ll,
            regularization=self.regularization, e_step_backend=self.e_step_backend,
            m_step_backend=self.m_step_backend, m_step_method=self.m_step_method,
            m_step_kwargs=self.m_step_kwargs,
        )
        # filter_jit treats NumPy scalars as arrays, even for the scan length.
        config, force_at = jax.tree.map(
            lambda x: x.item() if eqx.is_array(x) and x.ndim == 0 else x,
            (config, self._force_nonfinite_at_step),
        )
        tol = jnp.asarray(self.tol, dtype=jnp.float64)
        start = time.perf_counter()
        run = _em_core(
            model, X, sample_weight, target_log_det, tol,
            config=config, force_at=force_at,
        )
        jax.block_until_ready(run)
        elapsed = time.perf_counter() - start

        n_iter = int(run.n_iter)
        result = EMResult(
            model=run.model,
            log_likelihoods=None if run.log_likelihoods is None else run.log_likelihoods[:n_iter],
            param_changes=run.param_changes[:n_iter],
            n_iter=n_iter,
            converged=bool(run.converged),
            elapsed_time=elapsed,
            diverged=bool(run.diverged),
            solver_failed=bool(run.solver_failed),
        )
        if self.verbose >= 1:
            failed_attempts = int(result.diverged or result.solver_failed)
            _print_summary(result, run.last_ll if n_iter > failed_attempts else None)
        return result

    # ------------------------------------------------------------------
    # Python loop path (works with any backend, supports verbose >= 2)
    # ------------------------------------------------------------------

    def _fit_loop(self, model, X, target_log_det, sample_weight=None) -> EMResult:
        t_total = time.perf_counter()
        lls = []
        changes = []
        prev_ll = None
        ll_prev = None
        ll_prev2 = None
        n_iter = 0
        diverged = False
        solver_failed = False
        remaining = jnp.array(jnp.inf)
        max_change = jnp.array(jnp.inf)

        eta_state = None
        if self.eta_update is not None:
            eta_prev = _em_reference_eta(model)
            rule_state = self.eta_update.initial_state()
            eta_state = (eta_prev, rule_state, 0)

        if self.verbose >= 2:
            self._print_table_header()

        for i in range(self.max_iter):
            t_iter = time.perf_counter()
            prev_model = model
            try:
                model, max_change, eta_state, obj = self._step(
                    model, X, eta_state, target_log_det=target_log_det, sample_weight=sample_weight)
            except (SolverDidNotConverge, ValueError):
                solver_failed = True
                model = prev_model
                changes.append(jnp.array(jnp.nan))
                n_iter = i + 1
                if self.verbose >= 1:
                    print(
                        "  EM inner solver failed; keeping last finite iterate."
                    )
                break
            force_at = self._force_nonfinite_at_step
            if force_at is not None and (i + 1) == force_at:
                max_change = jnp.array(jnp.nan)
            dt = time.perf_counter() - t_iter
            changes.append(max_change)
            n_iter = i + 1

            if not bool(_mixing_finite(model)):
                model = prev_model
                solver_failed = True
                if self.verbose >= 1:
                    print(
                        "  EM inner solver failed (non-finite mixing "
                        "parameters); keeping last finite iterate."
                    )
                break

            if not (bool(jnp.isfinite(max_change)) and bool(jnp.isfinite(obj))):
                model = prev_model
                diverged = True
                if self.verbose >= 1:
                    print(
                        "  EM diverged (non-finite parameter change); "
                        "keeping last finite iterate."
                    )
                break

            remaining = jnp.array(jnp.inf)
            if n_iter >= 3:
                remaining = _aitken_remaining(obj, ll_prev, ll_prev2)

            if self.track_ll:
                lls.append(obj)

            if (
                self.verbose >= 1
                and self._objective_should_increase(prev_model)
                and ll_prev is not None
                and float(obj - ll_prev) < 0.0
            ):
                print(
                    "  EM objective decreased "
                    f"(Δ={float(obj - ll_prev):+.4e} nats/obs); "
                    "Aitken remaining is not a stop."
                )

            if self.verbose >= 2:
                dll_str = "    ---    "
                if prev_ll is not None:
                    dll_str = f"{float(obj - prev_ll):+.4e}"
                rem_str = (
                    f"{float(remaining):.4e}" if n_iter >= 3 else "   n/a   "
                )
                print(
                    f"  {n_iter:4d}  {float(obj):.6f}  {dll_str}  "
                    f"{rem_str}  {float(max_change):.4e}  {dt:.3f}s"
                )
                prev_ll = obj

            ll_prev2 = ll_prev
            ll_prev = obj

            if n_iter >= 3 and bool(remaining < self.tol):
                break

        elapsed = time.perf_counter() - t_total
        converged = (
            not diverged
            and not solver_failed
            and n_iter >= 3
            and bool(remaining < self.tol)
        )

        if self.track_ll and (solver_failed or diverged):
            lls.append(jnp.nan)
        result = EMResult(
            model=model,
            log_likelihoods=jnp.asarray(lls) if self.track_ll else None,
            param_changes=jnp.array(changes),
            n_iter=n_iter,
            converged=converged,
            elapsed_time=elapsed,
            diverged=diverged,
            solver_failed=solver_failed,
        )
        if self.verbose >= 2:
            self._print_footer(n_iter, converged, elapsed, ll_prev,
                               changes[-1] if changes else None,
                               float(remaining) if n_iter >= 3 else None)
        elif self.verbose == 1:
            _print_summary(result, ll_prev)
        return result

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _regularize(self, model, target_log_det=None):
        if self.regularization == 'none':
            return model
        if self.regularization == 'det_sigma_one':
            if hasattr(model, 'regularize_det_sigma'):
                return model.regularize_det_sigma(0.0)
            return model
        if self.regularization == 'det_sigma_x':
            if hasattr(model, 'regularize_det_sigma'):
                return model.regularize_det_sigma(target_log_det)
            return model
        if self.regularization == 'a_eq_b':
            if hasattr(model, 'regularize_a_eq_b'):
                return model.regularize_a_eq_b()
            return model
        return model

    def _print_header(self, dist_name: str):
        algo_label = "MCECM" if self.algorithm == 'mcecm' else "EM"
        sep = "=" * 60
        print(f"\n{sep}")
        print(f"  {algo_label} Fitting: {dist_name}")
        print(sep)
        loop = "lax.scan" if (
            self.algorithm == 'em'
            and self.e_step_backend == 'jax'
            and self.m_step_backend == 'jax'
        ) else "Python loop"
        print(f"  Algorithm    : {algo_label}")
        print(f"  Loop         : {loop}")
        print(f"  E-step       : {self.e_step_backend}")
        print(f"  M-step       : {self.m_step_backend} / {self.m_step_method}")
        print(f"  Regularize   : {self.regularization}")
        print(f"  Tolerance    : {self.tol:.1e} nats/obs (Aitken remaining)")
        print(f"  Max iters    : {self.max_iter}")

    def _print_table_header(self):
        print("-" * 60)
        print("  Iter    Log-Lik       ΔLL        remaining   |Δparams|   Time")
        print("-" * 60)

    def _print_footer(self, n_iter, converged, elapsed, final_ll, final_change,
                      remaining=None):
        sep = "=" * 60
        print(sep)
        status = "Converged" if converged else "NOT converged"
        print(f"  {status} after {n_iter} iterations ({elapsed:.2f}s)")
        if final_ll is not None:
            print(f"  Final log-likelihood : {final_ll:.6f}")
        if remaining is not None:
            print(f"  Aitken remaining     : {remaining:.4e}")
        if final_change is not None:
            print(f"  Final |Δparams|      : {final_change:.4e}")
        print(sep)


def _print_summary(result: EMResult, last_ll: jax.Array | None) -> None:
    if result.solver_failed:
        status = "Inner solver failed (non-finite mixing parameters; kept last finite model)"
    elif result.diverged:
        status = "Diverged (non-finite iterate; kept last finite model)"
    else:
        status = "Converged" if result.converged else "NOT converged"
    ll_str = f", E-step LL={float(last_ll):.6f}" if last_ll is not None else ""
    print(f"  {status} after {result.n_iter} iterations ({result.elapsed_time:.2f}s){ll_str}")


class _EMCoreResult(NamedTuple):
    model: Any
    converged: jax.Array
    diverged: jax.Array
    solver_failed: jax.Array
    n_iter: jax.Array
    last_ll: jax.Array
    param_changes: jax.Array
    log_likelihoods: jax.Array | None


@eqx.filter_jit
def _em_core(
    model: Any, X: jax.Array, sample_weight: jax.Array | None,
    target_log_det: jax.Array | None, tol: jax.Array, *,
    config: dict[str, Any], force_at: int | None,
) -> _EMCoreResult:
    """Run fixed-length EM on centered data and return one slot per scan step.

    Accept the converging model. A non-finite mixing update sets
    ``solver_failed``. A non-finite change or objective with finite mixing
    parameters sets ``diverged``. Both failures keep the previous model.
    After a stop the carry freezes and subsequent history slots contain NaN.
    """
    fitter = BatchEMFitter(**config)

    def body(carry, _):
        mdl, converged, diverged, solver_failed, n, ll_prev, ll_prev2 = carry
        mdl_new, max_change, _, obj = fitter._step(
            mdl, X, target_log_det=target_log_det, sample_weight=sample_weight)
        step_no = n + 1
        if force_at is not None:
            max_change = jnp.where(step_no == force_at, jnp.nan, max_change)
        mix_ok = _mixing_finite(mdl_new)
        iterate_ok = jnp.isfinite(max_change) & jnp.isfinite(obj)
        finite = iterate_ok & mix_ok
        done = converged | diverged | solver_failed
        remaining = _aitken_remaining(obj, ll_prev, ll_prev2)
        ready = step_no >= 3
        # Freeze flags after a prior stop so scan padding cannot
        # flip converged↔diverged on an already-accepted model.
        conv_new = ~done & finite & ready & (remaining < tol)
        solver_new = solver_failed | (~mix_ok & ~done)
        diverged_new = diverged | (~iterate_ok & mix_ok & ~done)
        keep_old = done | ~finite
        mdl_out = jax.tree.map(
            lambda new, old: jnp.where(keep_old, old, new), mdl_new, mdl)
        change_out = jnp.where(done, jnp.nan, max_change)
        n_out = n + jnp.where(done, 0, 1)
        ll_prev2_out = jnp.where(keep_old, ll_prev2, ll_prev)
        # Accepted objective, or the 0 initializer before any acceptance.
        ll_prev_out = jnp.where(keep_old, ll_prev, obj)
        carry_out = (
            mdl_out, converged | conv_new, diverged_new, solver_new, n_out,
            ll_prev_out, ll_prev2_out,
        )
        obj_out = jnp.where(keep_old, jnp.nan, obj) if fitter.track_ll else None
        return carry_out, (change_out, obj_out)

    init = (
        model, jnp.bool_(False), jnp.bool_(False), jnp.bool_(False),
        jnp.int32(0),
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray(0.0, dtype=jnp.float64),
    )
    carry, (changes, lls) = jax.lax.scan(body, init, None, length=fitter.max_iter)
    model, converged, diverged, solver_failed, n_iter, last_ll, _ = carry
    return _EMCoreResult(model, converged, diverged, solver_failed, n_iter, last_ll, changes, lls)


# ---------------------------------------------------------------------------
# IncrementalEMFitter
# ---------------------------------------------------------------------------

class IncrementalEMFitter:
    """
    Incremental EM with pluggable eta update rules.

    Replaces ``OnlineEMFitter`` and ``MiniBatchEMFitter``.  Processes data
    in random mini-batches, applies an :class:`~normix.fitting.eta_rules.EtaUpdateRule`
    to combine the running :math:`\\eta` with each batch estimate, then
    M-steps on the combined :math:`\\eta`.

    Parameters
    ----------
    eta_update : EtaUpdateRule
        How to combine running η with each batch estimate.
    batch_size : int
        Observations per batch.
    max_steps : int
        Number of batches to process (total budget).
    inner_iter : int
        1 = online (default); >1 = fine-tuning on each batch.
    verbose : int
        0 = silent; 1 = periodic summary.

        Scan path (**JAX backends only**):

        ``verbose`` must be ``0`` so diagnostics do not rely on Python
        side effects each step.

    regularization : str
        Same options as :class:`BatchEMFitter` —
        ``'none'`` | ``'det_sigma_one'`` | ``'det_sigma_x'`` |
        ``'a_eq_b'``.
    e_step_backend, m_step_backend, m_step_method : str
        Passed through to ``e_step`` / ``m_step``.
    m_step_kwargs : dict, optional
        Extra options for every M-step, including inner iterations.
    """

    _REGULARIZATIONS = BatchEMFitter._REGULARIZATIONS

    def __init__(
        self,
        *,
        eta_update=None,
        batch_size: int = 256,
        max_steps: int = 200,
        inner_iter: int = 1,
        verbose: int = 0,
        regularization: str = 'none',
        e_step_backend: str = 'jax',
        m_step_backend: str = 'cpu',
        m_step_method: str = 'newton',
        m_step_kwargs: Optional[dict] = None,
    ):
        if eta_update is None:
            from normix.fitting.eta_rules import RobbinsMonroUpdate
            eta_update = RobbinsMonroUpdate(tau0=10.0)
        if regularization not in self._REGULARIZATIONS:
            raise ValueError(
                f"regularization must be one of {self._REGULARIZATIONS}, "
                f"got {regularization!r}")
        _check_backend(e_step_backend, name="e_step_backend")
        _check_backend(m_step_backend, name="m_step_backend")
        self.eta_update = eta_update
        self.batch_size = batch_size
        self.max_steps = max_steps
        self.inner_iter = inner_iter
        self.verbose = verbose
        self.regularization = regularization
        self.e_step_backend = e_step_backend
        self.m_step_backend = m_step_backend
        self.m_step_method = m_step_method
        self.m_step_kwargs = dict(m_step_kwargs or {})

    def fit(self, model, X: jax.Array, *, key: jax.Array) -> EMResult:
        """Run incremental EM. Returns :class:`EMResult`.

        ``X`` is centered at its sample mean for the whole stream, and
        that mean is added back onto ``mu``. Model-based shrinkage uses
        the finite reference to the centered initial model.
        A full-covariance fit without a scatter prior warns when the
        whole sample has at most as many observations as dimensions.
        """
        X = jnp.asarray(X, dtype=jnp.float64)
        _validate_fit_data(X, model=model, eta_update=self.eta_update)
        if hasattr(model, "_prepare_fit"):
            model = model._prepare_fit(X, None, self.m_step_kwargs,
                                       scatter_prior=_has_scatter_prior(self.eta_update))
        center = jnp.mean(X, axis=0)
        X = X - center
        model = model.replace(mu=model.mu - center)
        saved_rule = self.eta_update
        self.eta_update = _recenter_eta_update(model, saved_rule, center)
        try:
            n = int(X.shape[0])
            bs = min(self.batch_size, n)
            dist_name = type(model).__name__

            target_log_det = None
            if self.regularization == 'det_sigma_x':
                target_log_det = jnp.asarray(
                    model.log_det_sigma(), dtype=jnp.float64)

            step_keys = _materialize_incremental_subkeys(key, self.max_steps)
            use_scan = (
                self.verbose == 0
                and self.e_step_backend == 'jax'
                and self.m_step_backend == 'jax'
            )

            if use_scan:
                result = self._fit_incremental_scan(
                    model, X, n, bs, step_keys, target_log_det)
            else:
                result = self._fit_incremental_python(
                    model, X, n, bs, step_keys, dist_name, target_log_det)
        finally:
            self.eta_update = saved_rule
        return _finish_fit(result, center, self.m_step_kwargs)

    def _incremental_m_step(self, model, eta, target_log_det):
        """Run one M-step and keep a failed Student-t update out of later steps.

        Returns ``(model, status)``. Status is ``_SOLVER_FAILED`` for a failed
        solve or non-finite subordinator, ``_DIVERGED`` for another non-finite
        leaf, and ``_OK`` otherwise. A failed update returns the input model.
        """
        try:
            updated = model.m_step(
                eta, backend=self.m_step_backend, method=self.m_step_method, **self.m_step_kwargs)
        except (SolverDidNotConverge, ValueError):
            if not isinstance(eta, StudentTEta):
                raise
            return model, _SOLVER_FAILED
        updated = self._regularize(updated, target_log_det)
        if not isinstance(eta, StudentTEta):
            return updated, _OK
        status = jnp.where(~_mixing_finite(updated), _SOLVER_FAILED,
                           jnp.where(~_inexact_finite(updated), _DIVERGED, _OK))
        failed = status != _OK
        return jax.tree.map(lambda old, new: jnp.where(failed, old, new), model, updated), status

    def _fit_incremental_scan(
        self,
        model,
        X: jax.Array,
        n_obs: int,
        batch_sz: int,
        step_keys: jax.Array,
        target_log_det,
    ) -> EMResult:
        t_total = time.perf_counter()

        eb = self.e_step_backend
        eta_init = _em_reference_eta(model)
        rs_init = self.eta_update.initial_state()

        bs_i = jnp.asarray(batch_sz, dtype=jnp.int32)

        if self.max_steps == 0:
            elapsed = time.perf_counter() - t_total
            return EMResult(
                model=model,
                log_likelihoods=None,
                param_changes=jnp.empty((0,), dtype=jnp.float64),
                n_iter=0,
                converged=None,
                elapsed_time=elapsed,
            )

        def outer_body(carry, inputs):
            model_c, eta_run, rule_state, failed_at, status = carry
            sk, step = inputs
            indices = jax.random.choice(
                sk, n_obs, shape=(batch_sz,), replace=False)
            X_batch = X[indices]

            prev_params = model_c.em_convergence_params()

            def inner_body(_, state):
                model_inner, inner_status = state
                eta = model_inner.e_step(X_batch, backend=eb).eta
                updated, now = self._incremental_m_step(model_inner, eta, target_log_det)
                return updated, jnp.where(inner_status == _OK, now, inner_status)

            step_status = jnp.int32(_OK)
            if self.inner_iter > 1:
                model_mid, step_status = jax.lax.fori_loop(
                    0, self.inner_iter, inner_body, (model_c, step_status))
                eta_new = _em_reference_eta(model_mid)
            else:
                model_mid = model_c
                eta_new = model_mid.e_step(X_batch, backend=eb).eta

            eta_run, rule_state = self.eta_update(
                eta_run, eta_new, step, bs_i, rule_state)
            model_next, now = self._incremental_m_step(model_mid, eta_run, target_log_det)
            step_status = jnp.where(step_status == _OK, now, step_status)

            max_change = _param_change(
                model_next.em_convergence_params(), prev_params)
            if isinstance(eta_run, StudentTEta):
                first = (failed_at == 0) & (step_status != _OK)
                failed_at = jnp.where(first, step + 1, failed_at)
                status = jnp.where(first, step_status, status)
                model_next, eta_run, rule_state = jax.tree.map(
                    lambda old, new: jnp.where(failed_at != 0, old, new),
                    carry[:3], (model_next, eta_run, rule_state))
                max_change = jnp.where(failed_at != 0, jnp.nan, max_change)
            return (model_next, eta_run, rule_state, failed_at, status), max_change

        scan_xs = (
            step_keys,
            jnp.arange(self.max_steps, dtype=jnp.int32),
        )

        init = (model, eta_init, rs_init, jnp.int32(0), jnp.int32(_OK))
        (final_model, _, _, failed_at, status), param_changes = jax.lax.scan(
            outer_body, init, scan_xs)
        failed_at = int(failed_at) if isinstance(eta_init, StudentTEta) else 0
        status = int(status)
        n_iter = failed_at or self.max_steps

        elapsed = time.perf_counter() - t_total

        return EMResult(
            model=final_model,
            log_likelihoods=None,
            param_changes=param_changes[:n_iter],
            n_iter=n_iter,
            converged=None,
            diverged=status == _DIVERGED,
            solver_failed=status == _SOLVER_FAILED,
            elapsed_time=elapsed,
        )

    def _fit_incremental_python(
        self,
        model,
        X: jax.Array,
        n: int,
        bs: int,
        step_keys: jax.Array,
        dist_name: str,
        target_log_det,
    ) -> EMResult:
        t_total = time.perf_counter()
        changes = []
        lls = []

        eb = self.e_step_backend
        status = _OK

        if self.verbose >= 1:
            rule_name = type(self.eta_update).__name__
            print(
                f"EM [incremental] {dist_name}: "
                f"rule={rule_name}, batch_size={bs}, "
                f"max_steps={self.max_steps}, inner_iter={self.inner_iter}"
            )

        eta_prev = _em_reference_eta(model)
        rule_state = self.eta_update.initial_state()

        for step in range(self.max_steps):
            sk = step_keys[step]
            indices = jax.random.choice(sk, n, shape=(bs,), replace=False)
            X_batch = X[indices]

            previous = model
            prev_params = model.em_convergence_params()

            if self.inner_iter > 1:
                for _ in range(self.inner_iter):
                    eta = model.e_step(X_batch, backend=eb).eta
                    model, status = self._incremental_m_step(model, eta, target_log_det)
                    if status != _OK:
                        break
                eta_new = _em_reference_eta(model)
            else:
                eta_new = model.e_step(X_batch, backend=eb).eta

            if status == _OK:
                eta_prev, rule_state = self.eta_update(
                    eta_prev, eta_new, step, bs, rule_state)
                model, status = self._incremental_m_step(model, eta_prev, target_log_det)
            if status != _OK:
                model = previous
                changes.append(jnp.array(jnp.nan))
                break

            max_change = _param_change(
                model.em_convergence_params(), prev_params)
            changes.append(max_change)

            if self.verbose >= 1 and (step + 1) % max(1, self.max_steps // 10) == 0:
                ll = model.marginal_log_likelihood(X)
                lls.append(ll)
                print(
                    f"  step {step+1:4d}/{self.max_steps}  "
                    f"LL={float(ll):.6f}  |Δparams|={float(max_change):.4e}"
                )

        elapsed = time.perf_counter() - t_total

        log_likelihoods = None
        if self.verbose >= 1:
            ll = model.marginal_log_likelihood(X)
            log_likelihoods = jnp.array(lls + [ll]) if lls else jnp.array([ll])
            print(f"  Done ({elapsed:.2f}s), final LL={float(ll):.6f}")

        return EMResult(
            model=model,
            log_likelihoods=log_likelihoods,
            param_changes=jnp.array(changes),
            n_iter=len(changes),
            converged=None,
            diverged=int(status) == _DIVERGED,
            solver_failed=int(status) == _SOLVER_FAILED,
            elapsed_time=elapsed,
        )

    # Reuse the dispatch from BatchEMFitter so behaviour stays in sync.
    _regularize = BatchEMFitter._regularize


def _aitken_remaining(
    ll: jax.Array, ll_prev: jax.Array, ll_prev2: jax.Array,
) -> jax.Array:
    r"""Aitken remaining gap :math:`\ell_\infty - \ell_{t+1}`.

    With :math:`\Delta_1 = \ell_t - \ell_{t-1}`,
    :math:`\Delta_2 = \ell_{t+1} - \ell_t`, :math:`a = \Delta_2/\Delta_1`,

    .. math::

        \ell_\infty - \ell_{t+1} = \frac{a}{1-a}\,\Delta_2

    when :math:`\Delta_1 > 0` and :math:`0 \le a < 1`. Both increments
    at a few ulps of :math:`\ell` yield remaining 0 (stalled). Otherwise
    ``inf`` (do not stop).
    """
    delta1 = ll_prev - ll_prev2
    delta2 = ll - ll_prev
    eps = jnp.finfo(jnp.float64).eps
    scale = 1.0 + jnp.maximum(
        jnp.abs(ll), jnp.maximum(jnp.abs(ll_prev), jnp.abs(ll_prev2)))
    stalled = (
        (jnp.abs(delta1) <= eps * scale)
        & (jnp.abs(delta2) <= eps * scale)
    )
    safe_delta1 = jnp.where(delta1 == 0.0, jnp.ones_like(delta1), delta1)
    a = delta2 / safe_delta1
    valid = (delta1 > 0.0) & (a >= 0.0) & (a < 1.0)
    remaining = delta2 * a / jnp.maximum(1.0 - a, eps)
    return jnp.where(
        stalled, jnp.zeros_like(ll),
        jnp.where(valid, remaining, jnp.full_like(ll, jnp.inf)),
    )


def _rms(x: jax.Array) -> jax.Array:
    """Root-mean-square of a leaf: ``||x||_2 / sqrt(m)`` with ``m = x.size``."""
    m = jnp.maximum(x.size, 1)
    return jnp.linalg.norm(x) / jnp.sqrt(m.astype(x.dtype))


def _param_change(new_params, old_params) -> jax.Array:
    """Max hybrid-scale RMS change across leaves of a model's convergence pytree.

    Both pytrees come from :meth:`MarginalMixture.em_convergence_params`
    (called before and after the iteration). Per-leaf change is
    ``rms(new - old) / (1 + rms(old))`` with
    ``rms(v) = ||v||_2 / sqrt(m)``; the overall measure is the maximum
    across leaves. Stored in :attr:`EMResult.param_changes` as a
    diagnostic; stopping uses ``_aitken_remaining``.

    RMS (rather than raw L2) keeps a fixed ``tol`` roughly dimension-free:
    the same per-coordinate drift yields the same leaf score for
    :math:`d=1` and large :math:`d`, and prevents the :math:`d^2`-sized
    :math:`L_\\Sigma` leaf from dominating :math:`\\mu` / :math:`\\gamma`.
    The additive ``1`` keeps the criterion well-behaved when a leaf is
    near zero (common for :math:`\\mu` in centred returns); a pure
    relative ``||Δ|| / ||old||`` then inflates tiny absolute drifts along
    the :math:`(\\mu, \\gamma)` ridge.
    """
    leaves_new = jax.tree.leaves(new_params)
    leaves_old = jax.tree.leaves(old_params)
    rels = jnp.stack([
        _rms(n - o) / (1.0 + _rms(o))
        for n, o in zip(leaves_new, leaves_old, strict=True)
    ])
    return jnp.max(rels)
