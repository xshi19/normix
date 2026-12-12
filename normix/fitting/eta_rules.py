"""
Eta update rules for incremental and penalised EM.

Two-layer abstraction
---------------------

The most general rule is

.. math::

    \\eta_t = \\mathrm{rule}(\\eta_{t-1},\\, \\hat\\eta_{\\text{batch}}),

implemented by :class:`EtaUpdateRule` via ``__call__``. This leaves room
for non-affine predictors (e.g. an MLP that maps
``(η_{t-1}, η̂) → η_t``) without another API revision.

Most rules in this module are **affine**:

.. math::

    \\eta_t = a + b\\,\\eta_{t-1} + c\\,\\hat\\eta_{\\text{batch}},

implemented by :class:`AffineRule`, which delegates to
:meth:`AffineRule.weights` returning ``(a, b, c, state)`` and combines
via :func:`~normix.fitting.eta.affine_combine`.

All rules are :class:`equinox.Module` pytrees so their hyperparameters
(e.g. ``tau0``, ``w``, ``tau``) are JAX array leaves — JIT-compatible
and differentiable for future meta-learning of step-size schedules.
"""
from __future__ import annotations

import abc
from typing import Any, Dict, Optional, Tuple, Union

import equinox as eqx
import jax
import jax.numpy as jnp

from normix.fitting.eta import NormalMixtureEta, StudentTEta, affine_combine


# ---------------------------------------------------------------------------
# Base classes
# ---------------------------------------------------------------------------

class EtaUpdateRule(eqx.Module):
    r"""Abstract base for eta update rules.

    The fitter only knows :meth:`__call__`; whether a concrete rule is
    affine, a combinator, or an ML-style predictor is invisible at the
    call site.

    Subclasses override :meth:`__call__`. Rules with no per-step memory
    inherit :meth:`initial_state` returning an empty ``dict``.
    """

    def initial_state(self) -> Dict:
        return {}

    @abc.abstractmethod
    def __call__(
        self,
        eta_prev,
        eta_new,
        step,
        batch_size,
        state: Dict,
    ):
        """Return ``(eta_t, new_state)``. Pure / JIT-friendly."""


class AffineRule(EtaUpdateRule):
    r"""Specialisation: :math:`\eta_t = a + b\,\eta_{t-1} + c\,\hat\eta`.

    Subclasses implement :meth:`weights` instead of :meth:`__call__`. The
    base class provides a single :meth:`__call__` that delegates to
    :meth:`weights` and runs the combination through
    :func:`~normix.fitting.eta.affine_combine`.
    """

    @abc.abstractmethod
    def weights(
        self, step, batch_size, state: Dict,
    ) -> Tuple[Optional[NormalMixtureEta | StudentTEta], jax.Array, jax.Array, Dict]:
        """Return ``(a, b, c, updated_state)``."""

    def __call__(self, eta_prev, eta_new, step, batch_size, state):
        a, b, c, state = self.weights(step, batch_size, state)
        return affine_combine(eta_prev, eta_new, b, c, a), state


# ---------------------------------------------------------------------------
# Concrete affine rules
# ---------------------------------------------------------------------------

class IdentityUpdate(AffineRule):
    """Pass-through: :math:`\\eta_t = \\hat\\eta` (standard batch EM)."""

    def weights(self, step, batch_size, state):
        return None, jnp.float64(0.0), jnp.float64(1.0), state


class RobbinsMonroUpdate(AffineRule):
    r"""Robbins–Monro: :math:`c = 1/(\tau_0 + t)`, :math:`b = 1 - c`.

    Parameters
    ----------
    tau0 : float
        Initial step-size denominator (higher → slower adaptation).
    """

    tau0: jax.Array

    def __init__(self, tau0: float = 10.0):
        self.tau0 = jnp.asarray(tau0, dtype=jnp.float64)

    def weights(self, step, batch_size, state):
        tau_t = self.tau0 + step
        c = 1.0 / tau_t
        b = 1.0 - c
        return None, b, c, state


class SampleWeightedUpdate(AffineRule):
    r"""Incremental mean: :math:`b = n/(n+m)`, :math:`c = m/(n+m)`.

    Tracks cumulative sample count *n*; each batch contributes *m*.
    """

    def weights(self, step, batch_size, state):
        n = state.get('cumulative_n', jnp.float64(0.0))
        m = jnp.float64(batch_size)
        total = n + m
        b = n / total
        c = m / total
        return None, b, c, {**state, 'cumulative_n': total}

    def initial_state(self):
        return {'cumulative_n': jnp.float64(0.0)}


class EWMAUpdate(AffineRule):
    r"""Exponentially weighted moving average: :math:`b = 1-w`, :math:`c = w`.

    Parameters
    ----------
    w : float
        Weight on the new batch (0 < w ≤ 1).
    """

    w: jax.Array

    def __init__(self, w: float = 0.1):
        self.w = jnp.asarray(w, dtype=jnp.float64)

    def weights(self, step, batch_size, state):
        return None, 1.0 - self.w, self.w, state


class Shrinkage(EtaUpdateRule):
    r"""Shrinkage combinator: pull the running η toward a prior on top of any base rule.

    .. math::

        \eta_t = \frac{\tau}{1+\tau} \odot \eta_0
                 + \frac{1}{1+\tau} \odot \mathrm{base}(\eta_{t-1}, \hat\eta),

    where :math:`\odot` is per-field multiplication (broadcast for scalar
    :math:`\tau`).

    The combinator composes with **any** base rule — affine
    (:class:`IdentityUpdate`, :class:`RobbinsMonroUpdate`,
    :class:`EWMAUpdate`, :class:`SampleWeightedUpdate`) or non-affine
    (e.g. an MLP-based predictor) — without losing the base rule's state.

    Parameters
    ----------
    base : EtaUpdateRule
        Base rule that produces the unshrunk update
        :math:`\mathrm{base}(\eta_{t-1}, \hat\eta)`.
    eta0 : NormalMixtureEta or normix.fitting.eta.StudentTEta, optional
        Finite prior statistics of the same type as ``eta_prev`` and ``eta_new``.
        With ``None``, the fitter builds a finite reference from the initial model.
    tau : float, jax.Array, NormalMixtureEta or normix.fitting.eta.StudentTEta
        Shrinkage strength.

        * **scalar** — uniform shrinkage on every sufficient statistic;
          matches the penalised-MLE in
          :doc:`/theory/shrinkage`.
        * **stats pytree** — ``E_inv_Y`` and ``E_log_Y`` must have the same weight
          so their convex combination uses one mixing law. If present, ``E_Y``
          must also have this weight.
          Gaussian and latent-factor fields can have independent weights.
          Unequal subordinator weights raise :class:`ValueError` at
          construction. Under tracing, ``equinox.error_if`` checks the weights
          at runtime.

    Examples
    --------
    Batch EM with uniform shrinkage::

        rule = Shrinkage(IdentityUpdate(), eta0, tau=0.5)

    Batch EM with Σ-only shrinkage::

        tau_pytree = NormalMixtureEta(
            E_inv_Y=0.0, E_Y=0.0, E_log_Y=0.0,
            E_X=jnp.zeros(d), E_X_inv_Y=jnp.zeros(d),
            E_XXT_inv_Y=jnp.full((d, d), 0.5),
        )
        rule = Shrinkage(IdentityUpdate(), eta0, tau=tau_pytree)

    Robbins–Monro online + shrinkage::

        rule = Shrinkage(RobbinsMonroUpdate(tau0=10.0), eta0, tau=0.1)

    Notes
    -----
    The state pytree is owned by ``base``: :meth:`initial_state` and
    :meth:`__call__` thread the base rule's state unchanged through the
    shrinkage step.

    See Also
    --------
    normix.fitting.shrinkage_targets : helpers for building ``eta0``.
    """

    base: EtaUpdateRule
    eta0: Any                # stats pytree (NormalMixtureEta, FactorMixtureStats, ...)
    tau: Any                 # scalar jax.Array or stats pytree matching eta0

    def __init__(
        self,
        base: EtaUpdateRule,
        eta0=None,
        tau: Union[float, jax.Array, Any] = 0.5,
    ):
        self.base = base
        if eta0 is not None:
            invalid = jnp.any(jnp.stack([jnp.any(~jnp.isfinite(v)) for v in jax.tree.leaves(eta0)]))
            message = "Shrinkage requires finite target statistics"
            if isinstance(invalid, jax.core.Tracer):
                eta0 = eqx.error_if(eta0, invalid, message)
            elif bool(invalid):
                raise ValueError(message)
        self.eta0 = eta0
        if isinstance(tau, (NormalMixtureEta, StudentTEta)):
            unequal = jnp.any(tau.E_inv_Y != tau.E_log_Y)
            message = "Shrinkage requires the same tau for E_inv_Y and E_log_Y"
            if isinstance(tau, NormalMixtureEta):
                unequal |= jnp.any(tau.E_inv_Y != tau.E_Y)
                message = "Shrinkage requires the same tau for E_inv_Y, E_Y, and E_log_Y"
            if isinstance(unequal, jax.core.Tracer):
                tau = eqx.error_if(jax.tree.map(jnp.asarray, tau), unequal, message)
            elif bool(unequal):
                raise ValueError(message)
        if (eta0 is None and isinstance(tau, (NormalMixtureEta, StudentTEta))) or type(tau) is type(eta0):
            self.tau = tau
        else:
            self.tau = jnp.asarray(tau, dtype=jnp.float64)

    def initial_state(self) -> Dict:
        return self.base.initial_state()

    def __call__(self, eta_prev, eta_new, step, batch_size, state):
        if self.eta0 is None:
            raise ValueError("A model-based shrinkage target must be initialized by the fitter")
        eta_base, state = self.base(eta_prev, eta_new, step, batch_size, state)

        if type(self.tau) is type(self.eta0):
            # Per-field τ: factors are leaf-wise τ/(1+τ) and 1/(1+τ).
            factor_a = jax.tree.map(lambda t: t / (1.0 + t), self.tau)
            factor_b = jax.tree.map(lambda t: 1.0 / (1.0 + t), self.tau)
            eta_t = affine_combine(self.eta0, eta_base, factor_a, factor_b)
        else:
            # Scalar τ: factors broadcast to every leaf.
            factor_a = self.tau / (1.0 + self.tau)
            factor_b = 1.0 / (1.0 + self.tau)
            eta_t = affine_combine(self.eta0, eta_base, factor_a, factor_b)
        return eta_t, state


class AffineUpdate(AffineRule):
    r"""User-defined constant :math:`(a, b, c)`.

    All three coefficients are pytree values — ``b`` and ``c`` are scalar
    ``jax.Array`` leaves, ``a`` is an optional statistic pytree.
    For time-varying schedules, subclass :class:`EtaUpdateRule` directly.

    Parameters
    ----------
    a : NormalMixtureEta or normix.fitting.eta.StudentTEta, optional
        Additive shift (e.g. scaled prior), added in the coordinates of the
        new batch statistic; its ``origin`` is ignored. Rebase a prior to
        that origin before scaling it.
    b : float
        Weight on previous state.
    c : float
        Weight on new batch.
    """

    a: Optional[NormalMixtureEta | StudentTEta]
    b: jax.Array
    c: jax.Array

    def __init__(
        self,
        a: Optional[NormalMixtureEta | StudentTEta] = None,
        b: float = 0.0,
        c: float = 1.0,
    ):
        self.a = a
        self.b = jnp.asarray(b, dtype=jnp.float64)
        self.c = jnp.asarray(c, dtype=jnp.float64)

    def weights(self, step, batch_size, state):
        return self.a, self.b, self.c, state
