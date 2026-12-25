"""
Marginal mixture base classes.

:class:`MarginalMixture` defines the interface used by fitters.
:class:`NormalMixture` and :class:`~normix.distributions.student_t.StudentT`
own full-covariance joints. :class:`NormalMixture` owns a
:class:`~normix.mixtures.joint.JointNormalMixture`. A factor-analysis
implementation lives in the sibling class :class:`FactorNormalMixture`
(see :doc:`/design/mixtures`).

NormalMixture provides:

- ``log_prob(x)`` — closed-form marginal log-density
- ``e_step(X)`` — :func:`jax.vmap` over conditional expectations
- ``m_step(X, expectations)`` — returns new :class:`NormalMixture`
- ``fit(X, ...)`` — convenience EM fitting with multi-start
"""
from __future__ import annotations

import abc
from typing import TYPE_CHECKING, Any, Dict, Self

import equinox as eqx
import jax
import jax.numpy as jnp

from normix.exponential_family import _checked_rate, _normalize_sample_weight, _weighted_mean
from normix.fitting.eta import (
    EStepResult, NormalMixtureEta, _combine_split, _finite_em_moment, _half_moments_exist,
    _moment_origin, _prior_location_moments, _unpack_gig_eta,
)
from normix.mixtures.joint import JointNormalMixture, _JointLocationScaleMixture
from normix.utils.constants import SIGMA_INIT_REG
from normix.utils.rvs import QuantileTable, build_pinv_table

if TYPE_CHECKING:
    from normix.fitting.em import EMResult


def _mask_observations(X: jax.Array, sample_weight: jax.Array) -> jax.Array:
    """Use a retained observation for discarded rows. The density can be singular at the center."""
    X = jnp.asarray(X, dtype=jnp.float64)
    active = sample_weight.reshape((-1,) + (1,) * (X.ndim - 1)) > 0
    return jnp.where(active, X, X[jnp.argmax(sample_weight)])


def _normal_mixture_mean(
    mu: jax.Array,
    gamma: jax.Array,
    subordinator: Any,
) -> jax.Array:
    r"""Mean of :math:`X = \mu + \gamma Y + \sqrt{Y}\,Z`.

    For a coordinate with :math:`\gamma_i = 0`, :math:`E[X_i]=\mu_i` as soon as
    :math:`E[\sqrt{Y}]<\infty` (Student-:math:`t` with :math:`\nu=2\alpha` needs
    :math:`\alpha>1/2`). The product :math:`\gamma_i E[Y]` is not formed, so
    :math:`0\cdot\infty` cannot appear. For :math:`\gamma_i\neq 0` the mean
    exists iff :math:`E[Y]<\infty`. Non-existence is :math:`+\infty`, including
    Cauchy (:math:`\alpha=1/2`, :math:`\gamma=0`), which must not return
    :math:`\mu`.
    """
    E_Y = subordinator.mean()
    finite = jnp.isfinite(E_Y)
    _, half_y = _half_moments_exist(subordinator)
    mean = subordinator._masked_moment(jnp.where(finite, E_Y, 0.), gamma == 0, 1)
    value = mu + gamma * mean
    return jnp.where(half_y & (finite | (gamma == 0)), value, jnp.inf)


def _normal_mixture_cov(
    gamma: jax.Array,
    Sigma: jax.Array,
    subordinator: Any,
) -> jax.Array:
    r"""Covariance of :math:`X = \mu + \gamma Y + \sqrt{Y}\,Z`.

    :math:`\mathrm{Cov}[X] = E[Y]\,\Sigma + \mathrm{Var}[Y]\,\gamma\gamma^\top`.
    When :math:`E[Y]` diverges the whole matrix is :math:`+\infty`. A zero
    entry of :math:`\gamma\gamma^\top` contributes nothing even if
    :math:`\mathrm{Var}[Y]=+\infty` (the :math:`\gamma=0` Student-:math:`t`
    case needs only :math:`E[Y]`, i.e. :math:`\alpha>1`).
    """
    E_Y = subordinator.mean()
    Var_Y = subordinator.var()
    zero = (gamma[:, None] == 0) | (gamma[None, :] == 0)
    finite_mean = jnp.isfinite(E_Y)
    finite_var = jnp.isfinite(Var_Y)
    scale = subordinator._masked_moment(jnp.where(finite_mean, E_Y, 0.), Sigma == 0, 1) * Sigma
    variance = subordinator._masked_moment(jnp.where(finite_var, Var_Y, 0.), zero, 2, variance=True)
    drift = variance * jnp.outer(gamma, gamma)
    return jnp.where(finite_mean & (finite_var | zero), scale + drift, jnp.inf)


def _normal_mixture_skew_kurt(
    gamma: jax.Array,
    sigma_diag: jax.Array,
    subordinator: Any,
) -> tuple[jax.Array, jax.Array]:
    r"""Component-wise skewness and excess kurtosis of a normal variance-mean mixture.

    For each coordinate :math:`X_i = \mu_i + \gamma_i Y + \sqrt{Y}\,Z_i` with
    :math:`Z_i\sim\mathcal{N}(0,\Sigma_{ii})` independent of the subordinator
    :math:`Y`, condition on :math:`Y` and take Gaussian central moments.
    For :math:`\gamma_i=0`, skewness and excess kurtosis require finite
    :math:`E[Y^{3/2}]` and :math:`E[Y^2]`, respectively. For :math:`\gamma_i\ne0`,
    they require finite :math:`E[Y^3]` and :math:`E[Y^4]`.
    """
    moments = subordinator.raw_moments(jnp.array([1.0, 1.5, 2.0, 3.0, 4.0]))
    finite = jnp.isfinite(moments)
    _, has_three_halves, has_two, has_three, has_four = finite
    symmetric = gamma == 0.0

    mean, _, second, third, fourth = jnp.where(finite, moments, 0.0)
    m1, m2, m3, m4 = (subordinator._masked_moment(m, symmetric, k)
                      for k, m in enumerate((mean, second, third, fourth), 1))
    var_y = jnp.where(has_two, m2 - m1 ** 2, 0.0)
    mu3_y = m3 - 3.0 * m1 * m2 + 2.0 * m1 ** 3
    mu4_y = m4 - 4.0 * m1 * m3 + 6.0 * m1 ** 2 * m2 - 3.0 * m1 ** 4
    e_c2_y = m3 - 2.0 * m1 * m2 + m1 ** 3  # E[(Y - m1)^2 Y]

    g = gamma
    s2 = sigma_diag
    var_x = jnp.where(has_three, m1 * s2 + var_y * g ** 2, 1.0)
    mu3_x = g ** 3 * mu3_y + 3.0 * g * s2 * var_y
    mu4_x = g ** 4 * mu4_y + 6.0 * g ** 2 * s2 * e_c2_y + 3.0 * s2 ** 2 * second
    symmetric_kurt = 3.0 * second / jnp.where(has_two, mean, 1.0) ** 2 - 3.0
    skew = jnp.where(has_three, mu3_x / var_x ** 1.5,
                     jnp.where(symmetric & has_three_halves, 0.0, jnp.inf))
    kurt_var = jnp.where(has_four, mean * s2 + var_y * g ** 2, 1.0)
    kurt = jnp.where(has_four, mu4_x / kurt_var ** 2 - 3.0,
                     jnp.where(symmetric & has_two, symmetric_kurt, jnp.inf))
    return skew, kurt


class MarginalMixture(eqx.Module):
    r"""Abstract interface for marginal mixtures used by the EM fitters.

    Concrete subclasses pick the storage of the Gaussian dispersion (full
    Cholesky in :class:`NormalMixture`, low-rank-plus-diagonal in
    :class:`FactorNormalMixture`) and the type of the EM expectation
    pytree (``NormalMixtureEta`` vs. ``FactorMixtureStats``).

    The fitter depends only on this contract; it does not know which
    storage form a model uses.
    """

    # ------------------------------------------------------------------
    # Distribution surface
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def log_prob(self, x: jax.Array) -> jax.Array:
        """Marginal :math:`\\log f(x)` for a single observation."""

    def pdf(self, x: jax.Array) -> jax.Array:
        """Marginal :math:`f(x)` for a single observation."""
        return jnp.exp(self.log_prob(x))

    def marginal_log_likelihood(
        self, X: jax.Array, *, sample_weight: jax.Array | None = None,
    ) -> jax.Array:
        """Mean log-likelihood, optionally using the observation weights from ``fit``."""
        X = jnp.asarray(X, dtype=jnp.float64)
        sample_weight = _normalize_sample_weight(sample_weight, X.shape[0])
        if sample_weight is not None:
            X = _mask_observations(X, sample_weight)
        return _weighted_mean(jax.vmap(self.log_prob)(X), sample_weight)

    def _conjugacy_psi_prior(self) -> jax.Array:
        r"""Prior log-partition in the GIG convention that matches
        :math:`\psi_{\mathrm{post}}`.

        ``JointNormalMixture._compute_posterior_expectations``
        evaluates :math:`\psi_{\mathrm{post}}` from the boundary law or the interior GIG
        :math:`\log 2 + \log K_p(\sqrt{ab}) + \tfrac{p}{2}\log(b/a)`
        (base measure :math:`h\equiv 1`). InverseGaussian stores
        :math:`\tfrac12\log(2\pi)` in its base measure, so the
        subordinator's own :math:`\psi` is the wrong gauge for NIG.
        ``subordinator().to_gig().log_partition()`` recovers the matching
        :math:`\psi` (Gamma / InverseGamma degeneracy branches stay
        bit-identical).
        """
        return self.subordinator().to_gig().log_partition()

    @staticmethod
    def _conjugacy_mean_log_lik(
        psi_post: jax.Array,
        zw: jax.Array,
        log_det_sigma: jax.Array,
        d: int,
        psi_prior: jax.Array,
        sample_weight: jax.Array | None = None,
    ) -> jax.Array:
        r"""Mean :math:`\log f(x) = \log h(x) + \psi_{\mathrm{post}} - \psi`.

        :math:`\log h(x) = -\tfrac{d}{2}\log(2\pi) - \tfrac12\log|\Sigma|
        + \gamma^\top\Sigma^{-1}(x-\mu)`. :math:`\psi` is the
        subordinator log-partition in the GIG convention (shared across
        the batch; see ``_conjugacy_psi_prior``);
        :math:`\psi_{\mathrm{post}}` is the posterior GIG log-partition.
        """
        log_h = (
            -0.5 * d * jnp.log(2.0 * jnp.pi)
            - 0.5 * log_det_sigma
            + zw
        )
        return _weighted_mean(log_h + psi_post, sample_weight) - psi_prior

    # ------------------------------------------------------------------
    # EM hooks (stats type chosen by subclass)
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def e_step(
        self, X: jax.Array, *, backend: str = 'jax',
        sample_weight: jax.Array | None = None,
    ) -> Any:
        """E-step: :class:`~normix.fitting.eta.EStepResult` ``(eta, log_lik)``."""

    @abc.abstractmethod
    def m_step(self, eta: Any, **kwargs) -> "MarginalMixture":
        """Full M-step: updates all parameters; returns a new model."""

    @abc.abstractmethod
    def m_step_normal(self, eta: Any) -> "MarginalMixture":
        """M-step for normal parameters only (MCECM cycle 1)."""

    @abc.abstractmethod
    def m_step_subordinator(self, eta: Any, **kwargs) -> "MarginalMixture":
        """M-step for subordinator parameters only (MCECM cycle 2)."""

    @abc.abstractmethod
    def compute_eta_from_model(self) -> Any:
        """Reconstruct the expectation pytree from the model's own parameters."""

    def _subordinator_expectations(self):
        r"""Exact :math:`(E[\log Y],E[1/Y],E[Y])` from the subordinator's GIG layout."""
        return _combine_split(*self.subordinator()._gig_layout_eta())

    def _prior_eta(self, sigma, *, em_reference=False, group_cross=True):
        E_log_Y, E_inv_Y, E_Y = self._subordinator_expectations()
        origin = _moment_origin(self.mu, E_inv_Y)
        if em_reference:
            at_pole = self.alpha <= 1
            E_inv_Y, E_Y = (_finite_em_moment(E_inv_Y, E_Y, -E_log_Y, at_pole),
                            _finite_em_moment(E_Y, E_inv_Y, E_log_Y, at_pole))
            E_inv_Y, E_Y = eqx.error_if(
                (E_inv_Y, E_Y), ~jnp.isfinite(E_inv_Y) | ~jnp.isfinite(E_Y),
                "The EM reference moment exceeds the floating-point range.")
            half_inv = half_y = True
        else:
            half_inv, half_y = _half_moments_exist(self.subordinator())
        ex, ex_inv, scatter = _prior_location_moments(
            self.mu - origin, self.gamma, sigma, E_inv_Y, E_Y,
            half_inv, half_y, group_cross=group_cross)
        return NormalMixtureEta(E_inv_Y, E_Y, E_log_Y, ex, ex_inv, scatter, origin=origin)

    @abc.abstractmethod
    def em_convergence_params(self) -> Any:
        r"""Pytree whose leaf-wise hybrid-RMS change is the EM diagnostic.

        Stopping uses the Aitken remaining gap of :math:`\ell_n`; this
        pytree feeds :attr:`~normix.fitting.em.EMResult.param_changes`
        only. Subordinator parameters are excluded. For full-covariance
        models this is ``(mu, gamma, L_Sigma)``; for factor-analysis
        models it is ``(mu, gamma, F F^T + D)`` to sidestep the
        rotational gauge of :math:`F`.
        """

    @abc.abstractmethod
    def subordinator(self):
        """Return the subordinator distribution :math:`Y`."""

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    @classmethod
    def _fit_defaults(cls) -> dict:
        """Family-specific :class:`~normix.fitting.em.BatchEMFitter` defaults.

        Merged **under** user kwargs in :meth:`fit`. Override in subclasses
        that need non-``BatchEMFitter`` defaults (e.g. CPU E-step). Empty
        dict means every knob falls through to ``BatchEMFitter.__init__``.
        """
        return {}

    def fit(
        self,
        X: jax.Array,
        *,
        sample_weight: jax.Array | None = None,
        alpha_min: "float | str | None" = None,
        **fitter_kwargs,
    ) -> "EMResult":
        r"""Fit using ``self`` as initialisation. Returns
        :class:`~normix.fitting.em.EMResult`.

        Other keyword arguments are forwarded to
        :class:`~normix.fitting.em.BatchEMFitter` (``algorithm``,
        ``track_ll``, ``eta_update``, ``m_step_kwargs``, backends, …).
        Family-specific defaults come from ``_fit_defaults`` and are
        overridden by any explicitly supplied kwarg.

        Parameters
        ----------
        sample_weight : jax.Array, optional
            Finite, nonnegative observation weights of shape ``(n,)``,
            with positive total weight. Normalized internally to sum to
            one for sufficient statistics, centering, and log-likelihood.
            Eta update rules receive the effective sample size
            :math:`(\sum_i w_i)^2 / \sum_i w_i^2`. ``None`` retains
            the unweighted path. Use the same weights in ``default_init``.
        alpha_min : float, 'density' or 'inverse_moment', optional
            Opt-in lower bound on the Gamma subordinator shape :math:`\alpha`
            (Variance Gamma only — the unique family whose marginal
            likelihood is unbounded at :math:`x=\mu`). Restricts the
            estimator to a region where that degeneracy cannot occur; the
            ``ghyp`` "fix-:math:`\lambda`" analogue. ``None`` (default) leaves
            :math:`\alpha` unconstrained. A float is used directly; the
            :math:`d`-aware sentinels resolve to
            :math:`d/2 + \varepsilon` (``'density'`` — marginal density
            bounded) or :math:`d/2 + 1 + \varepsilon`
            (``'inverse_moment'`` — :math:`E[1/Y\mid x]` also bounded), with
            :math:`\varepsilon=` :data:`~normix.utils.constants.ALPHA_MIN_MARGIN`.
            Has no effect on NInvG / NIG / GH (their prior :math:`b>0` keeps
            the likelihood bounded for every :math:`\alpha`). When set, it is
            merged into ``m_step_kwargs`` and wins over any
            ``alpha_min`` already present there.

        Warns
        -----
        UserWarning
            For a full-covariance fit without a scatter prior, the
            centered sample scatter is singular when the number of
            positive-weight observations is at most the dimension.
        """
        from normix.fitting.em import BatchEMFitter
        kwargs = {**type(self)._fit_defaults(), **fitter_kwargs}
        resolved = self._resolve_alpha_min(alpha_min)
        if resolved is not None:
            m_step_kwargs = dict(kwargs.get('m_step_kwargs') or {})
            m_step_kwargs['alpha_min'] = resolved
            kwargs['m_step_kwargs'] = m_step_kwargs
        return BatchEMFitter(**kwargs).fit(self, X, sample_weight=sample_weight)

    def _resolve_alpha_min(
        self, alpha_min: "float | str | None",
    ) -> "float | None":
        r"""Resolve an ``alpha_min`` argument to a concrete float (or ``None``).

        Accepts the :math:`d`-aware sentinels ``'density'``
        (:math:`d/2+\varepsilon`) and ``'inverse_moment'``
        (:math:`d/2+1+\varepsilon`), an absolute float, or ``None``.
        """
        if alpha_min is None or isinstance(alpha_min, (int, float)):
            return None if alpha_min is None else float(alpha_min)
        from normix.utils.constants import ALPHA_MIN_MARGIN
        half_d = self.d / 2.0
        if alpha_min == 'density':
            return half_d + ALPHA_MIN_MARGIN
        if alpha_min == 'inverse_moment':
            return half_d + 1.0 + ALPHA_MIN_MARGIN
        raise ValueError(
            "alpha_min must be a float, None, 'density', or "
            f"'inverse_moment', got {alpha_min!r}")


class _FullCovarianceMixture[JointT: _JointLocationScaleMixture](MarginalMixture):
    """Dense marginal distribution backed by a joint normal mixture."""

    _joint: JointT
    _NORMAL_KEYS = ('mu', 'L_Sigma')

    def __init__(self, joint: JointT):
        self._joint = joint

    @property
    def joint(self) -> JointT:
        return self._joint

    @property
    def d(self) -> int:
        return self._joint.d

    # ------------------------------------------------------------------
    # Forwarding views of joint parameters
    # ------------------------------------------------------------------

    @property
    def mu(self) -> jax.Array:
        r""":math:`\mu` — location parameter (forwarded from the joint)."""
        return self._joint.mu

    @property
    def L_Sigma(self) -> jax.Array:
        r"""Lower Cholesky factor of :math:`\Sigma` (forwarded from the joint)."""
        return self._joint.L_Sigma

    def sigma(self) -> jax.Array:
        r"""Dispersion :math:`\Sigma = L_\Sigma L_\Sigma^\top` (forwarded from the joint).

        :meth:`cov` returns the marginal covariance. For a variance-mean
        mixture with skewness :math:`\gamma`, this is
        :math:`E[Y]\,\Sigma + \mathrm{Var}[Y]\,\gamma\gamma^\top`.
        """
        return self._joint.sigma()

    def subordinator(self):
        """Subordinator distribution :math:`Y` (forwarded from the joint)."""
        return self._joint.subordinator()

    def log_det_sigma(self) -> jax.Array:
        r""":math:`\log|\Sigma|` (forwarded from the joint)."""
        return self._joint.log_det_sigma()

    @classmethod
    @abc.abstractmethod
    def _subordinator_keys(cls) -> tuple:
        """Stored subordinator field names on the joint, e.g. ``('alpha', 'beta')``.

        Used by :meth:`replace` to dispatch updates between the normal
        block (``_NORMAL_KEYS``) and the subordinator block.
        """

    # ------------------------------------------------------------------
    # Update API: replace(**) returns a new instance
    # ------------------------------------------------------------------

    def replace(self, **updates) -> Self:
        r"""Return a new model with selected parameters replaced.

        Accepts any subset of:

        - normal parameters ``mu``, ``L_Sigma``, and ``gamma`` for skew families,
        - dispersion alias ``sigma`` — converted to ``L_Sigma`` via
          Cholesky (mutually exclusive with ``L_Sigma``);
        - subordinator parameters declared by ``_subordinator_keys``
          (e.g. ``alpha, beta`` for VG / NInvG, ``mu_ig, lam`` for NIG,
          ``p, a, b`` for GH, ``nu`` for Student-t).

        The actual storage lives in ``joint``; this method does an
        immutable update via :func:`equinox.tree_at`.

        Examples
        --------
        >>> vg2 = vg.replace(mu=new_mu)                    # change μ
        >>> vg3 = vg.replace(alpha=2.5, beta=0.5)          # change subordinator
        >>> vg4 = vg.replace(sigma=sigma2 * jnp.eye(d))    # set Σ via covariance
        """
        if 'sigma' in updates:
            if 'L_Sigma' in updates:
                raise ValueError(
                    "specify either `sigma` or `L_Sigma`, not both")
            updates['L_Sigma'] = jnp.linalg.cholesky(
                jnp.asarray(updates.pop('sigma'), dtype=jnp.float64))

        sub_keys = type(self)._subordinator_keys()
        valid = set(self._NORMAL_KEYS) | set(sub_keys)
        unknown = set(updates) - valid
        if unknown:
            raise ValueError(
                f"unknown parameter(s) {sorted(unknown)} for "
                f"{type(self).__name__}; valid keys are {sorted(valid)}")

        if not updates:
            return self

        for key in updates.keys() & {'a', 'b', 'beta', 'lam'}:
            updates[key] = _checked_rate(updates[key])
        return self._replace_fields(**updates)

    def _replace_fields(self, **updates) -> Self:
        """Update known joint fields directly, leaving iterate checks to the fitter."""
        keys = tuple(updates.keys())
        new_values = tuple(
            jnp.asarray(updates[k], dtype=jnp.float64) for k in keys)

        new_joint = eqx.tree_at(
            lambda j: tuple(getattr(j, k) for k in keys),
            self._joint,
            new_values,
        )
        return type(self)(new_joint)

    def joint_entropy(self) -> jax.Array:
        r"""Entropy of the joint :math:`(X, Y)`,
        :math:`H(X,Y) = C_\Sigma + H(Y) + \tfrac{d}{2}E[\log Y] + \tfrac{d}{2}`.
        """
        return self._joint.entropy()

    def joint_varentropy(self) -> jax.Array:
        r"""Varentropy of the joint :math:`(X, Y)`.

        .. math::

            V_H(X, Y) = \tfrac{d}{2}
            + \mathrm{Var}\!\big[-\log g(Y) + \tfrac{d}{2}\log Y\big].

        For general variance-mean mixtures the marginal varentropy
        :math:`\mathrm{Var}[-\log f(X)]` has no closed form. The joint
        value remains tractable.
        """
        return self._joint.varentropy()

    def joint_renyi(self, alpha: jax.Array) -> jax.Array:
        r"""Rényi entropy of order :math:`\alpha` of the joint :math:`(X, Y)`."""
        return self._joint.renyi(alpha)

    def rvs(self, n: int, seed: int = 42) -> jax.Array:
        """Sample X from the marginal distribution."""
        X, _ = self._joint.rvs(n, seed)
        return X

    # ------------------------------------------------------------------
    # Divergences (delegate to joint)
    # ------------------------------------------------------------------

    def squared_hellinger(self, other: "_FullCovarianceMixture") -> jax.Array:
        r"""Squared Hellinger distance via joint distributions (upper bound on marginal)."""
        return self._joint.squared_hellinger(other._joint)

    def kl_divergence(self, other: "_FullCovarianceMixture") -> jax.Array:
        r"""KL divergence of the joints, an upper bound on the marginal divergence."""
        return self._joint.kl_divergence(other._joint)


class NormalMixture(_FullCovarianceMixture[JointNormalMixture]):
    r"""
    Marginal :math:`f(x) = \int_0^\infty f(x,y)\,dy` for a normal
    variance-mean mixture.

    Not an exponential family. Owns a
    :class:`~normix.mixtures.joint.JointNormalMixture` (which is). The
    classical parameters :math:`(\mu, \gamma, \Sigma, \text{subordinator})`
    are forwarded as read-only properties; use :meth:`replace` to obtain
    a new model with updated parameters (modules are immutable).
    """

    _NORMAL_KEYS = ('mu', 'gamma', 'L_Sigma')

    @property
    def gamma(self) -> jax.Array:
        r""":math:`\gamma` — skewness parameter (forwarded from the joint)."""
        return self._joint.gamma

    @classmethod
    @abc.abstractmethod
    def _joint_class(cls) -> type:
        """Return the :class:`JointNormalMixture` subclass paired with this marginal."""

    @classmethod
    @abc.abstractmethod
    def _univariate_class(cls) -> type:
        """Return the ``Univariate*`` sibling class, e.g. ``UnivariateVarianceGamma``."""

    def project(self, w: jax.Array) -> "_UnivariateNormalMixtureMixin":
        r"""Return the univariate normal mixture :math:`w^\top X` as a ``Univariate*`` instance."""
        j = self._joint
        w = jnp.asarray(w, dtype=jnp.float64)
        sub_kwargs = {k: getattr(self, k) for k in type(self)._subordinator_keys()}
        return type(self)._univariate_class().from_classical(
            mu=jnp.dot(w, j.mu),
            gamma=jnp.dot(w, j.gamma),
            sigma=jnp.dot(w, j.sigma() @ w),
            **sub_kwargs,
        )

    def mean(self) -> jax.Array:
        r""":math:`E[X] = \mu + \gamma E[Y]`.

        A zero coordinate of :math:`\gamma` does not form :math:`0\cdot\infty`.
        That coordinate equals :math:`\mu_i` iff :math:`E[\sqrt{Y}]<\infty`
        (NInvG / Student-:math:`t` with :math:`\nu=2\alpha`: :math:`\alpha>1/2`);
        otherwise :math:`+\infty`. Cauchy (:math:`\alpha=1/2`, :math:`\gamma=0`)
        therefore returns :math:`+\infty`, not :math:`\mu`. A nonzero
        :math:`\gamma_i` needs :math:`E[Y]<\infty`.
        """
        j = self._joint
        return _normal_mixture_mean(j.mu, j.gamma, j.subordinator())

    def cov(self) -> jax.Array:
        r""":math:`\mathrm{Cov}[X] = E[Y]\,\Sigma + \mathrm{Var}[Y]\,\gamma\gamma^\top`.

        When :math:`\gamma=0` only :math:`E[Y]` is required (NInvG:
        :math:`\alpha>1`). A zero entry of :math:`\gamma\gamma^\top` contributes
        nothing even if :math:`\mathrm{Var}[Y]` diverges. Non-existence is
        :math:`+\infty`.
        """
        j = self._joint
        return _normal_mixture_cov(j.gamma, j.sigma(), j.subordinator())

    def skewness(self) -> jax.Array:
        r"""Component-wise skewness :math:`\gamma_1 = \mu_3 / \sigma^3` of :math:`X`.

        For :math:`\gamma_i=0`, skewness is zero if :math:`E[Y^{3/2}]<\infty`.
        For :math:`\gamma_i\ne0`, it requires :math:`E[Y^3]<\infty`.
        Each entry of the ``(d,)`` result is :math:`+\infty` if the required
        moment diverges. See :doc:`/theory/gh`.
        """
        sigma_diag = jnp.sum(self.L_Sigma ** 2, axis=1)
        skew, _ = _normal_mixture_skew_kurt(self.gamma, sigma_diag, self.subordinator())
        return skew

    def kurtosis(self) -> jax.Array:
        r"""Component-wise excess kurtosis :math:`\gamma_2 = \mu_4/\sigma^4 - 3` of :math:`X`.

        For :math:`\gamma_i=0`, excess kurtosis requires :math:`E[Y^2]<\infty`
        (:math:`\alpha>2` for inverse-gamma mixing). For :math:`\gamma_i\ne0`,
        it requires :math:`E[Y^4]<\infty`. Each entry of the ``(d,)`` result is
        :math:`+\infty` if the required moment diverges. See :doc:`/theory/gh`.
        """
        sigma_diag = jnp.sum(self.L_Sigma ** 2, axis=1)
        _, kurt = _normal_mixture_skew_kurt(self.gamma, sigma_diag, self.subordinator())
        return kurt

    # ------------------------------------------------------------------
    # Prior moments
    # ------------------------------------------------------------------

    def compute_eta_from_model(self) -> "NormalMixtureEta":
        r"""Reconstruct :math:`\eta` from the model's own parameters.

        At origin zero, the *marginal* expectations of the joint sufficient statistics are:

        .. math::

            \eta_4 = \mu + \gamma\,E[Y], \quad
            \eta_5 = \mu\,E[1/Y] + \gamma, \quad
            \eta_6 = \Sigma + \mu\mu^\top E[1/Y] + \gamma\gamma^\top E[Y]
                     + \mu\gamma^\top + \gamma\mu^\top

        When :math:`\varepsilon\|\mu\|^2|E[1/Y]|` exceeds
        :data:`~normix.utils.constants.MOMENT_CANCEL_ATOL`, those three
        moments are stored about :math:`\mu` with an explicit ``origin``.
        Nonexistent moments are reported as :math:`+\infty`. EM uses a
        finite internal reference when reconstructing fitting statistics.
        The M-step restores the origin after reconstructing the covariance.
        """

        return self._prior_eta(self.sigma())

    # ------------------------------------------------------------------
    # EM E-step
    # ------------------------------------------------------------------

    def e_step(
        self, X: jax.Array, backend: str = 'jax', *,
        sample_weight: jax.Array | None = None,
    ) -> "EStepResult":
        r"""
        Full E-step: subordinator conditionals + batch aggregation.

        Returns :class:`~normix.fitting.eta.EStepResult` with aggregated
        :class:`~normix.fitting.eta.NormalMixtureEta` and the mean
        log-likelihood :math:`\ell_n(\theta)` at the current parameters
        (nats per observation), via conjugacy
        :math:`\log f(x) = \log h(x) + \psi_{\mathrm{post}} - \psi`.

        Parameters
        ----------
        X : (n, d) data array
        backend : str
            ``'jax'`` (default): ``jax.vmap`` over ``conditional_expectations``.
            ``'cpu'``: quad forms in JAX + GIG Bessel on CPU.
        sample_weight : jax.Array, optional
            Observation weights as in :meth:`fit`; applied to both
            sufficient statistics and the returned log-likelihood.
        """

        sample_weight = _normalize_sample_weight(sample_weight, X.shape[0])
        if sample_weight is not None:
            X = _mask_observations(X, sample_weight)
        sub_exp = self._e_step_subordinator(X, backend=backend)
        eta, log_lik = self._aggregate_eta(X, sub_exp, sample_weight)
        return EStepResult(eta=eta, log_lik=log_lik)

    def _e_step_subordinator(
        self, X: jax.Array, backend: str = 'jax',
    ) -> Dict[str, jax.Array]:
        r"""Per-observation subordinator conditionals and posterior :math:`\psi`.

        Returns dict with ``E_log_Y``, ``E_inv_Y``, ``E_Y``, ``psi_post``,
        ``zw``, each shape ``(n,)``.
        """
        if backend == 'cpu':
            return self._e_step_subordinator_cpu(X)
        return jax.vmap(self._joint.conditional_expectations)(X)

    def _e_step_subordinator_cpu(self, X: jax.Array) -> Dict[str, jax.Array]:
        """CPU path: quad forms in JAX (vmapped) + GIG Bessel via scipy."""
        from normix.distributions.generalized_inverse_gaussian import GIG

        j = self._joint
        X = jnp.asarray(X, dtype=jnp.float64)

        def _quad_scalars(x):
            _z, _w, z2, w2, zw = j._quad_forms(x)
            return z2, w2, zw

        z2_all, w2_all, zw_all = jax.vmap(_quad_scalars)(X)

        p_post, a_post, b_post = j._floored_posterior_gig_params(z2_all, w2_all)

        eta, psi_post = GIG._expectation_params_batch_cpu(p_post, a_post, b_post)

        return {
            **_unpack_gig_eta(eta),
            'psi_post': psi_post,
            'zw': zw_all,
        }

    def _aggregate_eta(
        self, X: jax.Array, sub_exp: Dict[str, jax.Array],
        sample_weight: jax.Array | None = None,
    ) -> tuple:
        """Average per-observation expectations; conjugacy mean log-likelihood."""

        X = jnp.asarray(X, dtype=jnp.float64)
        raw_inv = sub_exp['E_inv_Y']
        active_inv = jnp.where(sample_weight > 0, raw_inv, 0.) if sample_weight is not None else raw_inv
        needs_scaling = (
            jnp.any(jnp.isinf(active_inv) | ((active_inv > 0) & ((active_inv < 1e-100) | (active_inv > 1e100))))
            | jnp.any(jnp.abs(X) > 1e100)
        )
        if sample_weight is not None:
            needs_scaling = needs_scaling | jnp.any(
                (sample_weight > 0) & ((sample_weight < 1e-100) | (sample_weight > 1e100))
            )

        safe_inv = jnp.where(needs_scaling, 0., active_inv)
        mean_inv = _weighted_mean(safe_inv, sample_weight)
        origin = _moment_origin(self.mu, mean_inv)
        centered = X - origin
        eta = NormalMixtureEta(
            origin=origin,
            E_log_Y=_weighted_mean(sub_exp['E_log_Y'], sample_weight),
            E_inv_Y=mean_inv,
            E_Y=_weighted_mean(sub_exp['E_Y'], sample_weight),
            E_X=_weighted_mean(centered, sample_weight),
            E_X_inv_Y=_weighted_mean(centered * safe_inv[:, None], sample_weight),
            E_XXT_inv_Y=(
                jnp.einsum('ni,nj,n->ij', centered, centered, safe_inv) / centered.shape[0]
                if sample_weight is None else
                jnp.einsum('ni,nj,n->ij', centered, centered, sample_weight * safe_inv)
            ),
        )

        def scaled_eta():
            r"""Use :math:`b E[1/Y]=a E[Y]-2p` and column scaling when direct sums would overflow or underflow."""
            E_inv_Y = jnp.where(sample_weight > 0, raw_inv, 0.) if sample_weight is not None else raw_inv
            overflow = jnp.isinf(E_inv_Y)
            _, _, z2, w2, _ = jax.vmap(self._joint._quad_forms)(X)
            p, a, b = self._joint._floored_posterior_gig_params(z2, w2)
            numerator = a * jnp.where(a > 0, sub_exp['E_Y'], 0.) - 2 * p
            inv = jnp.where(overflow, numerator, E_inv_Y)
            scale = jnp.where(overflow, b, 1.)
            root = jnp.sqrt(jnp.where(inv == 0, 1., inv)) / jnp.sqrt(scale)
            if sample_weight is None:
                root = root / jnp.sqrt(X.shape[0])
            else:
                root = root * jnp.sqrt(jnp.where(sample_weight > 0, sample_weight, 1.))
            root = jnp.where(inv == 0, 0., root)

            def scale_columns(values):
                """Scale small columns up before their products underflow in the sum."""
                size = jax.lax.stop_gradient(jnp.max(jnp.abs(values), axis=0))
                unit = jnp.where((size > 0) & (size < 1), size, 1.)
                return values / unit, unit

            column, unit = scale_columns(root)
            s_mean_inv = ((column @ column) * unit) * unit
            s_origin = _moment_origin(self.mu, s_mean_inv)
            s_centered = X - s_origin
            scaled, units = scale_columns(s_centered * root[:, None])
            return NormalMixtureEta(
                origin=s_origin,
                E_log_Y=eta.E_log_Y,
                E_inv_Y=s_mean_inv,
                E_Y=eta.E_Y,
                E_X=_weighted_mean(s_centered, sample_weight),
                E_X_inv_Y=((scaled.T @ column) * unit) * units,
                E_XXT_inv_Y=((scaled.T @ scaled) * units[:, None]) * units,
            )

        if isinstance(needs_scaling, jax.core.Tracer):
            eta = jax.lax.cond(needs_scaling, scaled_eta, lambda: eta)
        elif bool(needs_scaling):
            eta = scaled_eta()
        log_lik = self._conjugacy_mean_log_lik(
            sub_exp['psi_post'], sub_exp['zw'],
            self.log_det_sigma(), self.d,
            self._conjugacy_psi_prior(),
            sample_weight,
        )
        return eta, log_lik

    # ------------------------------------------------------------------
    # η → model: closed-form M-step as exponential-family inversion
    # ------------------------------------------------------------------

    @classmethod
    def from_expectation(
        cls, eta: "NormalMixtureEta", **kwargs,
    ) -> "NormalMixture":
        r"""Construct from expectation parameters :math:`\eta`.

        Wraps :meth:`JointNormalMixture.from_expectation`, which performs
        the exact closed-form M-step on the normal block and the
        subordinator's ``from_expectation`` on the subordinator block.

        This is the canonical η→model map: any prior or shrinkage target
        :math:`\eta_0` can be inspected as a concrete model via
        ``cls.from_expectation(eta_0).sigma()`` etc.

        Parameters
        ----------
        eta : NormalMixtureEta
            Aggregated expectation parameters.
        **kwargs
            Forwarded to :meth:`JointNormalMixture.from_expectation`
            (e.g. ``backend``, ``method``, ``maxiter``, ``theta0``).
        """
        return cls(cls._joint_class().from_expectation(eta, **kwargs))

    # ------------------------------------------------------------------
    # M-step
    # ------------------------------------------------------------------

    def m_step(
        self,
        eta: "NormalMixtureEta",
        **kwargs,
    ) -> "NormalMixture":
        r"""Full M-step: update normal params + subordinator from :math:`\eta`.

        Equivalent to ``type(self).from_expectation(eta, **kwargs)``;
        ``self`` is only used to dispatch on the subclass. Subclasses
        with iterative subordinator solvers (e.g.
        :class:`~normix.distributions.generalized_hyperbolic.GeneralizedHyperbolic`)
        may override to inject a warm-start :math:`\theta_0`.
        """
        return type(self).from_expectation(eta, **kwargs)

    def m_step_normal(
        self,
        eta: "NormalMixtureEta",
    ) -> "NormalMixture":
        r"""M-step for normal parameters only (MCECM Cycle 1).

        Updates :math:`\mu, \gamma, \Sigma`; subordinator unchanged.
        """
        mu_new, gamma_new, L_new = self._joint._mstep_normal_params(eta)
        return self._replace_normal_params(mu_new, gamma_new, L_new)

    def m_step_subordinator(
        self,
        eta: "NormalMixtureEta",
        **kwargs,
    ) -> "NormalMixture":
        r"""M-step for the subordinator only (MCECM Cycle 2).

        Reads the subordinator-relevant fields of ``eta``; normal
        parameters are read from ``self._joint`` and copied unchanged.
        Subclasses with iterative solvers may override to add warm-start
        or sanity-check fallbacks.
        """
        j = self._joint
        joint_cls = type(j)
        sub = joint_cls._subordinator_from_eta(
            eta, theta0=j.subordinator().natural_params(), **kwargs)
        new_joint = joint_cls._from_normal_and_subordinator(
            j.mu, j.gamma, j.L_Sigma, sub)
        return type(self)(new_joint)

    # ------------------------------------------------------------------
    # M-step helpers
    # ------------------------------------------------------------------

    def _replace_normal_params(self, mu, gamma, L) -> "NormalMixture":
        """Return a copy with updated (mu, gamma, L_Sigma), subordinator unchanged."""
        new_joint = eqx.tree_at(
            lambda j: (j.mu, j.gamma, j.L_Sigma),
            self._joint,
            (mu, gamma, L),
        )
        return type(self)(new_joint)

    # ------------------------------------------------------------------
    # Regularisation
    # ------------------------------------------------------------------

    def _rescale(self, scale: jax.Array) -> "NormalMixture":
        r"""Apply :math:`Y \to s\,Y` reparameterisation.

        Pushes the scale ``s`` through every parameter so the joint
        distribution is unchanged: :math:`\Sigma \to \Sigma/s`,
        :math:`\gamma \to \gamma/s`, and the subordinator-side rescale
        is delegated to ``_build_rescaled`` (e.g.
        :math:`(a, b) \to (a/s, b\cdot s)` for GIG).
        """
        j = self._joint
        L_new = j.L_Sigma / jnp.sqrt(scale)
        gamma_new = j.gamma / scale
        return self._build_rescaled(j.mu, gamma_new, L_new, scale)

    def regularize_det_sigma(
        self, target_log_det: float = 0.0,
    ) -> "NormalMixture":
        r"""Rescale to enforce :math:`\log|\Sigma| = \mathrm{target\_log\_det}`.

        Picks :math:`s = \exp((\log|\Sigma| - \tau)/d)` and applies
        ``_rescale``. The default ``target_log_det = 0`` recovers the
        :math:`|\Sigma| = 1` convention; passing the log-determinant of
        an initial reference Σ implements the ``det_sigma_x`` family.
        """
        j = self._joint
        log_scale = (j.log_det_sigma() - target_log_det) / j.d
        return self._rescale(jnp.exp(log_scale))

    def regularize_det_sigma_one(self) -> "NormalMixture":
        r"""Enforce :math:`|\Sigma| = 1`. Alias for
        :meth:`regularize_det_sigma` with ``target_log_det = 0``.
        """
        return self.regularize_det_sigma(0.0)

    def regularize_a_eq_b(self) -> "NormalMixture":
        r"""Rescale subordinator so that :math:`a = b = \sqrt{ab}` for
        GIG-parameterised families.

        Default implementation is a no-op; override in subclasses with
        both :math:`a, b > 0` (currently GH and NIG; VG and NInvG have
        a degenerate ``a=0`` or ``b=0`` and the default no-op is the
        right behaviour).
        """
        return self

    @abc.abstractmethod
    def _build_rescaled(
        self,
        mu: jax.Array,
        gamma_new: jax.Array,
        L_new: jax.Array,
        scale: jax.Array,
    ) -> "NormalMixture":
        """Construct a new model with rescaled subordinator parameters."""

    # ------------------------------------------------------------------
    # Convergence hook
    # ------------------------------------------------------------------

    def em_convergence_params(self):
        r"""Diagnostic pytree ``(mu, gamma, L_Sigma)`` for hybrid-RMS
        :attr:`~normix.fitting.em.EMResult.param_changes`.

        Stopping uses the Aitken remaining gap of :math:`\ell_n`, not
        this pytree. Subordinator parameters are excluded here.
        """
        j = self._joint
        return (j.mu, j.gamma, j.L_Sigma)

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    @classmethod
    def default_init(
        cls, X: jax.Array, *, sample_weight: jax.Array | None = None,
    ) -> "NormalMixture":
        """Moment-based initialisation from data.

        Returns a model with:
          mu    = sample mean
          gamma = zeros
          Sigma = empirical covariance (regularized)
          subordinator = distribution-specific defaults

        Useful as a starting point for ``model.fit(X)``.
        ``sample_weight`` follows :meth:`fit` and weights the sample mean
        and population covariance (without a degrees-of-freedom correction).
        """
        X = jnp.asarray(X, dtype=jnp.float64)
        n, d = X.shape
        sample_weight = _normalize_sample_weight(sample_weight, n)
        if sample_weight is not None:
            X = jnp.where(sample_weight[:, None] > 0, X, 0.0)
        mu = _weighted_mean(X, sample_weight)
        X_centered = X - mu
        sigma_emp = (
            (X_centered.T @ X_centered) / n if sample_weight is None else
            X_centered.T @ (sample_weight[:, None] * X_centered)
        ) + SIGMA_INIT_REG * jnp.eye(d)
        gamma = jnp.zeros(d, dtype=jnp.float64)
        return cls._from_init_params(mu, gamma, sigma_emp)

    @classmethod
    @abc.abstractmethod
    def _from_init_params(
        cls, mu: jax.Array, gamma: jax.Array, sigma: jax.Array,
    ) -> "NormalMixture":
        """Construct a model with default subordinator parameters for initialisation."""


# ============================================================================
# Univariate marginal-mixture mixin (d=1 surface: scalar API + cdf/ppf)
# ============================================================================


class _UnivariateMixtureMixin:
    """Scalar observations, moments and samples for a one-dimensional joint law."""

    def __init__(self, joint):
        if int(joint.mu.shape[0]) != 1:
            raise ValueError(
                f"{type(self).__name__} requires d=1, got d={int(joint.mu.shape[0])}")
        super().__init__(joint)

    @property
    def _mu_scalar(self) -> jax.Array:
        return self._joint.mu[0]

    @property
    def _sigma_scalar(self) -> jax.Array:
        r"""Scalar :math:`\sigma = \sqrt{\Sigma}` (Cholesky diagonal for :math:`d=1`)."""
        return self._joint.L_Sigma[0, 0]

    def mean(self) -> jax.Array:
        r"""Scalar :math:`E[X]` (unwraps the parent's ``(1,)`` return)."""
        return super().mean()[0]

    def var(self) -> jax.Array:
        r"""Scalar :math:`\mathrm{Var}[X] = \mathrm{Cov}[X][0,0]`."""
        return self.cov()[0, 0]

    def std(self) -> jax.Array:
        r"""Scalar standard deviation."""
        return jnp.sqrt(self.var())

    def skewness(self) -> jax.Array:
        r"""Scalar skewness (unwraps the parent's ``(1,)`` return)."""
        return super().skewness()[0]

    def kurtosis(self) -> jax.Array:
        r"""Scalar excess kurtosis (unwraps the parent's ``(1,)`` return)."""
        return super().kurtosis()[0]

    def rvs(self, n: int, seed: int = 42) -> jax.Array:
        r"""Sample ``n`` scalars (shape ``(n,)``)."""
        return super().rvs(n, seed)[:, 0]

    def log_prob(self, x: jax.Array) -> jax.Array:
        r"""Marginal :math:`\log f(x)` for a scalar (or ``(1,)``) input.

        Batch a length-:math:`n` vector with ``jax.vmap(dist.log_prob)``.
        """
        x = jnp.asarray(x, dtype=jnp.float64)
        if x.ndim > 1 or (x.ndim == 1 and x.shape[0] > 1):
            raise ValueError(
                f"{type(self).__name__}.log_prob expects a scalar or shape "
                f"(1,); got shape {tuple(x.shape)}. Batch via jax.vmap."
            )
        return super().log_prob(jnp.atleast_1d(x))

    def pdf(self, x: jax.Array) -> jax.Array:
        r"""Marginal density :math:`f(x)`."""
        return jnp.exp(self.log_prob(x))


class _UnivariateNormalMixtureMixin(_UnivariateMixtureMixin):
    r"""Common 1-D surface for ``Univariate*`` marginal-mixture classes.

    Subclasses use multiple inheritance with their multivariate parent
    (e.g. ``class UnivariateVarianceGamma(_UnivariateNormalMixtureMixin,
    VarianceGamma)``). Provides:

    - d=1 validation in ``__init__``;
    - ``cdf`` / ``ppf`` via :func:`build_pinv_table`;
    - scalar ``mean``, ``var``, ``std``, ``log_prob``, ``pdf``;
    - ``(n,)``-shaped ``rvs``.

    EM machinery (``e_step``, ``m_step``, ``from_expectation``,
    ``replace``, ``fit``, regularisation) is inherited unchanged because
    the underlying joint is still a 1-D :class:`JointNormalMixture`.

    The PINV grid is centred at the marginal mean, or at :math:`\mu` when
    the mean does not exist. Its body width is
    :math:`\sigma\sqrt{y_0} + |\gamma|y_0`, where
    :math:`y_0 = \exp(E[\log Y])` is the geometric mean of the mixing variable
    clipped to the float64 normal range. For Gamma mixing with finite :math:`E[Y]`,
    the Gaussian width is at least :math:`\sigma\sqrt{E[Y]/(-2\log\epsilon)}`.
    At this width the Gaussian density one RMS displacement :math:`\sigma\sqrt{E[Y]}`
    from the centre is machine epsilon times its peak.
    """

    @property
    def _gamma_scalar(self) -> jax.Array:
        return self._joint.gamma[0]

    def _pinv_grids(self) -> tuple[jax.Array, jax.Array]:
        log_kernel = lambda w: self.log_prob(jnp.atleast_1d(w))
        m = self.mean()
        anchor = jnp.where(jnp.isfinite(m), m, self._mu_scalar)
        E_log_Y, _, E_Y = self._subordinator_expectations()
        finfo = jnp.finfo(jnp.float64)
        y0 = jnp.exp(jnp.clip(E_log_Y, jnp.log(finfo.tiny), jnp.log(finfo.max)))
        gamma_mixing = self.subordinator().to_gig().b == 0
        mean_y = jnp.where(gamma_mixing & jnp.isfinite(E_Y), E_Y, 0.)
        width = self._sigma_scalar * jnp.sqrt(jnp.maximum(y0, mean_y / (-2 * jnp.log(finfo.eps))))
        gamma_abs = jnp.abs(self._gamma_scalar)
        scale = width + gamma_abs * jnp.where(gamma_abs == 0, 0., y0)
        return build_pinv_table(log_kernel, anchor, scale=scale)

    def quantile_table(self) -> QuantileTable:
        r"""Frozen PINV table for amortised :meth:`cdf` / :meth:`ppf` / sampling.

        Per-call :meth:`cdf` / :meth:`ppf` rebuild the table; hold the return
        value when evaluating many quantiles at fixed parameters.
        """
        u_grid, x_grid = self._pinv_grids()
        return QuantileTable(u_grid=u_grid, x_grid=x_grid)

    def cdf(self, x: jax.Array) -> jax.Array:
        r"""CDF :math:`F(x)` via PINV lookup."""
        return self.quantile_table().cdf(x)

    def ppf(self, q: jax.Array) -> jax.Array:
        r"""Quantile function :math:`F^{-1}(q)` via PINV lookup."""
        return self.quantile_table().ppf(q)
