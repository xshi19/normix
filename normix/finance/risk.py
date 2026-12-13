r"""
Coherent risk measures for univariate normal-mixture portfolio returns.

Conditional Value at Risk (CVaR) provides the value, gradient and Hessian
in projected parameters and portfolio weights. See :doc:`/theory/cvar_derivatives`.

Student-t CVaR uses the closed-form tail mean. Other mixtures integrate
the conditional normal over a positive scenario measure of :math:`Y` by
quadrature. An array supplies equal-weight Monte Carlo draws for any family.
Deterministic VaR uses the projected distribution's quantile.
"""
from __future__ import annotations

import abc

import equinox as eqx
import jax
import jax.numpy as jnp

from normix.distributions.student_t import StudentT, UnivariateStudentT
from normix.finance._conditional import UnivariateMixture, bracket_raw, quantile, quantile_raw
from normix.mixtures.marginal import NormalMixture
from normix.utils.quadrature import DiscreteMeasure


def _phi(z: jax.Array) -> jax.Array:
    return jnp.exp(-0.5 * z * z) / jnp.sqrt(2.0 * jnp.pi)


def _chain(coef: jax.Array, derivative: jax.Array) -> jax.Array:
    r"""Apply the chain rule with structural :math:`0\cdot(\pm\infty)=0`."""
    return jnp.where(coef == 0, 0.0, coef * derivative)


class RiskMeasure(eqx.Module):
    """Abstract base for portfolio risk measures."""

    @abc.abstractmethod
    def value(
        self, univariate: UnivariateMixture,
        scenarios: DiscreteMeasure | jax.Array | None = None,
    ) -> jax.Array:
        """Return the risk of the projected distribution."""

    @abc.abstractmethod
    def value_reduced(
        self, mu: jax.Array, gamma: jax.Array, sigma: jax.Array, scenarios: DiscreteMeasure | jax.Array,
    ) -> jax.Array:
        r"""Risk from raw scalar parameters :math:`(\tilde\mu, \tilde\gamma, \tilde\sigma)`.

        The univariate normal mixture is
        :math:`\tilde\mu + \tilde\gamma Y + \tilde\sigma\sqrt{Y}Z`. Unlike
        :meth:`value`, this signature takes plain scalars (no distribution
        object) and must be Bessel-/PINV-free so it can be
        :func:`jax.vmap`-ed across an efficient-surface grid that shares the
        scenario measure ``scenarios``.
        """

    def value_grad_hess_w(
        self, model: NormalMixture | StudentT, w: jax.Array,
        scenarios: DiscreteMeasure | jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        r"""Return :math:`(r(w), \nabla_w r, H_r(w))` in one evaluation.

        Implement this method for :mod:`~normix.finance.transaction_costs`
        and :mod:`~normix.finance.diversification`. Value-only measures
        raise ``NotImplementedError``.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not provide the fused derivative bundle"
        )


class CVaR(RiskMeasure):
    r"""Conditional Value at Risk at tail probability :math:`\alpha \in (0, 1)`.

    For a univariate normal mixture :math:`X = \tilde\mu + \tilde\gamma Y
    + \tilde\sigma \sqrt{Y} Z`, the value is computed in closed form
    conditional on :math:`Y`:

    .. math::

        \operatorname{CVaR}_\alpha(X) = \frac{1}{\alpha} E_Y\!\left[
        \tilde\sigma \sqrt{Y} \, \varphi(z_Y)
        - (\tilde\mu + \tilde\gamma Y) \Phi(z_Y) \right],

    where :math:`z_Y = (x_\alpha - \tilde\mu - \tilde\gamma Y)
    / (\tilde\sigma \sqrt{Y})` and :math:`x_\alpha = -\operatorname{VaR}_\alpha`
    is found by transformed bisection on the conditional CDF under the same
    measure as the integral.

    With ``scenarios=None``, Student-t uses
    :math:`-\tilde\mu+\tilde\sigma(\nu+t_\alpha^2)f_\nu(t_\alpha)/((\nu-1)\alpha)`
    for :math:`\nu>1`, where :math:`t_\alpha` and :math:`f_\nu` are the
    standard Student quantile and density. For :math:`\nu\le1` the loss
    is :math:`+\infty`. Other families use subordinator quadrature.
    See :doc:`/theory/quadrature_scenarios` for accuracy and moment domains.

    Notes
    -----
    At zero skew with divergent CVaR, derivatives represent limits under
    tail truncation, not classical derivatives of an infinite-valued function.
    The scalar scale derivative is :math:`+\infty`; its second derivative
    is zero because each truncated risk is linear in scale. Portfolio
    chain-rule terms preserve exact zero coefficients and otherwise retain
    the sign of the product with an infinite derivative.
    """

    alpha: float = eqx.field(static=True)

    def __init__(self, alpha: float) -> None:
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        object.__setattr__(self, 'alpha', float(alpha))

    # ------------------------------------------------------------------
    # VaR
    # ------------------------------------------------------------------

    def var(self, univariate: UnivariateMixture) -> jax.Array:
        r""":math:`\operatorname{VaR}_\alpha` via the deterministic quantile."""
        return -univariate.ppf(self.alpha)

    def _var_cmc(
        self, univariate: UnivariateMixture, scenarios: DiscreteMeasure | jax.Array | None = None,
    ) -> jax.Array:
        r""":math:`\operatorname{VaR}_\alpha` under the supplied scenario measure."""
        Q = DiscreteMeasure.coerce(scenarios, univariate.subordinator())
        return -quantile(univariate, self.alpha, Q)

    # ------------------------------------------------------------------
    # Scalar-space value and derivatives
    # ------------------------------------------------------------------

    def _cvar_from_quantile(
        self, mu: jax.Array, gamma: jax.Array, sigma: jax.Array,
        x_alpha: jax.Array, scenarios: DiscreteMeasure,
    ) -> jax.Array:
        r"""CVaR integral given the conditional quantile :math:`x_\alpha`.

        :math:`\operatorname{CVaR}_\alpha = -\frac{1}{\alpha} E_Y[(\tilde\mu
        + \tilde\gamma Y)\Phi(z_Y) - \tilde\sigma\sqrt{Y}\varphi(z_Y)]` with
        :math:`z_Y = (x_\alpha - \tilde\mu - \tilde\gamma Y)/(\tilde\sigma
        \sqrt{Y})`. The equivalent Rockafellar–Uryasev objective at the
        frozen root preserves first derivatives in subordinator parameters.
        Shared by :meth:`value` and :meth:`value_reduced`.
        """
        Y, p = scenarios.Y, scenarios.p
        sqY = jnp.sqrt(Y)
        z = (x_alpha - mu - gamma * Y) / (sigma * sqY)
        Phi = jax.scipy.stats.norm.cdf(z)
        phi = _phi(z)
        value = -x_alpha + p @ ((x_alpha - mu - gamma * Y) * Phi + sigma * sqY * phi) / self.alpha
        divergent = ((gamma < 0) & (scenarios.tail_index <= 1)) | (
            (gamma == 0) & (scenarios.tail_index <= 0.5))
        return jnp.where(divergent, jnp.inf, value)

    def _scalar_bundle(
        self, univariate: UnivariateMixture, scenarios: DiscreteMeasure | jax.Array | None,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        r"""Return CVaR and both derivatives at a shared quantile.

        The coordinates are location, skew and scale. Student-t omits skew.
        """
        mu = univariate._mu_scalar
        sigma = univariate._sigma_scalar
        if isinstance(univariate, UnivariateStudentT):
            c = (univariate._standard_tail_loss(self.alpha) if scenarios is None
                 else self.value_reduced(0., 0., 1., scenarios))
            return -mu + sigma * c, jnp.array([-1., c]), jnp.zeros((2, 2))
        gamma = univariate._gamma_scalar
        scenarios = DiscreteMeasure.coerce(scenarios, univariate.subordinator())
        x_alpha = quantile(univariate, self.alpha, scenarios)
        Y, p = scenarios.Y, scenarios.p
        sqY = jnp.sqrt(Y)
        z = (x_alpha - mu - gamma * Y) / (sigma * sqY)
        Phi = jax.scipy.stats.norm.cdf(z)
        phi = _phi(z)

        rcvar = self._cvar_from_quantile(mu, gamma, sigma, x_alpha, scenarios)
        d_mu = jnp.asarray(-1.0, dtype=jnp.float64)
        d_gamma = -(p @ (Y * Phi)) / self.alpha
        d_gamma = jnp.where((gamma <= 0) & (scenarios.tail_index <= 1), -jnp.inf, d_gamma)
        num = p @ (sqY * phi)
        d_sigma = num / self.alpha
        d_sigma = jnp.where((gamma == 0) & (scenarios.tail_index <= 0.5), jnp.inf, d_sigma)
        g = jnp.stack([d_mu, d_gamma, d_sigma])

        den = p @ (phi / sqY)
        dvar_dgamma = -num / den
        d2_gg = p @ (sqY * phi * (dvar_dgamma + Y)) / (self.alpha * sigma)
        d2_gs = -(gamma / sigma) * d2_gg
        d2_ss = -(gamma / sigma) * d2_gs
        d2_gg = jnp.where((gamma == 0) & (scenarios.tail_index <= 1.5), jnp.inf, d2_gg)
        H = jnp.zeros((3, 3), dtype=jnp.float64)
        H = H.at[1, 1].set(d2_gg)
        H = H.at[1, 2].set(d2_gs)
        H = H.at[2, 1].set(d2_gs)
        H = H.at[2, 2].set(d2_ss)
        return rcvar, g, H

    def value(
        self, univariate: UnivariateMixture,
        scenarios: DiscreteMeasure | jax.Array | None = None,
    ) -> jax.Array:
        if isinstance(univariate, UnivariateStudentT):
            return self._scalar_bundle(univariate, scenarios)[0]
        Q = DiscreteMeasure.coerce(scenarios, univariate.subordinator())
        x_alpha = quantile(univariate, self.alpha, Q)
        return self._cvar_from_quantile(
            univariate._mu_scalar, univariate._gamma_scalar,
            univariate._sigma_scalar, x_alpha, Q,
        )

    def value_reduced(
        self, mu: jax.Array, gamma: jax.Array, sigma: jax.Array, scenarios: DiscreteMeasure | jax.Array,
    ) -> jax.Array:
        r"""CVaR from raw scalar parameters, vectorizable over a surface grid.

        For a Student-t projection under explicit scenarios use zero skew
        and the square root of the projected scatter as ``sigma``.
        Use :meth:`value` for the analytical Student-t tail mean.

        Inverts the conditional CDF for :math:`x_\alpha` by bisection on
        the component-quantile bracket :math:`[\min_i q_i, \max_i q_i]`,
        :math:`q_i = \tilde\mu + \tilde\gamma Y_i + \tilde\sigma\sqrt{Y_i}\,
        \Phi^{-1}(\alpha)`. The bracket contains the root for every positive scenario measure.
        No PINV table and no Bessel evaluation; the CVaR integral is
        ``_cvar_from_quantile``.

        Raises
        ------
        equinox.EquinoxRuntimeError
            If the result is NaN, also under ``jit`` and ``vmap``. Divergent
            moments return infinity.
        """
        Q = DiscreteMeasure.coerce(scenarios)
        lo, hi = bracket_raw(self.alpha, mu, gamma, sigma, Q)
        x_alpha = quantile_raw(self.alpha, mu, gamma, sigma, Q, lo, hi)
        value = self._cvar_from_quantile(mu, gamma, sigma, x_alpha, Q)
        return eqx.error_if(
            value, jnp.isnan(value),
            "CVaR.value_reduced: non-finite CVaR; mu, gamma, sigma and Y "
            "must be finite with sigma * sqrt(Y) > 0")

    def gradient_scalar(
        self, univariate: UnivariateMixture, scenarios: DiscreteMeasure | jax.Array | None = None,
    ) -> jax.Array:
        r"""Return :math:`(\partial r / \partial \tilde\mu,
        \partial r / \partial \tilde\gamma, \partial r / \partial \tilde\sigma)`.

        Student-t omits the skew coordinate and holds :math:`\nu` fixed.
        """
        _, g, _ = self._scalar_bundle(univariate, scenarios)
        return g

    def hessian_scalar(
        self, univariate: UnivariateMixture, scenarios: DiscreteMeasure | jax.Array | None = None,
    ) -> jax.Array:
        r"""Return the Hessian in the coordinates of :meth:`gradient_scalar`.

        Student-t has a :math:`2 \times 2` zero Hessian at fixed :math:`\nu`.
        Other mixtures have a :math:`3 \times 3` Hessian with a zero location
        row and column, as in :eq:`cvar-nm-hessian`.
        """
        _, _, H = self._scalar_bundle(univariate, scenarios)
        return H

    # ------------------------------------------------------------------
    # Portfolio-space value, gradient, Hessian (chain rule)
    # ------------------------------------------------------------------

    @eqx.filter_jit
    def value_w(
        self, model: NormalMixture | StudentT, w: jax.Array,
        scenarios: DiscreteMeasure | jax.Array | None = None,
    ) -> jax.Array:
        return self.value(model.project(w), scenarios)

    @eqx.filter_jit
    def gradient_w(
        self, model: NormalMixture | StudentT, w: jax.Array,
        scenarios: DiscreteMeasure | jax.Array | None = None,
    ) -> jax.Array:
        r"""Gradient :math:`\nabla_w r_{\operatorname{CVaR}_\alpha}(w)`."""
        return self.value_grad_hess_w(model, w, scenarios)[1]

    @eqx.filter_jit
    def hessian_w(
        self, model: NormalMixture | StudentT, w: jax.Array,
        scenarios: DiscreteMeasure | jax.Array | None = None,
    ) -> jax.Array:
        r"""Hessian :math:`H_{r_{\operatorname{CVaR}_\alpha}}(w)`."""
        return self.value_grad_hess_w(model, w, scenarios)[2]

    @eqx.filter_jit
    def value_grad_hess_w(
        self, model: NormalMixture | StudentT, w: jax.Array,
        scenarios: DiscreteMeasure | jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        r"""Return :math:`(r, \nabla_w r, H_r)` with one projection and one quantile solve."""
        w = jnp.asarray(w, dtype=jnp.float64)
        uni = model.project(w)
        value, g, H = self._scalar_bundle(uni, scenarios)
        sigma = uni._sigma_scalar
        Sigma = model.sigma()
        Sigma_w = Sigma @ w
        outer = jnp.outer(Sigma_w, Sigma_w)
        grad = -model.mu + _chain(Sigma_w / sigma, g[-1])
        curvature = _chain((sigma**2 * Sigma - outer) / sigma**3, g[-1])
        if isinstance(model, StudentT):
            return value, grad, curvature

        gamma = model.gamma
        grad = grad + _chain(gamma, g[1])
        cross = jnp.outer(gamma, Sigma_w)
        hess = (
            _chain(jnp.outer(gamma, gamma), H[1, 1])
            + _chain((cross + cross.T) / sigma, H[1, 2])
            + _chain(outer / sigma**2, H[2, 2])
            + curvature
        )
        return value, grad, hess

    def step_resolution(
        self, univariate: UnivariateMixture,
        scenarios: DiscreteMeasure | jax.Array | None = None,
    ) -> jax.Array:
        r"""Transition width divided by local node spacing in :math:`\log Y`.

        Reports :math:`R=1/(\rho_{loc}\,h)` at the conditional-CDF step.
        A small value suggests increasing the node count; this is a
        heuristic, not an error bound. Returns infinity when there is no
        positive step, and zero when the step lies outside the node range.
        Duplicate and zero-mass nodes do not improve resolution.
        """
        if isinstance(univariate, UnivariateStudentT):
            return jnp.asarray(jnp.inf)
        Q = DiscreteMeasure.coerce(scenarios, univariate.subordinator())
        x = quantile(univariate, self.alpha, Q)
        gamma, sigma = univariate._gamma_scalar, univariate._sigma_scalar
        yc = (x - univariate._mu_scalar) / jnp.where(gamma != 0, gamma, 1.0)
        sc = jnp.log(jnp.where(yc > 0, yc, 1.0))
        s = jnp.log(Q.Y)
        active = jnp.isfinite(Q.log_p)
        left = jnp.max(jnp.where(active & (s < sc), s, -jnp.inf))
        right = jnp.min(jnp.where(active & (s >= sc), s, jnp.inf))
        rho = jnp.abs(gamma) * jnp.sqrt(jnp.maximum(yc, 0.0)) / sigma
        resolution = 1.0 / (rho * (right - left))
        return jnp.where((gamma == 0) | (yc <= 0), jnp.inf, resolution)
