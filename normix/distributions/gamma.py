"""
Gamma distribution as an exponential family.

.. math::

    p(x \\mid \\alpha, \\beta) = \\frac{\\beta^\\alpha}{\\Gamma(\\alpha)}
    x^{\\alpha-1} e^{-\\beta x}, \\quad x > 0

**Exponential family structure:**

.. math::

    h(x) = 1, \\quad t(x) = [\\log x,\\; x]

.. math::

    \\theta = [\\alpha-1,\\; -\\beta], \\quad \\theta_1 > -1,\\; \\theta_2 < 0

.. math::

    \\psi(\\theta) = \\log\\Gamma(\\theta_1+1) - (\\theta_1+1)\\log(-\\theta_2)

.. math::

    \\eta = [\\psi(\\alpha) - \\log\\beta,\\; \\alpha/\\beta]
    \\quad \\text{(digamma, mean)}
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from normix.exponential_family import ExponentialFamily, _check_backend, _check_domain, _checked_rate
from normix.utils.constants import GAMMA_NEWTON_TOL, SCENARIO_QUAD_NODES
from normix.utils.gammainc import gammaincinv
from normix.utils.quadrature import DiscreteMeasure


class Gamma(ExponentialFamily):
    r"""Gamma(:math:`\alpha`, :math:`\beta`) distribution — shape :math:`\alpha > 0`, rate :math:`\beta > 0`."""

    alpha: jax.Array   # shape
    beta: jax.Array    # rate

    def __init__(self, alpha, beta):
        self.alpha = jnp.asarray(alpha, dtype=jnp.float64)
        self.beta = _checked_rate(beta)

    @classmethod
    def _on_positive_support(cls) -> bool:
        return True

    def _log_density_at_zero(self) -> jax.Array:
        r"""Limit of :math:`\log p(x)` as :math:`x \to 0^+`.

        :math:`+\infty` for :math:`\alpha < 1`, :math:`\log\beta` for
        :math:`\alpha = 1`, and :math:`-\infty` for :math:`\alpha > 1`.
        """
        log_beta = jnp.log(self.beta)
        return jnp.where(
            self.alpha < 1.0,
            jnp.inf,
            jnp.where(self.alpha == 1.0, log_beta, -jnp.inf),
        )

    # ------------------------------------------------------------------
    # Tier 1: Exponential family interface
    # ------------------------------------------------------------------

    @classmethod
    def _log_partition_from_theta(cls, theta: jax.Array) -> jax.Array:
        return cls.from_natural(theta).log_partition()

    def _valid(self) -> jax.Array:
        return (self.alpha > 0) & (self.beta > 0) & jnp.isfinite(self.alpha) & jnp.isfinite(self.beta)

    def log_partition(self) -> jax.Array:
        r"""Evaluate :math:`\psi` before the shift :math:`\alpha-1` can round to :math:`-1`."""
        psi = jax.scipy.special.gammaln(self.alpha) - self.alpha * jnp.log(self.beta)
        finite = jnp.isfinite(self.alpha) & jnp.isfinite(self.beta)
        return jnp.where(self._valid(), psi, jnp.where(finite, jnp.inf, jnp.nan))

    def natural_params(self) -> jax.Array:
        return jnp.array([self.alpha - 1.0, -self.beta])

    @staticmethod
    def sufficient_statistics(x: jax.Array) -> jax.Array:
        x = jnp.asarray(x, dtype=jnp.float64)
        return jnp.array([jnp.log(x), x])

    @staticmethod
    def log_base_measure(x: jax.Array) -> jax.Array:
        return jnp.where(x > 0, jnp.zeros((), jnp.float64), -jnp.inf)

    # ------------------------------------------------------------------
    # Tier 2: Analytical gradient and Hessian of log-partition
    # ------------------------------------------------------------------

    @classmethod
    def _grad_log_partition(cls, theta: jax.Array) -> jax.Array:
        r""":math:`\nabla\psi(\theta) = [\psi(\alpha) - \log\beta,\; \alpha/\beta]`. Analytical."""
        return cls.from_natural(theta).expectation_params()

    def expectation_params(self, backend: str = "jax") -> jax.Array:
        r"""Return :math:`(E[\log X], E[X])` using the stored shape."""
        _check_backend(backend)
        log_moment = self._expected_log(self.alpha, self.beta, jnp, jax.scipy.special.digamma)
        eta = jnp.array([log_moment, self.mean()])
        return jnp.where(self._valid(), eta, jnp.nan)

    @classmethod
    def _hessian_log_partition(cls, theta: jax.Array) -> jax.Array:
        r""":math:`\nabla^2\psi(\theta) = [[\psi'(\alpha),\; 1/\beta],\; [1/\beta,\; \alpha/\beta^2]]`. Analytical."""
        return cls.from_natural(theta).fisher_information()

    def fisher_information(self, backend: str = "jax") -> jax.Array:
        r"""Return the covariance of :math:`(\log X,X)` using the stored shape."""
        _check_backend(backend)
        H00 = jax.scipy.special.polygamma(1, self.alpha)
        H01 = 1.0 / self.beta
        return jnp.where(self._valid(), jnp.array([[H00, H01], [H01, self.var()]]), jnp.nan)

    # ------------------------------------------------------------------
    # Moments and sampling
    # ------------------------------------------------------------------

    def mean(self) -> jax.Array:
        return self.alpha / self.beta

    def var(self) -> jax.Array:
        return self.mean() / self.beta

    def quadrature(self, n_nodes: int = SCENARIO_QUAD_NODES) -> DiscreteMeasure:
        r"""Probability quadrature in :math:`\log Y`; see :meth:`~normix.distributions.generalized_inverse_gaussian.GeneralizedInverseGaussian.quadrature`."""
        return self.to_gig().quadrature(n_nodes)

    def raw_moment(self, k: jax.Array) -> jax.Array:
        r"""Raw moment :math:`E[X^k] = \Gamma(\alpha+k)/(\Gamma(\alpha)\,\beta^k)`.

        Finite for :math:`k > -\alpha` and :math:`+\infty` otherwise.
        """
        return self.raw_moments(k)

    def _moment_exists(self, k: jax.Array) -> jax.Array:
        return k > -self.alpha

    def raw_moments(self, ks: jax.Array) -> jax.Array:
        r"""Vectorised :meth:`raw_moment` over orders ``ks``."""
        ks = jnp.asarray(ks, dtype=jnp.float64)
        exists = self._moment_exists(ks)
        ks = jnp.where(exists, ks, 0.0)
        value = jnp.exp(
            jax.scipy.special.gammaln(self.alpha + ks)
            - jax.scipy.special.gammaln(self.alpha)
            - ks * jnp.log(self.beta)
        )
        return jnp.where(exists, value, jnp.inf)

    def log_density_power(self, alpha: jax.Array) -> jax.Array:
        r"""Log density-power integral :math:`R(q) = \log\int p^q`.

        Finite iff :math:`q\theta \in \Theta`, i.e. :math:`q > 0` and
        :math:`q(\alpha-1)+1 > 0`. Outside that set :math:`\int p^q = +\infty`,
        so this returns :math:`+\infty`;
        :meth:`~normix.exponential_family.ExponentialFamily.renyi`
        then has the correct sign through :math:`H_q = R(q)/(1-q)`.
        """
        return self._log_density_power(alpha, shift=1.)

    def _log_density_power(self, q: jax.Array, *, shift: float) -> jax.Array:
        q = jnp.asarray(q, dtype=jnp.float64)
        near_one = (q >= 0.5) & (q <= 2.)
        slope = jnp.where(near_one, self.alpha, self.alpha - shift)
        offset = jnp.where(near_one, shift * (1. - q), shift)
        # Keep the multiply-add together across eager, compiled and constant orders.
        shape = jnp.polyval(jnp.stack(jnp.broadcast_arrays(slope, offset)), q, unroll=1)
        valid = (q > 0) & (shape > 0)
        powered = Gamma(jnp.where(valid, shape, 1.), jnp.where(valid, q, 1.) * self.beta)
        return jnp.where(valid, powered.log_partition() - q * self.log_partition(), jnp.inf)

    def mode(self) -> jax.Array:
        r"""Mode :math:`(\alpha - 1)/\beta` for :math:`\alpha > 1`.

        For :math:`0 < \alpha \le 1` the mode is zero by endpoint convention.
        """
        interior = self.alpha > 1.0
        root = jnp.sqrt(jnp.where(interior, self.beta, 1.0))
        return jnp.where(interior, (self.alpha - 1.0) / root / root, 0.0)

    def cdf(self, x: jax.Array) -> jax.Array:
        return self._cdf_on_positive_line(
            x, lambda z: jax.scipy.special.gammainc(self.alpha, self.beta * z))

    def ppf(self, q: jax.Array) -> jax.Array:
        r"""Quantile function :math:`F^{-1}(q) = \mathrm{gammaincinv}(\alpha, q) / \beta`."""
        q = jnp.asarray(q, dtype=jnp.float64)
        return gammaincinv(self.alpha, q) / self.beta

    def rvs(self, n: int, seed: int = 42) -> jax.Array:
        r"""Sample *n* observations from :math:`\mathrm{Gamma}(\alpha, \beta)` via JAX PRNG."""
        key = jax.random.PRNGKey(seed)
        return jax.random.gamma(key, self.alpha, shape=(n,), dtype=jnp.float64) / self.beta

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_natural(cls, theta: jax.Array) -> "Gamma":
        theta = jnp.asarray(theta, dtype=jnp.float64)
        return cls(alpha=theta[0] + 1.0, beta=-theta[1])

    def to_gig(self, *, boundary_eps: float = 0.0):
        r"""Exact embedding into the GIG family.

        Gamma(:math:`\alpha`, :math:`\beta`) is the :math:`b \to 0` limit of
        GIG(:math:`p = \alpha,\; a = 2\beta,\; b`). With ``boundary_eps = 0``
        the embedding stores ``b = 0`` exactly; pass a small positive value
        to stay in the strict interior of GIG's domain (matters only for
        downstream ``expectation_params`` calls on the lifted GIG).
        """
        from normix.distributions.generalized_inverse_gaussian import GIG
        return GIG(
            p=self.alpha,
            a=2.0 * self.beta,
            b=jnp.full_like(self.alpha, boundary_eps),
        )

    def _divergence_lift(self):
        """Divergence gauge is GIG (``boundary_eps = 0``)."""
        return self.to_gig(boundary_eps=0.0)

    def _gig_layout_eta(self, backend: str = "jax"):
        r"""GIG-layout :math:`(E[\log X], E[1/X], E[X])` as :math:`(\eta_{\mathrm{fin}}, m, v)`.

        :math:`E[1/X]=\beta/(\alpha-1)` for :math:`\alpha>1` and :math:`+\infty`
        for :math:`0<\alpha\le 1`. For every positive shape,
        :math:`E[\log X]=\psi(\alpha)-\log\beta` and :math:`E[X]=\alpha/\beta`.
        Both backends use these closed forms.
        """
        from normix.distributions.inverse_gamma import InverseGamma
        del backend
        alpha, beta = self.alpha, self.beta
        E_log = jax.scipy.special.digamma(alpha) - jnp.log(beta)
        E_X = self.mean()
        m = InverseGamma(alpha=alpha, beta=beta).mean()
        eta_fin = jnp.array([E_log, 0.0, E_X])
        v = jnp.array([0.0, 1.0, 0.0])
        return eta_fin, m, v

    def _divergence_eta(self):
        r"""GIG-coordinate split: :math:`E[1/X]` may be :math:`+\infty` for :math:`\alpha\le 1`."""
        return self._gig_layout_eta()

    @staticmethod
    def _b_covariance(alpha: jax.Array, beta: jax.Array) -> jax.Array:
        r"""Covariance of :math:`(\log X, 1/X, X)` for :math:`\mathrm{Gamma}(\alpha,\beta)`.

        Entries that need :math:`E[X^{-1}]` (:math:`\alpha\le 1`) or
        :math:`E[X^{-2}]` (:math:`\alpha\le 2`) are :math:`+\infty`.
        """
        alpha = jnp.asarray(alpha, dtype=jnp.float64)
        beta = jnp.asarray(beta, dtype=jnp.float64)
        var_log = jax.scipy.special.polygamma(1, alpha)
        cov_log_y = 1.0 / beta
        var_y = alpha / beta / beta

        inv_ok = alpha > 1.0
        a1 = jnp.where(inv_ok, alpha, 2.0)
        cov_log_inv = -beta / (a1 - 1.0) ** 2
        cov_y_inv = -1.0 / (a1 - 1.0)

        inv2_ok = alpha > 2.0
        a2 = jnp.where(inv2_ok, alpha, 3.0)
        var_inv = beta ** 2 / ((a2 - 1.0) ** 2 * (a2 - 2.0))

        def _finite(ok: jax.Array, val: jax.Array) -> jax.Array:
            return jnp.where(ok, val, jnp.inf)

        return jnp.array([
            [var_log, _finite(inv_ok, cov_log_inv), cov_log_y],
            [_finite(inv_ok, cov_log_inv), _finite(inv2_ok, var_inv), _finite(inv_ok, cov_y_inv)],
            [cov_log_y, _finite(inv_ok, cov_y_inv), var_y],
        ])

    def _gig_layout_cov(self, backend: str = "jax") -> jax.Array:
        r"""Covariance of :math:`(\log X, 1/X, X)` in GIG order."""
        del backend
        return self._b_covariance(self.alpha, self.beta)

    @classmethod
    def from_expectation(
        cls,
        eta: jax.Array,
        *,
        theta0=None,
        maxiter: int = 100,
        tol: float = 1e-12,
        backend: str = "jax",
        alpha_min: float | None = None,
        **kwargs,
    ) -> "Gamma":
        r"""
        Recover :math:`\alpha` and :math:`\beta` by Newton iteration on
        :math:`\psi(\alpha) - \log\alpha = \eta_1 - \log\eta_2`.

        :math:`\eta = [E[\log X],\; E[X]]` → :math:`\alpha` from digamma inversion,
        :math:`\beta = \alpha / \eta_2`.

        Parameters
        ----------
        backend : str
            ``'jax'`` (default): Newton with implicit forward/reverse derivatives
            (JIT-compatible). The derivative is the inverse Fisher matrix
            in the regular interior; singular or nonfinite solutions have
            NaN derivatives.
            ``'cpu'``: ``scipy.special`` digamma/polygamma (eager-only; no JAX AD).
        alpha_min : float, optional
            Lower bound on the fitted shape :math:`\alpha`. When set, the
            digamma-inversion result is clamped to ``jnp.maximum(alpha,
            alpha_min)`` *before* :math:`\beta = \alpha/\eta_2` is formed, so
            the projected estimate stays self-consistent. This is the opt-in
            VG estimand control (the ``ghyp`` "fix-:math:`\lambda`" analogue):
            it restricts the estimator to a region where the VG marginal
            likelihood is bounded. ``None`` (default) leaves the estimate
            unconstrained. JIT-safe (no Python branch on traced values).

        Raises
        ------
        ValueError
            ``backend`` is not ``'jax'`` or ``'cpu'``, or a concrete
            ``eta`` is not a finite Gamma moment. A finite Gamma needs
            :math:`\mathbb{E}[X] > 0` and
            :math:`\mathbb{E}[\log X] < \log\mathbb{E}[X]`.
            Equality is the infinite-shape limit. Invalid traced moments
            raise a runtime error.
        """
        _check_backend(backend)
        eta = _reject_inadmissible_gamma_eta(jnp.asarray(eta, dtype=jnp.float64))
        alpha, beta = cls._params_from_expectation(eta, backend)
        if alpha_min is not None:
            alpha = jnp.maximum(alpha, alpha_min)
            beta = alpha / eta[1]
        law = cls(alpha, beta)
        return _check_domain(
            law, law._valid(), "Gamma.from_expectation requires finite positive shape and rate",
        )

    @classmethod
    def _params_from_expectation(
        cls, eta_target: jax.Array, backend: str = "jax", *, tol: float | jax.Array = GAMMA_NEWTON_TOL,
    ) -> tuple[jax.Array, jax.Array]:
        r"""Solve in translated natural coordinates :math:`(\alpha,-\beta)`."""
        eta = jax.lax.stop_gradient(eta_target) if backend == "jax" else eta_target
        eta1, eta2 = eta[0], eta[1]
        target = eta1 - jnp.log(eta2)

        if backend == "cpu":
            alpha = _newton_digamma_cpu(float(target), tol=float(tol))
            return alpha, alpha / eta2
        alpha = _newton_digamma(target, tol=tol)
        theta = cls._implicit_natural_params(
            eta_target, jnp.array([alpha, -alpha / eta2]),
            hessian_fn=lambda t: cls(t[0], -t[1]).fisher_information(),
        )
        return theta[0], -theta[1]

    @staticmethod
    def _expected_log(alpha, beta, xp, digamma):
        r"""Evaluate :math:`\psi(\alpha)-\log\beta` without cancellation near unit mean.

        For large shapes the first omitted term is at most
        :math:`1/(120\alpha^7)` relative to the leading term.
        """
        large = alpha >= (1 / (120 * xp.finfo(xp.float64).eps)) ** (1 / 7)
        close = large & (beta >= alpha / 2) & (alpha >= beta / 2)
        a, b = xp.where(close, alpha, 1.), xp.where(close, beta, 1.)
        r = 1 / a
        gap = r / 2 + r**2 * (1 / 12 + r**2 * (-1 / 120 + r**2 / 252))
        return xp.where(close, xp.log1p((a - b) / b) - gap, digamma(alpha) - xp.log(beta))


def _reject_inadmissible_gamma_eta(eta: jax.Array) -> jax.Array:
    """Check the strict Jensen inequality before solving for the shape."""
    message = (
        "Gamma.from_expectation: no finite Gamma has these moments. "
        "Need a length-2 finite eta with E[X] > 0 and E[log X] < log E[X]."
    )
    if eta.shape != (2,):
        raise ValueError(message)
    valid = jnp.all(jnp.isfinite(eta)) & (eta[1] > 0) & (eta[0] < jnp.log(eta[1]))
    return _check_domain(eta, valid, message)


@jax.jit
def _newton_digamma(
    target: jax.Array, max_iter: int = 20, tol: float | jax.Array = GAMMA_NEWTON_TOL,
) -> jax.Array:
    r"""
    Solve :math:`\psi(\alpha) - \log\alpha = \text{target}` for :math:`\alpha > 0`
    via Newton iterations. Initialize from the small-shape pole
    :math:`-1/\alpha` or the large-shape limit :math:`-1/(2\alpha)`.

    Uses ``jax.lax.while_loop`` (typically converges in <10 steps; capped at
    ``max_iter``). Decorated with ``@jax.jit`` so repeated Python-loop calls
    (e.g. inside the VG/NInvG M-step) hit the XLA cache instead of re-tracing
    the body every time.
    """
    alpha0 = jnp.where(target < -1., 1., 0.5) / (-target)

    def _residual(alpha):
        return Gamma._expected_log(alpha, alpha, jnp, jax.scipy.special.digamma) - target

    def cond(state):
        i, alpha, f = state
        return (i < max_iter) & (jnp.abs(f) > tol * jnp.minimum(1., jnp.abs(target)))

    def body(state):
        i, alpha, f = state
        psi_prime = jax.scipy.special.polygamma(1, alpha)
        fp = psi_prime - 1.0 / alpha
        alpha_new = alpha - f / fp
        return i + 1, alpha_new, _residual(alpha_new)

    _, alpha, _ = jax.lax.while_loop(
        cond, body, (0, alpha0, _residual(alpha0)),
    )
    return alpha


def _newton_digamma_cpu(target: float, n_iter: int = 20, tol: float = GAMMA_NEWTON_TOL) -> float:
    r"""CPU variant using :func:`scipy.special.digamma` / :func:`scipy.special.polygamma`.

    No XLA tracing — suitable for the Python-loop EM path.
    """
    from scipy.special import digamma, polygamma

    alpha = (1. if target < -1. else 0.5) / (-target)

    for _ in range(n_iter):
        f = Gamma._expected_log(alpha, alpha, np, digamma) - target
        if abs(f) <= tol * min(1., abs(target)):
            break
        fp = float(polygamma(1, alpha)) - 1.0 / alpha
        if abs(fp) < 1e-30:
            break
        alpha -= f / fp

    return alpha
