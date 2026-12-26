"""
InverseGamma distribution as an exponential family.

.. math::

    p(x \\mid \\alpha, \\beta) = \\frac{\\beta^\\alpha}{\\Gamma(\\alpha)}
    x^{-\\alpha-1} e^{-\\beta/x}, \\quad x > 0

**Exponential family structure:**

.. math::

    h(x) = 1, \\quad t(x) = [-1/x,\\; \\log x]

.. math::

    \\theta = [\\beta,\\; -(\\alpha+1)], \\quad \\theta_1 > 0,\\; \\theta_2 < -1

.. math::

    \\psi(\\theta) = \\log\\Gamma(-\\theta_2-1) - (-\\theta_2-1)\\log\\theta_1
    = \\log\\Gamma(\\alpha) - \\alpha\\log\\beta

.. math::

    \\eta = [-\\alpha/\\beta,\\; \\log\\beta - \\psi(\\alpha)]
    \\quad (E[-1/X],\\; E[\\log X])
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from normix.distributions.gamma import Gamma
from normix.exponential_family import ExponentialFamily, _checked_rate
from normix.utils.constants import SCENARIO_QUAD_NODES
from normix.utils.gammainc import _log_gammaincinv
from normix.utils.quadrature import DiscreteMeasure


class InverseGamma(ExponentialFamily):
    r"""InverseGamma(:math:`\alpha`, :math:`\beta`) — shape :math:`\alpha > 0`, rate :math:`\beta > 0`."""

    alpha: jax.Array
    beta: jax.Array

    def __init__(self, alpha, beta):
        self.alpha = jnp.asarray(alpha, dtype=jnp.float64)
        self.beta = _checked_rate(beta)

    @classmethod
    def _on_positive_support(cls) -> bool:
        return True

    def _log_density_at_zero(self) -> jax.Array:
        r"""Limit as :math:`x \to 0^+`: :math:`-\infty` for :math:`\beta > 0`.

        :math:`e^{-\beta/x}` dominates every power. :math:`\beta = 0` leaves
        :math:`x^{-\alpha-1}`, which diverges.
        """
        return jnp.where(self.beta > 0.0, -jnp.inf, jnp.inf)

    # ------------------------------------------------------------------
    # Tier 1: Exponential family interface
    # ------------------------------------------------------------------

    @classmethod
    def _log_partition_from_theta(cls, theta: jax.Array) -> jax.Array:
        return cls.from_natural(theta).log_partition()

    def log_partition(self) -> jax.Array:
        r"""Evaluate :math:`\psi` before the shift :math:`-\alpha-1` can round to :math:`-1`."""
        return Gamma(self.alpha, self.beta).log_partition()

    def natural_params(self) -> jax.Array:
        # θ = [β, -(α+1)]
        return jnp.array([self.beta, -(self.alpha + 1.0)])

    @staticmethod
    def sufficient_statistics(x: jax.Array) -> jax.Array:
        x = jnp.asarray(x, dtype=jnp.float64)
        return jnp.array([-1.0 / x, jnp.log(x)])

    @staticmethod
    def log_base_measure(x: jax.Array) -> jax.Array:
        return jnp.where(x > 0, jnp.zeros((), jnp.float64), -jnp.inf)

    # ------------------------------------------------------------------
    # Tier 2: Analytical gradient and Hessian of log-partition
    # ------------------------------------------------------------------

    @classmethod
    def _grad_log_partition(cls, theta: jax.Array) -> jax.Array:
        r""":math:`\nabla\psi(\theta) = [-\alpha/\beta,\; \log\beta - \psi(\alpha)]`. Analytical."""
        return cls.from_natural(theta).expectation_params()

    def expectation_params(self, backend: str = "jax") -> jax.Array:
        r"""Return :math:`(E[-1/X], E[\log X])` from the Gamma law of :math:`1/X`."""
        return -Gamma(self.alpha, self.beta).expectation_params(backend)[::-1]

    @classmethod
    def _hessian_log_partition(cls, theta: jax.Array) -> jax.Array:
        r""":math:`\nabla^2\psi(\theta) = [[\alpha/\beta^2,\; 1/\beta],\; [1/\beta,\; \psi'(\alpha)]]`. Analytical.

        :math:`H_{00} = \partial^2\psi/\partial\theta_1^2 = \alpha/\beta^2`,
        :math:`H_{01} = 1/\beta` (:math:`\partial\alpha/\partial\theta_2 = -1`),
        :math:`H_{11} = \psi'(\alpha)` (trigamma).
        """
        return cls.from_natural(theta).fisher_information()

    def fisher_information(self, backend: str = "jax") -> jax.Array:
        r"""Return the covariance of :math:`(-1/X,\log X)` using the stored shape."""
        return Gamma(self.alpha, self.beta).fisher_information(backend)[::-1, ::-1]

    # ------------------------------------------------------------------
    # Moments and sampling
    # ------------------------------------------------------------------

    def mean(self) -> jax.Array:
        r""":math:`E[X] = \beta/(\alpha-1)` for :math:`\alpha > 1`, else :math:`+\infty`.

        Closed form; not routed through :meth:`raw_moment`. Dummy interior
        :math:`\alpha` in the unused :func:`jnp.where` branch keeps the
        pole at :math:`\alpha=1` from producing ``0 * inf`` gradients.
        """
        exists = self.alpha > 1.0
        a = jnp.where(exists, self.alpha, 2.0)
        return jnp.where(exists, self.beta / (a - 1.0), jnp.inf)

    def var(self) -> jax.Array:
        r""":math:`\mathrm{Var}[X] = \beta^2/((\alpha-1)^2(\alpha-2))` for :math:`\alpha > 2`, else :math:`+\infty`."""
        exists = self.alpha > 2.0
        a = jnp.where(exists, self.alpha, 3.0)
        return jnp.where(
            exists, self.beta**2 / ((a - 1.0)**2 * (a - 2.0)), jnp.inf,
        )

    def quadrature(self, n_nodes: int = SCENARIO_QUAD_NODES) -> DiscreteMeasure:
        r"""Probability quadrature in :math:`\log Y`; see :meth:`~normix.distributions.generalized_inverse_gaussian.GeneralizedInverseGaussian.quadrature`."""
        return self.to_gig().quadrature(n_nodes)

    def raw_moment(self, k: jax.Array) -> jax.Array:
        r"""Raw moment :math:`E[X^k] = \beta^k\,\Gamma(\alpha-k)/\Gamma(\alpha)`.

        Finite iff :math:`k < \alpha`; returns :math:`+\infty` otherwise.
        The meromorphic continuation of :math:`\Gamma(\alpha-k)/\Gamma(\alpha)`
        is not a moment.
        """
        return self.raw_moments(jnp.asarray(k, dtype=jnp.float64))

    def _moment_exists(self, k: jax.Array) -> jax.Array:
        return k < self.alpha

    def raw_moments(self, ks: jax.Array) -> jax.Array:
        r"""Vectorised :meth:`raw_moment` over orders ``ks``."""
        ks = jnp.asarray(ks, dtype=jnp.float64)
        exists = self._moment_exists(ks)
        ks_safe = jnp.where(exists, ks, 0.0)
        val = jnp.exp(
            ks_safe * jnp.log(self.beta)
            + jax.scipy.special.gammaln(self.alpha - ks_safe)
            - jax.scipy.special.gammaln(self.alpha)
        )
        return jnp.where(exists, val, jnp.inf)

    def log_density_power(self, alpha: jax.Array) -> jax.Array:
        r"""Log density-power integral :math:`R(q) = \log\int p^q`.

        Finite iff :math:`q\theta \in \Theta`, i.e. :math:`q > 0` and
        :math:`q(\alpha+1)-1 > 0`. Outside that set :math:`\int p^q = +\infty`,
        so this returns :math:`+\infty`;
        :meth:`~normix.exponential_family.ExponentialFamily.renyi`
        then has the correct sign through :math:`H_q = R(q)/(1-q)`.
        """
        return Gamma(self.alpha, self.beta)._log_density_power(alpha, shift=-1.)

    def mode(self) -> jax.Array:
        r"""Mode :math:`\beta / (\alpha + 1)` (closed form, valid for all :math:`\alpha > 0`)."""
        return self.beta / (self.alpha + 1.0)

    def cdf(self, x: jax.Array) -> jax.Array:
        return self._cdf_on_positive_line(
            x, lambda z: jax.scipy.special.gammaincc(self.alpha, self.beta / z))

    def ppf(self, q: jax.Array) -> jax.Array:
        r"""Quantile function :math:`F^{-1}(q) = \beta / \mathrm{gammaincinv}(\alpha, 1-q)`.

        Follows from :math:`F(x) = 1 - P(\alpha, \beta/x) = q`.
        """
        q = jnp.asarray(q, dtype=jnp.float64)
        return jnp.exp(jnp.log(self.beta) - _log_gammaincinv(self.alpha, q, upper=True))

    def rvs(self, n: int, seed: int = 42) -> jax.Array:
        r"""Sample *n* observations from :math:`\mathrm{InvGamma}(\alpha, \beta)` via JAX PRNG.

        Uses the relation: if :math:`X \sim \mathrm{Gamma}(\alpha, 1/\beta)` then
        :math:`1/X \sim \mathrm{InvGamma}(\alpha, \beta)`.
        """
        key = jax.random.PRNGKey(seed)
        g = jax.random.gamma(key, self.alpha, shape=(n,), dtype=jnp.float64)
        return self.beta / g

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_natural(cls, theta: jax.Array) -> "InverseGamma":
        theta = jnp.asarray(theta, dtype=jnp.float64)
        alpha = -theta[1] - 1.0
        beta = theta[0]
        return cls(alpha=alpha, beta=beta)

    def to_gig(self, *, boundary_eps: float = 0.0):
        r"""Exact embedding into the GIG family.

        InverseGamma(:math:`\alpha`, :math:`\beta`) is the :math:`a \to 0`
        limit of GIG(:math:`p = -\alpha,\; a,\; b = 2\beta`). With
        ``boundary_eps = 0`` the embedding stores ``a = 0`` exactly; pass a
        small positive value to stay in the strict interior of GIG's domain.
        """
        from normix.distributions.generalized_inverse_gaussian import GIG
        return GIG(
            p=-self.alpha,
            a=jnp.full_like(self.alpha, boundary_eps),
            b=2.0 * self.beta,
        )

    def _divergence_lift(self):
        """Divergence gauge is GIG (``boundary_eps = 0``)."""
        return self.to_gig(boundary_eps=0.0)

    def _gig_layout_eta(self, backend: str = "jax"):
        r"""GIG-layout :math:`(E[\log X], E[1/X], E[X])` as :math:`(\eta_{\mathrm{fin}}, m, v)`.

        :math:`E[X]=\beta/(\alpha-1)` for :math:`\alpha>1` and :math:`+\infty`
        for :math:`0<\alpha\le 1`. For every positive shape,
        :math:`E[\log X]=\log\beta-\psi(\alpha)` and :math:`E[1/X]=\alpha/\beta`.
        Both backends use these closed forms.
        """
        del backend
        alpha, beta = self.alpha, self.beta
        E_log = jnp.log(beta) - jax.scipy.special.digamma(alpha)
        E_inv = alpha / beta
        m = self.mean()
        eta_fin = jnp.array([E_log, E_inv, 0.0])
        v = jnp.array([0.0, 0.0, 1.0])
        return eta_fin, m, v

    def _divergence_eta(self):
        r"""GIG-coordinate split: :math:`E[X]` may be :math:`+\infty` for :math:`\alpha\le 1`."""
        return self._gig_layout_eta()

    def _gig_layout_cov(self, backend: str = "jax") -> jax.Array:
        r"""Covariance of :math:`(\log X, 1/X, X)`.

        :math:`X=1/W` with :math:`W\sim\mathrm{Gamma}(\alpha,\beta)`, so the
        matrix is the signed permutation of
        ``Gamma._b_covariance``. Entries that
        need :math:`E[X]` (:math:`\alpha\le 1`) or :math:`E[X^2]`
        (:math:`\alpha\le 2`) are :math:`+\infty`.
        """
        del backend
        cov_w = Gamma._b_covariance(self.alpha, self.beta)
        src = jnp.array([0, 2, 1])
        raw = cov_w[jnp.ix_(src, src)]
        signs = jnp.array([-1.0, 1.0, 1.0])
        signed = signs[:, None] * raw * signs[None, :]
        return jnp.where(jnp.isinf(raw), jnp.inf, signed)

    @classmethod
    def from_expectation(
        cls,
        eta: jax.Array,
        *,
        theta0=None,
        maxiter: int = 100,
        tol: float = 1e-12,
        backend: str = "jax",
        **kwargs,
    ) -> "InverseGamma":
        r"""
        :math:`\eta = [-\alpha/\beta,\; \log\beta - \psi(\alpha)]`.

        :math:`\beta = \alpha / (-\eta_1)`;  solve
        :math:`\psi(\alpha) - \log\alpha = -\eta_2 - \log(-\eta_1)` via Newton.

        Parameters
        ----------
        backend : str
            ``'jax'`` (default): Newton with implicit forward/reverse derivatives
            (JIT-compatible). The derivative is the inverse Fisher matrix
            in the regular interior; singular or nonfinite solutions have
            NaN derivatives.
            ``'cpu'``: ``scipy.special`` digamma/polygamma (eager-only; no JAX AD).

        Raises
        ------
        ValueError
            The backend is unknown or the moments of :math:`1/X` violate
            the Gamma domain. Invalid traced moments raise a runtime error.
        """
        eta = jnp.asarray(eta, dtype=jnp.float64)
        reciprocal = Gamma.from_expectation(-jnp.flip(eta), backend=backend)
        return cls(alpha=reciprocal.alpha, beta=reciprocal.beta)
