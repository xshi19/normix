"""
Inverse Gaussian (Wald) distribution as an exponential family.

.. math::

    f(x \\mid \\mu, \\lambda) = \\sqrt{\\frac{\\lambda}{2\\pi}}\\,
    x^{-3/2} \\exp\\!\\left(-\\frac{\\lambda(x-\\mu)^2}{2\\mu^2 x}\\right),
    \\quad x > 0

**Exponential family structure:**

.. math::

    h(x) = (2\\pi)^{-1/2} x^{-3/2}, \\quad t(x) = [x,\\; 1/x]

.. math::

    \\theta = \\Bigl[-\\tfrac{\\lambda}{2\\mu^2},\\; -\\tfrac{\\lambda}{2}\\Bigr],
    \\quad \\theta_1 < 0,\\; \\theta_2 < 0

.. math::

    \\psi(\\theta) = -\\tfrac{1}{2}\\log(-2\\theta_2)
    - \\sqrt{(-2\\theta_1)(-2\\theta_2)}

    \\bigl(\\tfrac{1}{2}\\log(2\\pi)\\ \\text{is absorbed into}\\
    \\log h(x) = -\\tfrac{1}{2}\\log(2\\pi) - \\tfrac{3}{2}\\log x\\bigr)

.. math::

    \\eta = [E[X],\\; E[1/X]] = [\\mu,\\; 1/\\mu + 1/\\lambda]
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from normix.utils.quadrature import DiscreteMeasure
from normix.utils.constants import SCENARIO_QUAD_NODES
from normix.exponential_family import ExponentialFamily, _check_backend
from normix.utils.constants import LOG_EPS
from normix.utils.rvs import QuantileTable, build_pinv_table



class InverseGaussian(ExponentialFamily):
    r"""InverseGaussian(:math:`\mu`, :math:`\lambda`) — mean :math:`\mu > 0`, shape :math:`\lambda > 0`."""

    mu: jax.Array
    lam: jax.Array

    def __init__(self, mu, lam):
        self.mu = jnp.asarray(mu, dtype=jnp.float64)
        self.lam = jnp.asarray(lam, dtype=jnp.float64)

    @classmethod
    def _on_positive_support(cls) -> bool:
        return True

    # ------------------------------------------------------------------
    # Tier 1: Exponential family interface
    # ------------------------------------------------------------------

    @staticmethod
    def _log_partition_from_theta(theta: jax.Array) -> jax.Array:
        a = -2.0 * theta[0]   # λ/μ²
        b = -2.0 * theta[1]   # λ
        b = jnp.maximum(b, LOG_EPS)
        sqrt_ab = jnp.sqrt(jnp.maximum(a * b, 0.0))
        return -0.5 * jnp.log(b) - sqrt_ab

    def natural_params(self) -> jax.Array:
        # θ₁ = -λ/(2μ²), θ₂ = -λ/2
        return jnp.array([-self.lam / (2.0 * self.mu**2), -self.lam / 2.0])

    @staticmethod
    def sufficient_statistics(x: jax.Array) -> jax.Array:
        x = jnp.asarray(x, dtype=jnp.float64)
        return jnp.array([x, 1.0 / x])

    @staticmethod
    def log_base_measure(x: jax.Array) -> jax.Array:
        x = jnp.asarray(x, dtype=jnp.float64)
        return jnp.where(
            x > 0,
            -0.5 * jnp.log(2.0 * jnp.pi) - 1.5 * jnp.log(x),
            -jnp.inf,
        )

    # ------------------------------------------------------------------
    # Tier 2: Analytical gradient and Hessian of log-partition
    # ------------------------------------------------------------------

    @classmethod
    def _grad_log_partition(cls, theta: jax.Array) -> jax.Array:
        r""":math:`\nabla\psi(\theta) = [E[X],\; E[1/X]] = [\sqrt{b/a},\; 1/b + \sqrt{a/b}]`. Analytical."""
        a = -2.0 * theta[0]   # λ/μ²
        b = jnp.maximum(-2.0 * theta[1], LOG_EPS)   # λ
        sqrt_ab = jnp.sqrt(jnp.maximum(a * b, 0.0))
        return jnp.array([
            sqrt_ab / jnp.maximum(a, LOG_EPS),       # E[X] = μ = √(b/a)
            1.0 / b + jnp.sqrt(jnp.maximum(a / b, 0.0)),  # E[1/X] = 1/λ + 1/μ
        ])

    @classmethod
    def _hessian_log_partition(cls, theta: jax.Array) -> jax.Array:
        r""":math:`\nabla^2\psi(\theta)`. Analytical.

        .. math::

            H = \begin{pmatrix}
                (b/a)^{1/2}/a & -1/\sqrt{ab} \\
                -1/\sqrt{ab}  & 2/b^2 + \sqrt{a}/b^{3/2}
            \end{pmatrix}
            = \begin{pmatrix}
                \mu^3/\lambda & -\mu/\lambda \\
                -\mu/\lambda  & 2/\lambda^2 + 1/(\mu\lambda)
            \end{pmatrix}
        """
        a = jnp.maximum(-2.0 * theta[0], LOG_EPS)   # λ/μ²
        b = jnp.maximum(-2.0 * theta[1], LOG_EPS)   # λ
        sqrt_ab = jnp.sqrt(a * b)
        H00 = jnp.sqrt(b / a) / a                             # μ³/λ
        H01 = -1.0 / jnp.maximum(sqrt_ab, LOG_EPS)           # -μ/λ
        H11 = 2.0 / b**2 + jnp.sqrt(a) / b**1.5             # 2/λ² + 1/(μλ)
        return jnp.array([[H00, H01], [H01, H11]])

    # ------------------------------------------------------------------
    # Moments and sampling
    # ------------------------------------------------------------------

    def log_density_power(self, alpha: jax.Array) -> jax.Array:
        r"""Log density-power integral via the exact GIG embedding.

        InverseGaussian has a *non-constant* base measure,
        :math:`\log h(x) = -\tfrac{1}{2}\log(2\pi) - \tfrac{3}{2}\log x`, so
        the constant-base-measure formula in
        :class:`~normix.exponential_family.ExponentialFamily` does not apply.
        The distribution is exactly
        :math:`\mathrm{GIG}(p=-\tfrac12,\, a=\lambda/\mu^2,\, b=\lambda)`,
        where :math:`\log h \equiv 0` and the :math:`\log x` term is promoted
        to a sufficient statistic — so the density-power integral (and hence
        :meth:`~normix.exponential_family.ExponentialFamily.entropy`,
        :meth:`~normix.exponential_family.ExponentialFamily.varentropy`, and
        :meth:`~normix.exponential_family.ExponentialFamily.renyi`, which all
        route through this method) are evaluated on the GIG embedding.
        """
        return self.to_gig().log_density_power(alpha)

    def mean(self) -> jax.Array:
        return self.mu

    def var(self) -> jax.Array:
        return self.mu**3 / self.lam

    def quadrature(self, n_nodes: int = SCENARIO_QUAD_NODES) -> DiscreteMeasure:
        r"""Probability quadrature in :math:`\log Y`; see :meth:`~normix.distributions.generalized_inverse_gaussian.GeneralizedInverseGaussian.quadrature`."""
        return self.to_gig().quadrature(n_nodes)

    def raw_moment(self, k: jax.Array) -> jax.Array:
        r"""Raw moment :math:`E[X^k]` via the exact GIG embedding."""
        return self.to_gig().raw_moment(k)

    def raw_moments(self, ks: jax.Array) -> jax.Array:
        r"""Vectorised :meth:`raw_moment` over orders ``ks``."""
        return self.to_gig().raw_moments(ks)

    def mode(self) -> jax.Array:
        r"""Mode :math:`\mu\bigl(\sqrt{1 + 9\mu^2/(4\lambda^2)} - 3\mu/(2\lambda)\bigr)`.

        Closed-form maximiser of the IG density on :math:`(0, \infty)`.
        """
        return self.mu * (
            jnp.sqrt(1.0 + 9.0 * self.mu ** 2 / (4.0 * self.lam ** 2))
            - 3.0 * self.mu / (2.0 * self.lam)
        )

    def cdf(self, x: jax.Array) -> jax.Array:
        r"""CDF of the Inverse Gaussian distribution (log-space stable).

        .. math::

            F(x) = \Phi(t_1) + \exp\!\bigl(2\lambda/\mu + \log\Phi(-t_2)\bigr)

        where :math:`t_1 = \sqrt{\lambda/x}\,(x/\mu - 1)` and
        :math:`t_2 = \sqrt{\lambda/x}\,(x/\mu + 1)`.  The second term uses
        ``log_ndtr`` to avoid overflow when :math:`\lambda/\mu` is large.
        """
        def _at(z: jax.Array) -> jax.Array:
            sqrt_lam_over_x = jnp.sqrt(self.lam / z)
            t1 = sqrt_lam_over_x * (z / self.mu - 1.0)
            t2 = sqrt_lam_over_x * (z / self.mu + 1.0)
            log_term2 = 2.0 * self.lam / self.mu + jax.scipy.special.log_ndtr(-t2)
            return jax.scipy.stats.norm.cdf(t1) + jnp.exp(log_term2)

        return self._cdf_on_positive_line(x, _at)

    def quantile_table(self) -> QuantileTable:
        r"""Frozen PINV table for amortised :meth:`ppf` / sampling.

        The analytical :meth:`cdf` does not use this table; hold the return
        value when evaluating many quantiles at fixed parameters.
        """
        log_kernel = lambda w: self.log_prob(jnp.exp(w)) + w
        u_grid, x_grid = build_pinv_table(
            log_kernel, jnp.log(self.mode()), x_of_w=jnp.exp,
        )
        return QuantileTable(u_grid=u_grid, x_grid=x_grid)

    def ppf(self, q: jax.Array) -> jax.Array:
        r"""Quantile function via a PINV table built from :meth:`log_prob`.

        Trapezoidal-CDF lookup on :math:`w = \log x`, seeded at
        :math:`\log` :meth:`mode`.
        """
        return self.quantile_table().ppf(q)

    def rvs(self, n: int, seed: int = 42) -> jax.Array:
        r"""Sample *n* observations from :math:`\mathrm{InvGaussian}(\mu, \lambda)` via JAX PRNG.

        1. Draw :math:`\nu \sim \mathcal{N}(0,1)` and set
           :math:`t=\mu\nu^2/(2\lambda)`.
        2. Compute the small root :math:`x_1=\mu/(1+t+\sqrt{t(t+2)})`
           in square-root coordinates.
        3. Draw an independent :math:`z \sim \mathrm{Uniform}(0,1)`. Return
           :math:`x_1` if :math:`z \le 1/(1+x_1/\mu)`, otherwise :math:`\mu^2/x_1`.

        See :doc:`/theory/inverse_gaussian_sampling` for the Michael–Schucany–Haas derivation.
        """
        key = jax.random.PRNGKey(seed)
        key1, key2 = jax.random.split(key)

        nu = jax.random.normal(key1, shape=(n,), dtype=jnp.float64)
        sqrt_mu = jnp.sqrt(self.mu)
        half_normal = 0.5 * jnp.abs(nu) / jnp.sqrt(self.lam)
        # Scaled root identity from docs/theory/inverse_gaussian_sampling.md.
        inv_sqrt_x1 = half_normal + jnp.hypot(half_normal, 1.0 / sqrt_mu)
        sqrt_x1 = 1.0 / inv_sqrt_x1

        z = jax.random.uniform(key2, shape=(n,), dtype=jnp.float64)
        take_small = z <= 1.0 / (1.0 + (sqrt_x1 / sqrt_mu) ** 2)
        sqrt_x = jnp.where(take_small, sqrt_x1, self.mu) * jnp.where(take_small, 1.0, inv_sqrt_x1)
        return sqrt_x ** 2

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_natural(cls, theta: jax.Array) -> "InverseGaussian":
        theta = jnp.asarray(theta, dtype=jnp.float64)
        # λ = -2θ₂, μ = √(θ₂/θ₁) = √(-2θ₂ / (-2θ₁)) = √(λ/a)
        lam = -2.0 * theta[1]
        mu = jnp.sqrt(theta[1] / theta[0])   # both negative, ratio positive
        return cls(mu=mu, lam=lam)

    def to_gig(self, *, boundary_eps: float = 0.0):
        r"""Exact embedding into the GIG family.

        InverseGaussian(:math:`\mu`, :math:`\lambda`) is GIG with
        :math:`p = -1/2,\; a = \lambda/\mu^2,\; b = \lambda`. No boundary
        approximation: the embedding lands strictly inside GIG's domain.
        ``boundary_eps`` is accepted for API uniformity with Gamma/InvGamma
        and ignored.
        """
        del boundary_eps
        from normix.distributions.generalized_inverse_gaussian import GIG
        return GIG(
            p=jnp.full_like(self.mu, -0.5),
            a=self.lam / self.mu ** 2,
            b=self.lam,
        )

    def _divergence_lift(self):
        """Divergence gauge is GIG."""
        return self.to_gig()

    def _gig_layout_eta(self, backend: str = "jax"):
        r"""GIG-layout :math:`(E[\log X], E[1/X], E[X])` via the interior embedding.

        InverseGaussian is :math:`\mathrm{GIG}(-1/2, \lambda/\mu^2, \lambda)`
        with :math:`a,b>0`, so all three moments are finite.
        """
        eta = self.to_gig().expectation_params(backend=backend)
        return eta, jnp.zeros((), dtype=eta.dtype), jnp.zeros_like(eta)

    def _gig_layout_cov(self, backend: str = "jax") -> jax.Array:
        r"""Covariance of :math:`(\log X, 1/X, X)` from the GIG embedding."""
        return self.to_gig().fisher_information(backend=backend)

    def _divergence_eta(self):
        """Interior GIG moments (all finite)."""
        return self._gig_layout_eta()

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
    ) -> "InverseGaussian":
        r"""
        Closed-form from :math:`\eta = [E[X],\; E[1/X]] = [\mu,\; 1/\mu + 1/\lambda]`:

        :math:`\mu = \eta_1`, :math:`\lambda = 1/(\eta_2 - 1/\eta_1)`.

        Parameters
        ----------
        backend : str
            Accepted for a uniform constructor signature. The map is
            closed form and does not dispatch on it.

        Raises
        ------
        ValueError
            ``backend`` is not ``'jax'`` or ``'cpu'``.
        """
        _check_backend(backend)
        del backend
        eta = jnp.asarray(eta, dtype=jnp.float64)
        mu = eta[0]
        lam = 1.0 / (eta[1] - 1.0 / eta[0])
        mu = jnp.maximum(mu, LOG_EPS)
        lam = jnp.maximum(lam, LOG_EPS)
        return cls(mu=mu, lam=lam)
