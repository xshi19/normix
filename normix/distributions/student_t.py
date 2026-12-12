r"""Multivariate Student-:math:`t` with a single inverse-gamma scale per observation."""
from __future__ import annotations

from math import isqrt

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.scipy.special import betaln, digamma, gammaln, polygamma

from normix.distributions.generalized_hyperbolic import (
    GeneralizedHyperbolic, JointGeneralizedHyperbolic,
)
from normix.distributions.inverse_gamma import InverseGamma
from normix.distributions.normal import MultivariateNormal
from normix.distributions.normal_inverse_gamma import JointNormalInverseGamma, NormalInverseGamma
from normix.exponential_family import _check_backend
from normix.fitting.eta import StudentTEta, _moment_origin
from normix.mixtures.joint import _JointLocationScaleMixture
from normix.mixtures.marginal import _FullCovarianceMixture
from normix.utils.constants import STUDENT_T_BETALN_MIN


class JointStudentT(_JointLocationScaleMixture):
    r"""Joint law of :math:`X\mid Y\sim\mathcal N_d(\mu,Y\Sigma)` and
    :math:`Y\sim\mathrm{InvGamma}(\nu/2,\nu/2)`.

    Parameters
    ----------
    mu : jax.Array
        Location vector of shape ``(d,)``.
    L_Sigma : jax.Array
        Lower Cholesky factor of the positive definite scatter :math:`\Sigma`.
    nu : float
        Degrees of freedom :math:`\nu>0`.

    Notes
    -----
    The four blocks of :math:`t(X,Y)` have finite moments for every
    :math:`\nu>0`. The ambient log-partition allows the inverse-gamma shape
    and rate to vary independently when computing derivatives.
    """

    L_Sigma: jax.Array
    nu: jax.Array

    def __init__(self, mu: jax.Array, L_Sigma: jax.Array, nu: jax.Array):
        self.mu = jnp.asarray(mu, dtype=jnp.float64)
        self.L_Sigma = jnp.asarray(L_Sigma, dtype=jnp.float64)
        nu = jnp.asarray(nu, dtype=jnp.float64)
        if self.mu.ndim != 1 or self.L_Sigma.shape != (self.d, self.d) or nu.ndim != 0:
            raise ValueError("Expected mu of shape (d,), L_Sigma of shape (d, d) and scalar nu.")
        self.nu = eqx.error_if(nu, ~jnp.isfinite(nu) | (nu <= 0), "nu must be finite and positive.")

    def subordinator(self) -> InverseGamma:
        r"""Return the shared scale law with :math:`\alpha=\beta=\nu/2`."""
        return InverseGamma(self.nu / 2, self.nu / 2)

    @staticmethod
    def _dimension(n: int) -> int:
        """Recover the dimension from the length of a flat parameter vector."""
        d = (isqrt(4 * n - 7) - 1) // 2
        if d < 1 or n != 2 + d + d * d:
            raise ValueError("Expected 2 + d + d² entries for JointStudentT.")
        return d

    @classmethod
    def _log_partition_from_theta(cls, theta: jax.Array) -> jax.Array:
        r"""Ambient :math:`\psi=\tfrac12\log|\Sigma|+\log\Gamma(\alpha)-\alpha\log\beta`."""
        d = cls._dimension(theta.shape[0])
        L_precision = jnp.linalg.cholesky(-2 * theta[2 + d:].reshape(d, d))
        z = jax.scipy.linalg.solve_triangular(L_precision, theta[2:2 + d], lower=True)
        alpha = -theta[0] - (1 + d / 2)
        beta = -theta[1] - 0.5 * jnp.dot(z, z)
        return gammaln(alpha) - alpha * jnp.log(beta) - jnp.log(jnp.diag(L_precision)).sum()

    def log_partition(self) -> jax.Array:
        r"""Evaluate :math:`\psi` directly at :math:`\alpha=\beta=\nu/2`."""
        a = self.nu / 2
        return 0.5 * self.log_det_sigma() + gammaln(a) - a * jnp.log(a)

    def natural_params(self) -> jax.Array:
        r"""Return the natural parameters with :math:`\Lambda=\Sigma^{-1}`.

        .. math::

            \theta = \left[-1-\frac{\nu+d}{2}, -\frac{\nu+\mu^\top\Lambda\mu}{2},
            \Lambda\mu, -\tfrac12\mathrm{vec}(\Lambda)\right].
        """
        normal = MultivariateNormal(self.mu, self.L_Sigma).natural_params()
        quad = jnp.dot(self.mu, normal[:self.d])
        return jnp.concatenate([jnp.array([-1 - (self.nu + self.d) / 2,
                                          -(self.nu + quad) / 2]), normal])

    @staticmethod
    def sufficient_statistics(xy: jax.Array) -> jax.Array:
        r"""Return :math:`[\log y,1/y,x/y,\mathrm{vec}(xx^\top/y)]` for a flat observation."""
        x, y = xy[:-1], xy[-1]
        return jnp.concatenate([jnp.array([jnp.log(y), 1 / y]),
                                MultivariateNormal.sufficient_statistics(x) / y])

    def _moments(self, origin: jax.Array) -> StudentTEta:
        a = self.nu / 2
        mu = self.mu - origin
        return StudentTEta(jnp.log(a) - digamma(a), jnp.ones_like(a), mu,
                           self.sigma() + jnp.outer(mu, mu), origin=origin)

    def expectation_params(self, backend: str = "jax") -> jax.Array:
        r"""Return the four ambient blocks of :math:`E[t]` in statistic order."""
        _check_backend(backend)
        eta = self._moments(jnp.zeros_like(self.mu))
        return jnp.concatenate([jnp.array([eta.E_log_Y, eta.E_inv_Y]),
                                eta.E_X_inv_Y, eta.E_XXT_inv_Y.ravel()])

    def fisher_information(self, backend: str = "jax") -> jax.Array:
        r"""Return :math:`\mathrm{Cov}(t)` by conditioning on :math:`1/Y`."""
        _check_backend(backend)
        a = self.nu / 2
        sigma = self.sigma()
        outer = jnp.outer(self.mu, self.mu)
        direction = jnp.concatenate([jnp.array([0., 1.]), self.mu, outer.ravel()])
        log_cov = (-direction / a).at[0].set(polygamma(1, a))
        between = jnp.outer(direction, direction) / a
        between = between.at[0, :].set(log_cov).at[:, 0].set(log_cov)
        cross = self._pair_block(self.mu, sigma)
        within = jnp.block([[sigma, cross], [cross.T, self._quad_block(outer, sigma)]])
        return between.at[2:, 2:].add(within)

    def log_density_power(self, alpha: jax.Array) -> jax.Array:
        r"""Log joint density-power integral, finite for :math:`\alpha>(d+2)/(\nu+d+2)`.

        Integrating out :math:`X` first leaves an inverse-gamma kernel with
        shape :math:`\alpha\nu/2+(\alpha-1)(1+d/2)`. This removes all dependence
        on the location before evaluating the integral.
        """
        q = jnp.asarray(alpha, dtype=jnp.float64)
        valid = q > (self.d + 2) / (self.nu + self.d + 2)
        q = jnp.where(valid, q, 1.0)
        a, h = self.nu / 2, self.d / 2
        a_q = q * a + (q - 1) * (1 + h)
        constant = 0.5 * self.log_det_sigma() - self._log_base_measure_constant()
        power = ((1 - q) * (constant + (1 + h) * jnp.log(a))
                 + gammaln(a_q) - q * gammaln(a) - (a_q + h) * jnp.log(q))
        return jnp.where(valid, power, jnp.inf)

    def log_prob_joint(self, x: jax.Array, y: jax.Array) -> jax.Array:
        r"""Evaluate :math:`\log f(x\mid y)+\log f_Y(y)` for one observation."""
        z = self._standardized_residual(jnp.asarray(x, dtype=jnp.float64))
        y = jnp.asarray(y, dtype=jnp.float64)
        y_safe = jnp.where(y > 0, y, 1.0)
        normal = self._log_base_measure_constant() - 0.5 * (
            self.log_det_sigma() + self.d * jnp.log(y_safe) + jnp.dot(z, z) / y_safe)
        return jnp.where(y > 0, normal + self.subordinator().log_prob(y_safe), -jnp.inf)

    def log_prob(self, xy: jax.Array) -> jax.Array:
        r"""Evaluate the joint log-density at the flat vector :math:`(x,y)`."""
        return self.log_prob_joint(xy[:-1], xy[-1])

    def sample(self, key: jax.Array, sample_shape: tuple[int, ...] = ()) -> tuple[jax.Array, jax.Array]:
        r"""Draw :math:`(X,Y)` with shapes ``sample_shape + (d,)`` and ``sample_shape``."""
        key_y, key_z = jax.random.split(key)
        a = self.nu / 2
        log_y = jnp.log(a) - jax.random.loggamma(key_y, a, shape=sample_shape, dtype=jnp.float64)
        z = jax.random.normal(key_z, sample_shape + (self.d,), dtype=jnp.float64)
        x = self.mu + jnp.exp(0.5 * log_y)[..., None] * (z @ self.L_Sigma.T)
        return x, jnp.exp(log_y)

    def rvs(self, n: int, seed: int = 42) -> tuple[jax.Array, jax.Array]:
        """Draw paired arrays of shape ``(n, d)`` and ``(n,)``."""
        return self.sample(jax.random.key(seed), (n,))

    @classmethod
    def from_classical(cls, *, mu: jax.Array, sigma: jax.Array, nu: jax.Array) -> JointStudentT:
        r"""Construct from location, positive definite scatter and :math:`\nu>0`."""
        return cls(mu, jnp.linalg.cholesky(jnp.asarray(sigma, dtype=jnp.float64)), nu)

    @classmethod
    def from_natural(cls, theta: jax.Array) -> JointStudentT:
        r"""Recover the parameters on the subfamily :math:`\alpha=\beta`."""
        theta = jnp.asarray(theta, dtype=jnp.float64)
        normal = MultivariateNormal.from_natural(theta[2:])
        nu = -2 * theta[0] - normal.d - 2
        quad = jnp.dot(normal.mu, theta[2:2 + normal.d])
        nu = eqx.error_if(nu, ~jnp.isclose(-2 * theta[1], nu + quad),
                          "Student-t natural parameters require equal shape and rate.")
        return cls(normal.mu, normal.L_Sigma, nu)

    @classmethod
    def from_expectation(cls, eta: StudentTEta | jax.Array, **kwargs) -> JointStudentT:
        r"""Recover the joint from a ``StudentTEta`` or flat expectation vector.

        For :math:`a=\nu/2`, solve
        :math:`\log a-\psi_0(a)=E[\log Y]+E[1/Y]-1`
        using the inverse-gamma solver with unit reciprocal mean.
        """
        if not isinstance(eta, StudentTEta):
            eta = jnp.asarray(eta, dtype=jnp.float64)
            d = cls._dimension(eta.shape[0])
            eta = StudentTEta(eta[0], eta[1], eta[2:2 + d], eta[2 + d:].reshape(d, d))
        gap = jnp.asarray(eta.E_log_Y, dtype=jnp.float64) + (eta.E_inv_Y - 1)
        gap = eqx.error_if(gap, (eta.E_inv_Y <= 0) | (gap <= 0) | ~jnp.isfinite(gap),
                           "Student-t needs positive E[1/Y] and E[log Y] + E[1/Y] > 1.")
        mixer = InverseGamma.from_expectation(jnp.array([-1., gap]), **kwargs)
        mu = eta.E_X_inv_Y / eta.E_inv_Y
        sigma = eta.E_XXT_inv_Y - jnp.outer(eta.E_X_inv_Y, mu)
        return cls.from_classical(mu=mu + eta.origin, sigma=sigma, nu=2 * mixer.alpha)

    def to_joint_normal_inverse_gamma(self, *, gamma: jax.Array | None = None) -> JointNormalInverseGamma:
        r"""Embed at :math:`\alpha=\beta=\nu/2`. Nonzero ``gamma`` adds skew."""
        if gamma is None:
            gamma = jnp.zeros_like(self.mu)
        return JointNormalInverseGamma(self.mu, gamma, self.L_Sigma, self.nu / 2, self.nu / 2)

    def to_joint_generalized_hyperbolic(self, *, boundary_eps: float = 0.0) -> JointGeneralizedHyperbolic:
        r"""Embed at :math:`(p,a,b)=(-\nu/2,0,\nu)` by default."""
        return self.to_joint_normal_inverse_gamma().to_joint_generalized_hyperbolic(
            boundary_eps=boundary_eps)

    def conditional_expectations(self, x: jax.Array) -> dict[str, jax.Array]:
        raise NotImplementedError("StudentT fitting is not yet supported.")

    def _divergence_eta(self, backend: str = "jax") -> tuple[jax.Array, jax.Array, jax.Array]:
        r"""Use the GH statistic layout with :math:`E[Y]` split off for KL."""
        return self.to_joint_normal_inverse_gamma()._divergence_eta(backend=backend)


class StudentT(_FullCovarianceMixture[JointStudentT]):
    r"""Multivariate Student-:math:`t` distribution with scatter :math:`\Sigma`.

    Each observation has one shared scale :math:`Y`. The covariance is
    :math:`\nu\Sigma/(\nu-2)` for :math:`\nu>2`. Divergences use the
    joint laws and bound the marginal divergences from above.
    """

    @classmethod
    def from_classical(cls, *, mu: jax.Array, sigma: jax.Array, nu: jax.Array) -> StudentT:
        r"""Construct a multivariate Student-:math:`t` distribution.

        Parameters
        ----------
        mu : jax.Array
            Location of shape ``(d,)``.
        sigma : jax.Array
            Positive definite scatter of shape ``(d, d)``.
        nu : float
            Degrees of freedom :math:`\nu>0`.
        """
        return cls(JointStudentT.from_classical(mu=mu, sigma=sigma, nu=nu))

    @classmethod
    def _subordinator_keys(cls) -> tuple[str, ...]:
        return ("nu",)

    @property
    def nu(self) -> jax.Array:
        r"""Degrees of freedom :math:`\nu`."""
        return self._joint.nu

    def _log_normalizer(self) -> jax.Array:
        r"""Negative log-density at :math:`\mu`."""
        a, half_d = self.nu / 2, self.d / 2
        log_ratio = jax.lax.cond(
            a < STUDENT_T_BETALN_MIN,
            lambda: gammaln(a) - gammaln(a + half_d),
            lambda: betaln(a, half_d) - gammaln(half_d),
        )
        return 0.5 * self.log_det_sigma() + half_d * (jnp.log(self.nu) + jnp.log(jnp.pi)) + log_ratio

    def log_prob(self, x: jax.Array) -> jax.Array:
        r"""Evaluate the log-density at one observation :math:`x\in\mathbb R^d`.

        .. math::

            \log f(x) = \log\frac{\Gamma((\nu+d)/2)}{\Gamma(\nu/2)}
            -\tfrac d2\log(\pi\nu)-\tfrac12\log|\Sigma|
            -\tfrac{\nu+d}{2}\log(1+\|L_\Sigma^{-1}(x-\mu)\|^2/\nu).
        """
        z = self._joint._standardized_residual(jnp.asarray(x, dtype=jnp.float64))
        return (-self._log_normalizer()
                - 0.5 * (self.nu + self.d) * jnp.log1p(jnp.dot(z, z) / self.nu))

    def sample(self, key: jax.Array, sample_shape: tuple[int, ...] = ()) -> jax.Array:
        """Draw observations of shape ``sample_shape + (d,)`` using a PRNG key."""
        x, _ = self._joint.sample(key, sample_shape)
        return x

    def mean(self) -> jax.Array:
        r"""Return :math:`\mu` for :math:`\nu>1` and :math:`+\infty` otherwise."""
        return jnp.where(self.nu > 1, self.mu, jnp.inf)

    def cov(self) -> jax.Array:
        r"""Return :math:`\nu\Sigma/(\nu-2)` for :math:`\nu>2` and :math:`+\infty` otherwise."""
        exists = self.nu > 2
        scale = self.nu / jnp.where(exists, self.nu - 2, 1.0)
        return jnp.where(exists, scale * self.sigma(), jnp.inf)

    def skewness(self) -> jax.Array:
        r"""Component skewness is zero for :math:`\nu>3` and :math:`+\infty` otherwise."""
        return jnp.where(self.nu > 3, jnp.zeros_like(self.mu), jnp.inf)

    def kurtosis(self) -> jax.Array:
        r"""Component excess kurtosis is :math:`6/(\nu-4)` for :math:`\nu>4` and :math:`+\infty` otherwise."""
        exists = self.nu > 4
        excess = 6 / jnp.where(exists, self.nu - 4, 1.0)
        return jnp.full_like(self.mu, jnp.where(exists, excess, jnp.inf))

    def project(self, w: jax.Array) -> StudentT:
        r"""Return the one-dimensional law of :math:`w^\top X` with scatter :math:`w^\top\Sigma w`."""
        w = jnp.asarray(w, dtype=jnp.float64)
        location = jnp.atleast_1d(w @ self.mu)
        scale = jnp.atleast_2d(jnp.linalg.norm(w @ self.L_Sigma))
        return StudentT(JointStudentT(location, scale, self.nu))

    def to_normal_inverse_gamma(self, *, gamma: jax.Array | None = None) -> NormalInverseGamma:
        r"""Convert with :math:`\alpha=\beta=\nu/2` and optional skew vector ``gamma``."""
        return NormalInverseGamma(self._joint.to_joint_normal_inverse_gamma(gamma=gamma))

    def to_generalized_hyperbolic(self, *, boundary_eps: float = 0.0) -> GeneralizedHyperbolic:
        r"""Convert to GH, exactly on the :math:`a=0` boundary by default."""
        return GeneralizedHyperbolic(
            self._joint.to_joint_generalized_hyperbolic(boundary_eps=boundary_eps))

    def compute_eta_from_model(self) -> StudentTEta:
        """Return the four moments, centered when the location would obscure the scatter."""
        return self._joint._moments(_moment_origin(self.mu, jnp.ones_like(self.nu)))

    def em_convergence_params(self) -> tuple[jax.Array, jax.Array]:
        """Return the normal parameters without the subordinator."""
        return self.mu, self.L_Sigma

    def fit(self, X: jax.Array, **kwargs) -> StudentT:
        raise NotImplementedError("StudentT fitting is not yet supported.")

    def e_step(self, X: jax.Array, *, backend: str = "jax",
               sample_weight: jax.Array | None = None) -> None:
        raise NotImplementedError("StudentT fitting is not yet supported.")

    def m_step(self, eta: StudentTEta, **kwargs) -> StudentT:
        raise NotImplementedError("StudentT fitting is not yet supported.")

    def m_step_normal(self, eta: StudentTEta) -> StudentT:
        raise NotImplementedError("StudentT fitting is not yet supported.")

    def m_step_subordinator(self, eta: StudentTEta, **kwargs) -> StudentT:
        raise NotImplementedError("StudentT fitting is not yet supported.")
