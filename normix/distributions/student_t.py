r"""Multivariate Student-:math:`t` with a single inverse-gamma scale per observation."""
from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import betaln, digamma, gammaln, polygamma

from normix.distributions.generalized_hyperbolic import (
    GeneralizedHyperbolic, JointGeneralizedHyperbolic,
)
from normix.distributions.inverse_gamma import InverseGamma
from normix.distributions.normal import MultivariateNormal
from normix.distributions.normal_inverse_gamma import JointNormalInverseGamma, NormalInverseGamma
from normix.exponential_family import _check_backend, _normalize_sample_weight, _weighted_mean
from normix.fitting.eta import EStepResult, StudentTEta, _moment_origin
from normix.fitting.solvers import _require_solved_theta
from normix.mixtures.joint import _JointLocationScaleMixture
from normix.mixtures.marginal import _FullCovarianceMixture, _UnivariateMixtureMixin
from normix.utils.constants import (
    SIGMA_INIT_REG, SIGMA_REG, STUDENT_T_BETALN_MIN, STUDENT_T_BETA_PAIRS,
    STUDENT_T_ASINH_LOG_MIN, STUDENT_T_DIGAMMA_MIN, STUDENT_T_NU_BOUNDS, STUDENT_T_PPF_STEPS,
)

if TYPE_CHECKING:
    from normix.fitting.em import EMResult


def _digamma_gap(t: jax.Array) -> jax.Array:
    r"""Evaluate :math:`\log t-\psi(t)` without cancellation at large shape."""
    large = t >= STUDENT_T_DIGAMMA_MIN
    r = 1 / jnp.where(large, t, 1.0)
    series = r / 2 + r**2 * (1 / 12 + r**2 * (-1 / 120 + r**2 / 252))
    return jnp.where(large, series, jnp.log(t) - digamma(t))


def _reciprocal_gap(u: jax.Array, log_u: jax.Array) -> jax.Array:
    r"""Evaluate :math:`u-1-\log u`, including the quadratic minimum at one."""
    v = u - 1
    small = jnp.abs(v) < jnp.finfo(u.dtype).eps**0.25
    z = jnp.where(small, v, 0.)
    series = z**2 * (0.5 + z * (-1 / 3 + z / 4))
    return jnp.where(small, series, v - log_u)


def _log_distance(z: jax.Array, nu: jax.Array) -> jax.Array:
    r"""Evaluate :math:`\log(1+\|z\|^2/\nu)` without squaring large coordinates."""
    radius = jnp.max(jnp.abs(z))
    large = radius > jnp.sqrt(nu)
    scale = jax.lax.stop_gradient(jnp.where(large, radius, 1.))
    scaled = z / scale
    q = jnp.dot(scaled, scaled)
    tail = 2 * jnp.log(scale) + jnp.log(q + nu / scale / scale) - jnp.log(nu)
    return jnp.where(large, tail, jnp.log1p(q / nu))


def _check_nu_bounds(bounds: tuple[float, float]) -> None:
    if np.shape(bounds) != (2,) or not 0 < bounds[0] < bounds[1] < math.inf:
        raise ValueError("nu_bounds must be finite, positive and strictly increasing.")


def _check_nu_method(method: str) -> None:
    if method != "newton":
        raise ValueError("Student-t supports only m_step_method='newton'.")


def _check_symmetric(matrix: jax.Array, name: str = "sigma") -> None:
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{name} must be a square matrix of shape (d, d).")
    if not isinstance(matrix, jax.core.Tracer):
        matrix = np.asarray(matrix)
        if not np.isfinite(matrix).all() or not np.array_equal(matrix, matrix.T):
            raise ValueError(f"{name} must be finite and symmetric.")


@jax.jit
def _solve_nu(target, lo, hi, maxiter, tol):
    r"""Solve the decreasing score in :math:`t=\nu/2` and return the constrained residual."""
    lo, hi = lo / 2, hi / 2

    def score(t):
        return _digamma_gap(t) - target

    lower, upper = score(lo) <= 0, score(hi) >= 0
    active = lower | upper
    initial = jnp.clip(0.5 / jnp.where(target > 0, target, 1.), lo, hi)

    def solve(f, t):
        def cond(state):
            i, _, _, _, residual = state
            return (~active) & (i < maxiter) & (jnp.abs(residual) > tol * target)

        def step(state):
            i, left, right, t, residual = state
            left = jnp.where(residual > 0, t, left)
            right = jnp.where(residual > 0, right, t)
            newton = t - residual / jax.grad(_digamma_gap)(t)
            t = jnp.where((left < newton) & (newton < right), newton, (left + right) / 2)
            return i + 1, left, right, t, f(t)

        return jax.lax.while_loop(cond, step, (0, lo, hi, t, f(t)))[3]

    root = jax.lax.custom_root(score, initial, solve, lambda g, y: y / g(jnp.ones_like(y)))
    t = jnp.where(lower, lo, jnp.where(upper, hi, root))
    residual = jnp.where(active, 0., jnp.abs(score(t)))
    solved = (target >= 0) & jnp.isfinite(target) & (residual <= tol * target)
    return 2 * t, residual, solved


def _nu_from_eta(eta: StudentTEta, *, nu_bounds, backend, maxiter, tol) -> jax.Array:
    r"""Bracket the free root using :math:`1/(2t)<\log t-\psi(t)<1/t` or use explicit bounds."""
    target = jnp.asarray(eta.E_log_Y, dtype=jnp.float64) + (eta.E_inv_Y - 1)
    if nu_bounds is None:
        target = eqx.error_if(target, (target <= 0) | ~jnp.isfinite(target),
                              "An unbounded Student-t inversion needs a positive finite score target.")
        lo, hi = 1 / target, 2 / target
    else:
        _check_nu_bounds(nu_bounds)
        lo, hi = nu_bounds
    args = (target, lo, hi, maxiter, tol)
    if backend == "cpu":
        args = jax.device_put(args, jax.devices("cpu")[0])
    nu, residual, solved = _solve_nu(*args)
    if backend == "cpu" and not isinstance(target, jax.core.Tracer):
        nu, solved = jax.device_put((nu, solved), target.sharding)
    return _require_solved_theta(nu, solved & (eta.E_inv_Y > 0), grad_norm=residual)


def _normal_params(eta: StudentTEta) -> tuple[jax.Array, jax.Array]:
    r"""Solve the normal equations with zero skew and restore the origin."""
    valid = eta.E_inv_Y > 0
    for leaf in jax.tree.leaves(eta):
        valid &= jnp.all(jnp.isfinite(leaf))
    message = "Student-t requires finite moments and positive E[1/Y]."
    if isinstance(valid, jax.core.Tracer):
        eta = eqx.error_if(eta, ~valid, message)
    elif not bool(valid):
        raise ValueError(message)
    offset = eta.E_X_inv_Y / eta.E_inv_Y
    sigma = eta.E_XXT_inv_Y - jnp.outer(eta.E_X_inv_Y, offset)
    return eta.origin + offset, (sigma + sigma.T) / 2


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
        self.nu = self._validate(jnp.asarray(nu, dtype=jnp.float64))

    def _validate(self, nu: jax.Array) -> jax.Array:
        if (self.mu.ndim != 1 or not self.mu.size or self.L_Sigma.shape != (self.d, self.d)
                or nu.ndim != 0):
            raise ValueError("Expected mu of shape (d,), L_Sigma of shape (d, d) and scalar nu.")
        message = "nu must be finite and positive."
        if isinstance(nu, jax.core.Tracer):
            nu = eqx.error_if(nu, ~jnp.isfinite(nu) | (nu <= 0), message)
        elif not 0 < float(nu) < math.inf:
            raise ValueError(message)
        if not isinstance(self.mu, jax.core.Tracer) and not np.isfinite(np.asarray(self.mu)).all():
            raise ValueError("mu must be finite.")
        if not isinstance(self.L_Sigma, jax.core.Tracer):
            L = np.asarray(self.L_Sigma)
            if not np.isfinite(L).all() or np.any(np.diag(L) <= 0) or np.any(np.triu(L, 1)):
                raise ValueError("sigma must be positive definite with a finite lower triangular "
                                 "L_Sigma and positive diagonal.")
        return nu

    def _standardized_residual(self, x: jax.Array) -> jax.Array:
        if x.shape != self.mu.shape:
            raise ValueError(f"Expected one observation of shape ({self.d},), got {x.shape}. "
                             "Use jax.vmap for a batch.")
        return super()._standardized_residual(x)

    def subordinator(self) -> InverseGamma:
        r"""Return the shared scale law with :math:`\alpha=\beta=\nu/2`."""
        return InverseGamma(self.nu / 2, self.nu / 2)

    @staticmethod
    def _dimension(n: int) -> int:
        """Recover the dimension from the length of a flat parameter vector."""
        d = (math.isqrt(4 * n - 7) - 1) // 2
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

    def _moments(self, origin: jax.Array, sigma: jax.Array) -> StudentTEta:
        a = self.nu / 2
        mu = self.mu - origin
        return StudentTEta(_digamma_gap(a), jnp.ones_like(a), mu,
                           sigma + jnp.outer(mu, mu), origin=origin)

    def expectation_params(self, backend: str = "jax") -> jax.Array:
        r"""Return the four ambient blocks of :math:`E[t]` in statistic order."""
        _check_backend(backend)
        eta = self._moments(jnp.zeros_like(self.mu), self.sigma())
        return eta._joint_vector()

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
        if y.ndim:
            raise ValueError("Expected a scalar y.")
        y_safe = jnp.where(y > 0, y, 1.0)
        z = z / jnp.sqrt(y_safe)
        normal = self._log_base_measure_constant() - 0.5 * (
            self.log_det_sigma() + self.d * jnp.log(y_safe) + jnp.dot(z, z))
        return jnp.where(y > 0, normal + self.subordinator().log_prob(y_safe), -jnp.inf)

    def log_prob(self, xy: jax.Array) -> jax.Array:
        r"""Evaluate the joint log-density at the flat vector :math:`(x,y)`."""
        xy = jnp.asarray(xy, dtype=jnp.float64)
        if xy.shape != (self.d + 1,):
            raise ValueError(f"Expected a joint observation of shape ({self.d + 1},).")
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
        sigma = jnp.asarray(sigma, dtype=jnp.float64)
        _check_symmetric(sigma)
        return cls(mu, jnp.linalg.cholesky(sigma), nu)

    @classmethod
    def from_natural(cls, theta: jax.Array) -> JointStudentT:
        r"""Recover the parameters on the subfamily :math:`\alpha=\beta`."""
        theta = jnp.asarray(theta, dtype=jnp.float64)
        if theta.ndim != 1:
            raise ValueError("Expected theta of shape (2 + d + d²,).")
        d = cls._dimension(theta.size)
        _check_symmetric(theta[2 + d:].reshape(d, d), "Precision block")
        normal = MultivariateNormal.from_natural(theta[2:])
        nu = -2 * theta[0] - normal.d - 2
        quad = jnp.dot(normal.mu, theta[2:2 + normal.d])
        tied = jnp.isclose(-2 * theta[1], nu + quad)
        message = "Student-t natural parameters require equal shape and rate."
        if isinstance(tied, jax.core.Tracer):
            nu = eqx.error_if(nu, ~tied, message)
        elif not bool(tied):
            raise ValueError(message)
        return cls(normal.mu, normal.L_Sigma, nu)

    @classmethod
    def from_expectation(
        cls, eta: StudentTEta | jax.Array, *, nu_bounds: tuple[float, float] | None = None,
        backend: str = "jax", maxiter: int = 64, tol: float = 1e-12, **kwargs,
    ) -> JointStudentT:
        r"""Recover the joint from a ``StudentTEta`` or flat expectation vector.

        For :math:`a=\nu/2`, solve
        :math:`\log a-\psi_0(a)=E[\log Y]+E[1/Y]-1`
        on the positive line or within the supplied bounds on :math:`\nu`.
        """
        _check_backend(backend)
        if not isinstance(eta, StudentTEta):
            eta = jnp.asarray(eta, dtype=jnp.float64)
            if eta.ndim != 1:
                raise ValueError("Expected eta of shape (2 + d + d²,).")
            d = cls._dimension(eta.shape[0])
            eta = StudentTEta(eta[0], eta[1], eta[2:2 + d], eta[2 + d:].reshape(d, d))
        d = jnp.size(eta.E_X_inv_Y)
        if (jnp.shape(eta.E_log_Y) or jnp.shape(eta.E_inv_Y) or jnp.shape(eta.E_X_inv_Y) != (d,)
                or jnp.shape(eta.E_XXT_inv_Y) != (d, d)):
            raise ValueError("Expected Student-t moment shapes (), (), (d,) and (d, d).")
        _check_symmetric(jnp.asarray(eta.E_XXT_inv_Y), "Second moment")
        mu, sigma = _normal_params(eta)
        nu = _nu_from_eta(eta, nu_bounds=nu_bounds, backend=backend, maxiter=maxiter, tol=tol)
        return cls.from_classical(mu=mu, sigma=sigma, nu=nu)

    def to_joint_normal_inverse_gamma(self, *, gamma: jax.Array | None = None) -> JointNormalInverseGamma:
        r"""Embed at :math:`\alpha=\beta=\nu/2`. Nonzero ``gamma`` adds skew."""
        if gamma is None:
            gamma = jnp.zeros_like(self.mu)
        return JointNormalInverseGamma(self.mu, gamma, self.L_Sigma, self.nu / 2, self.nu / 2)

    def to_joint_generalized_hyperbolic(self, *, boundary_eps: float = 0.0) -> JointGeneralizedHyperbolic:
        r"""Embed at :math:`(p,a,b)=(-\nu/2,0,\nu)` by default."""
        return self.to_joint_normal_inverse_gamma().to_joint_generalized_hyperbolic(
            boundary_eps=boundary_eps)

    def _posterior(self, x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        r"""Return the residual, log distance and log posterior reciprocal mean."""
        z = self._standardized_residual(jnp.asarray(x, dtype=jnp.float64))
        distance = _log_distance(z, self.nu)
        return z, distance, jnp.log1p(self.d / self.nu) - distance

    def conditional_expectations(self, x: jax.Array) -> dict[str, jax.Array]:
        r"""Return the two conditional moments used by the symmetric M-step.

        For :math:`q=\|L_\Sigma^{-1}(x-\mu)\|^2` the posterior is inverse gamma
        with shape :math:`h=(\nu+d)/2` and rate :math:`b=(\nu+q)/2`.
        The reciprocal mean :math:`h/b` and log mean :math:`\log b-\psi(h)`
        exist for every :math:`\nu>0`.
        """
        z, _, log_u = self._posterior(x)
        h = (self.nu + self.d) / 2
        return {"E_inv_Y": jnp.exp(log_u), "E_log_Y": _digamma_gap(h) - log_u,
                "delta2": jnp.dot(z, z)}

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

    def replace(self, **updates) -> StudentT:
        """Replace parameters of this Student-t law, preserving the dimension."""
        if "sigma" in updates:
            _check_symmetric(jnp.asarray(updates["sigma"], dtype=jnp.float64))
        updated = super().replace(**updates)
        nu = updated.joint._validate(updated.nu)
        if updated.d != self.d:
            raise ValueError(f"Expected mu and sigma for dimension {self.d}.")
        return updated._replace_fields(nu=nu) if isinstance(nu, jax.core.Tracer) else updated

    def _log_beta(self) -> jax.Array:
        r"""Return :math:`\log B(\nu/2,d/2)` for the density and scalar tails."""
        a, b = self.nu / 2, self.d / 2
        small = a < STUDENT_T_BETALN_MIN
        shape = jnp.where(small, a, 1.)
        return jnp.where(small, gammaln(shape) - gammaln(shape + b) + gammaln(b), betaln(a, b))

    def _log_normalizer(self) -> jax.Array:
        r"""Negative log-density at :math:`\mu`."""
        b = self.d / 2
        return (0.5 * self.log_det_sigma() + b * (jnp.log(self.nu) + jnp.log(jnp.pi))
                + self._log_beta() - gammaln(b))

    def log_prob(self, x: jax.Array) -> jax.Array:
        r"""Evaluate the log-density at one observation :math:`x\in\mathbb R^d`.

        .. math::

            \log f(x) = \log\frac{\Gamma((\nu+d)/2)}{\Gamma(\nu/2)}
            -\tfrac d2\log(\pi\nu)-\tfrac12\log|\Sigma|
            -\tfrac{\nu+d}{2}\log(1+\|L_\Sigma^{-1}(x-\mu)\|^2/\nu).
        """
        x = jnp.asarray(x, dtype=jnp.float64)
        infinite = jnp.any(jnp.isinf(x))
        z = self._joint._standardized_residual(jnp.where(infinite, 0., x))
        value = self._log_prob_from_distance(_log_distance(z, self.nu))
        return jnp.where(infinite, -jnp.inf, value)

    def _log_prob_from_distance(self, log_distance: jax.Array) -> jax.Array:
        return -self._log_normalizer() - (self.nu + self.d) / 2 * log_distance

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

    def project(self, w: jax.Array) -> UnivariateStudentT:
        r"""Return the one-dimensional law of :math:`w^\top X` with scatter :math:`w^\top\Sigma w`."""
        w = jnp.asarray(w, dtype=jnp.float64)
        if w.shape != self.mu.shape:
            raise ValueError(f"Expected portfolio weights of shape ({self.d},).")
        if not isinstance(w, jax.core.Tracer):
            weights = np.asarray(w)
            if not np.isfinite(weights).all() or not weights.any():
                raise ValueError("Portfolio weights must be finite and not all zero.")
        return self._projected(w @ self.mu, jnp.linalg.norm(w @ self.L_Sigma))

    def _projected(self, mu: jax.Array, scale: jax.Array) -> UnivariateStudentT:
        """Build the scalar law from the reduced portfolio coordinates."""
        return UnivariateStudentT(JointStudentT(jnp.atleast_1d(mu), jnp.atleast_2d(scale), self.nu))

    def to_normal_inverse_gamma(self, *, gamma: jax.Array | None = None) -> NormalInverseGamma:
        r"""Convert with :math:`\alpha=\beta=\nu/2` and optional skew vector ``gamma``."""
        return NormalInverseGamma(self._joint.to_joint_normal_inverse_gamma(gamma=gamma))

    def to_generalized_hyperbolic(self, *, boundary_eps: float = 0.0) -> GeneralizedHyperbolic:
        r"""Convert to GH, exactly on the :math:`a=0` boundary by default."""
        return GeneralizedHyperbolic(
            self._joint.to_joint_generalized_hyperbolic(boundary_eps=boundary_eps))

    def compute_eta_from_model(self) -> StudentTEta:
        """Return the four moments, centered when the location would obscure the scatter."""
        return self._prior_eta(self.sigma())

    def _prior_eta(self, sigma, *, em_reference=False, group_cross=True) -> StudentTEta:
        origin = _moment_origin(self.mu, jnp.ones_like(self.nu))
        return self._joint._moments(origin, sigma)

    def em_convergence_params(self) -> tuple[jax.Array, jax.Array]:
        """Return the normal parameters without the subordinator."""
        return self.mu, self.L_Sigma

    @classmethod
    def default_init(
        cls, X: jax.Array, *, nu: float = 8.0, sample_weight: jax.Array | None = None,
    ) -> StudentT:
        r"""Initialize from the sample mean and regularized population covariance.

        For :math:`\nu>2`, convert the empirical covariance to scatter.
        Otherwise use the empirical covariance as an initial scatter.
        """
        X = _observations(X)
        n, d = X.shape
        weights = _normalize_sample_weight(sample_weight, n)
        mu = _weighted_mean(X, weights)
        centered = X - mu
        if weights is not None:
            centered = jnp.where(weights[:, None] > 0, centered, 0.)
        cov = (centered.T @ centered / n if weights is None else
               centered.T @ (weights[:, None] * centered))
        nu = jnp.asarray(nu, dtype=jnp.float64)
        scale = jnp.where(nu > 2, (nu - 2) / nu, 1.)
        sigma = scale * ((cov + cov.T) / 2) + SIGMA_INIT_REG * jnp.eye(d)
        return cls.from_classical(mu=mu, sigma=sigma, nu=nu)

    @classmethod
    def from_expectation(cls, eta: StudentTEta, **kwargs) -> StudentT:
        """Construct from the four expectation blocks of the joint law."""
        return cls(JointStudentT.from_expectation(eta, **kwargs))

    def e_step(
        self, X: jax.Array, backend: str = "jax", *, sample_weight: jax.Array | None = None,
    ) -> EStepResult:
        r"""Aggregate the posterior moments and mean observed log-likelihood.

        Both backends use the analytical inverse-gamma posterior. With
        :math:`h=(\nu+d)/2` and :math:`u_i=E[1/Y_i\mid x_i]`, accumulate
        :math:`\log h-\psi(h)+\sum_i w_i(u_i-1-\log u_i)` for the mixer score.
        When the mean reciprocal exceeds two, average the log moments
        directly to avoid subtracting two large quantities.
        """
        _check_backend(backend)
        X = _observations(X)
        if X.shape[1] != self.d:
            raise ValueError(f"Expected observations with {self.d} coordinates.")
        weights = _normalize_sample_weight(sample_weight, X.shape[0])
        if weights is not None:
            X = jnp.where(weights[:, None] > 0, X, self.mu)
        _, distance, log_u = jax.vmap(self.joint._posterior)(X)
        u = jnp.exp(log_u)
        inv = _weighted_mean(u, weights)
        h = (self.nu + self.d) / 2
        gap = _digamma_gap(h)
        target = gap + _weighted_mean(_reciprocal_gap(u, log_u), weights)
        log_y = jnp.where(inv > 2, gap - _weighted_mean(log_u, weights), target - (inv - 1))
        origin = _moment_origin(self.mu, inv)
        centered = X - origin
        root = jnp.exp(log_u / 2)[:, None]
        scaled = root * centered
        weighted = scaled / X.shape[0] if weights is None else weights[:, None] * scaled
        second = scaled.T @ weighted
        eta = StudentTEta(
            E_log_Y=log_y, E_inv_Y=inv,
            E_X_inv_Y=(root * weighted).sum(axis=0), E_XXT_inv_Y=(second + second.T) / 2,
            origin=origin,
        )
        log_lik = _weighted_mean(self._log_prob_from_distance(distance), weights)
        return EStepResult(eta=eta, log_lik=log_lik)

    def m_step_normal(self, eta: StudentTEta) -> StudentT:
        r"""Update location and scatter at fixed :math:`\nu`.

        With moments about :math:`o`, the new location is
        :math:`o+s_5/s_1` and scatter is :math:`s_6-s_5s_5^\top/s_1`.
        Retry the Cholesky factorization with a diagonal ridge if singular.
        """
        mu, sigma = _normal_params(eta)
        L = jnp.linalg.cholesky(sigma)
        L = jax.lax.cond(jnp.all(jnp.isfinite(L)), lambda: L,
                         lambda: jnp.linalg.cholesky(sigma + SIGMA_REG * jnp.eye(self.d)))
        return self._replace_fields(mu=mu, L_Sigma=L)

    def m_step_subordinator(
        self, eta: StudentTEta, *, fit_nu: bool = True,
        nu_bounds: tuple[float, float] = STUDENT_T_NU_BOUNDS,
        backend: str = "jax", method: str = "newton", maxiter: int = 64, tol: float = 1e-12,
    ) -> StudentT:
        r"""Maximize the expected inverse-gamma log-density over :math:`\nu`.

        The shape and rate remain equal. A bracketed Newton step solves
        :math:`\log t-\psi(t)=E[\log Y]+E[1/Y]-1` for :math:`t=\nu/2`.
        The maximizer can equal either endpoint.
        The scalar solve accepts only ``method="newton"``.
        """
        _check_backend(backend)
        _check_nu_method(method)
        if not fit_nu:
            return self
        nu = _nu_from_eta(eta, nu_bounds=nu_bounds, backend=backend, maxiter=maxiter, tol=tol)
        return self._replace_fields(nu=nu)

    def m_step(self, eta: StudentTEta, **kwargs) -> StudentT:
        """Maximize both conditional objectives using one E-step."""
        return self.m_step_normal(eta).m_step_subordinator(eta, **kwargs)

    @classmethod
    def _fit_defaults(cls) -> dict:
        return {"m_step_backend": "jax"}

    def fit(
        self, X: jax.Array, *, sample_weight: jax.Array | None = None,
        fit_nu: bool = True, nu_bounds: tuple[float, float] = STUDENT_T_NU_BOUNDS,
        **fitter_kwargs,
    ) -> EMResult:
        r"""Fit by expectation conditional maximization starting from this model.

        Parameters
        ----------
        X : jax.Array
            Observations of shape ``(n, d)`` or ``(n,)`` for one dimension.
        sample_weight : jax.Array, optional
            Nonnegative weights of shape ``(n,)`` with positive sum.
        fit_nu : bool
            If false, retain the initial :math:`\nu>0` throughout.
        nu_bounds : tuple of float
            Inclusive bounds for estimated :math:`\nu`. Project the initial
            value into this interval before the first E-step.
        **fitter_kwargs
            Additional options for :class:`~normix.fitting.em.BatchEMFitter`.
            Student-t requires ``regularization="none"`` and ``m_step_method="newton"``.
            Use ``m_step_kwargs`` only for the inner solver's ``maxiter`` and ``tol``.

        Returns
        -------
        EMResult
            Fitted model and convergence diagnostics.
        """
        if fitter_kwargs.get("regularization", "none") != "none":
            raise ValueError("Student-t has a fixed mixing scale and requires regularization='none'.")
        _check_nu_method(fitter_kwargs.get("m_step_method", "newton"))
        unknown = fitter_kwargs.keys() - {
            "algorithm", "max_iter", "tol", "verbose", "regularization", "track_ll",
            "e_step_backend", "m_step_backend", "m_step_method", "eta_update", "m_step_kwargs",
        }
        if unknown:
            raise ValueError(f"Unsupported Student-t fit options {sorted(unknown)}.")
        solver = fitter_kwargs.pop("m_step_kwargs", None)
        if solver is None:
            solver = {}
        if not isinstance(solver, dict):
            raise ValueError("m_step_kwargs must be a dictionary.")
        unsupported = solver.keys() - {"maxiter", "tol"}
        if unsupported:
            raise ValueError(f"Unsupported m_step_kwargs {sorted(unsupported)}. "
                             "Pass fit_nu and nu_bounds directly to StudentT.fit.")
        options = {"fit_nu": fit_nu, "nu_bounds": nu_bounds, **solver}
        return super().fit(X, sample_weight=sample_weight, m_step_kwargs=options, **fitter_kwargs)

    def _prepare_fit(self, X, weights, options, *, scatter_prior):
        estimate = options.get("fit_nu", True)
        bounds = options.get("nu_bounds", STUDENT_T_NU_BOUNDS)
        if estimate:
            _check_nu_bounds(bounds)
        nu = bounds[0] if estimate else self.nu
        if _observations(X).shape[1] != self.d:
            raise ValueError(f"Expected observations with {self.d} coordinates.")
        if not scatter_prior and not any(isinstance(x, jax.core.Tracer) for x in (X, weights, nu)):
            _, groups = np.unique(np.asarray(X), axis=0, return_inverse=True)
            mass = np.bincount(groups.ravel(), weights=None if weights is None else np.asarray(weights))
            rho = mass.max() / mass.sum()
            threshold = float(nu) / (float(nu) + self.d)
            if rho > threshold:
                warnings.warn(
                    f"Identical observations carry weight fraction rho={rho:.6g} > "
                    f"nu/(nu+d)={threshold:.6g}. The Student-t likelihood is unbounded "
                    "as scatter collapses. Consider positive scatter shrinkage.",
                    UserWarning, stacklevel=3,
                )
        return self._replace_fields(nu=jnp.clip(self.nu, *bounds)) if estimate else self

    def _active_nu_bound(self, options: dict) -> str | None:
        if options.get("fit_nu", True) and not isinstance(self.nu, jax.core.Tracer):
            lo, hi = options.get("nu_bounds", STUDENT_T_NU_BOUNDS)
            if float(self.nu) == lo:
                return "lower"
            if float(self.nu) == hi:
                return "upper"
        return None


def _observations(X: jax.Array) -> jax.Array:
    X = jnp.asarray(X, dtype=jnp.float64)
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2 or not X.size:
        raise ValueError("Expected a nonempty sample of shape (n, d).")
    return X


def _beta_fraction(a, b, x, complement):
    r"""Denominator of the incomplete beta fraction (DLMF 8.17.23).

    Evaluate backward in pairs for shape derivatives. Carry the correction
    to one so the odd terms near :math:`-1` retain precision as :math:`x\to1`.
    """
    def pair(i, correction):
        m = STUDENT_T_BETA_PAIRS - i
        k = a + 2 * m
        odd = complement + x * (a * (2*m + 1 - b) + m * (3*m + 2 - b)) / (k * (k + 1))
        even = m * (b - m) * x / ((k - 1) * k)
        return even * (1 + correction) / (odd + correction)

    tail = jax.lax.fori_loop(0, STUDENT_T_BETA_PAIRS, pair, jnp.zeros_like(x))
    return (complement + x * (1 - b) / (a + 1) + tail) / (1 + tail)


def _log_cosh(s):
    r"""Evaluate :math:`\log\cosh s` for :math:`s\ge 0` without overflow or cancellation."""
    small = s < 1.
    near = jnp.log1p(2 * jnp.sinh(jnp.where(small, s, 0.) / 2)**2)
    far = jnp.where(small, 1., s)
    return jnp.where(small, near, far - jnp.log(2.) + jnp.log1p(jnp.exp(-2 * far)))


def _arcsinh_ratio(z, nu):
    r"""Evaluate :math:`\operatorname{arcsinh}(z/\sqrt\nu)` for :math:`z\ge 0`, using the logarithmic form when the ratio overflows."""
    log_ratio = jnp.log(jnp.where(z == 0, 1., z)) - 0.5 * jnp.log(nu)
    large = jax.lax.stop_gradient((z > 0) & (log_ratio > math.log(STUDENT_T_ASINH_LOG_MIN)))
    direct = jnp.arcsinh(jnp.where(large, 0., z) / jnp.sqrt(nu))
    return jnp.where(large, jnp.log(2.) + log_ratio, direct)


def _scaled_sinh(s, nu):
    r"""Evaluate :math:`\sqrt\nu\sinh s` for :math:`s\ge 0` and overflow only when the result does."""
    small = s < 1.
    near = jnp.sinh(jnp.where(small, s, 0.))
    far = jnp.where(small, 1., s)
    log_far = far - jnp.log(2.) + jnp.log1p(-jnp.exp(-2 * far))
    return jnp.sqrt(nu) * jnp.where(small, near, jnp.exp(log_far))


def _student_tail(s, nu, log_beta):
    r"""Return :math:`P(T>\sqrt{\nu}\sinh s)` for :math:`s\ge 0` and standard Student :math:`T`."""
    log_cosh = _log_cosh(s)
    y = jnp.tanh(s)
    body = y**2 < 3 / (nu + 5)
    a = jnp.where(body, 0.5, nu / 2)
    b = jnp.where(body, nu / 2, 0.5)
    sech2 = jnp.exp(-2 * log_cosh)
    x = jnp.where(body, y**2, sech2)
    complement = jnp.where(body, sech2, y**2)
    beta = y * jnp.exp(-nu * log_cosh - log_beta) / (a * _beta_fraction(a, b, x, complement))
    return jnp.where(body, 1 - beta, beta) / 2


class UnivariateStudentT(_UnivariateMixtureMixin, StudentT):
    r"""Scalar Student-:math:`t` with location :math:`\mu` and scatter :math:`\Sigma`.

    The scale parameter in a location-scale representation is :math:`\sqrt{\Sigma}`.
    """

    @classmethod
    def from_classical(cls, *, mu, sigma, nu) -> UnivariateStudentT:
        r"""Construct from scalar location, scatter and :math:`\nu>0`.

        Accepts ``mu`` of shape ``(1,)`` and ``sigma`` of shape ``(1,)`` or
        ``(1, 1)`` as well as scalars.
        """
        return super().from_classical(
            mu=jnp.atleast_1d(jnp.asarray(mu, dtype=jnp.float64)),
            sigma=jnp.atleast_2d(jnp.asarray(sigma, dtype=jnp.float64)), nu=nu,
        )

    def replace(self, **updates) -> UnivariateStudentT:
        """Accept the same scalar location and scatter as the constructor."""
        if "mu" in updates:
            updates["mu"] = jnp.atleast_1d(jnp.asarray(updates["mu"]))
        for key in ("sigma", "L_Sigma"):
            if key in updates:
                updates[key] = jnp.atleast_2d(jnp.asarray(updates[key]))
        return super().replace(**updates)

    def sample(self, key: jax.Array, sample_shape: tuple[int, ...] = ()) -> jax.Array:
        """Draw scalar observations with shape ``sample_shape``."""
        return super().sample(key, sample_shape)[..., 0]

    def cdf(self, x: jax.Array) -> jax.Array:
        r"""Evaluate the CDF using the regularized incomplete beta function.

        For :math:`z=(x-\mu)/\sqrt{\Sigma}\le 0`, the CDF is
        :math:`I_{\nu/(\nu+z^2)}(\nu/2,1/2)/2`. Use symmetry above the median.
        """
        x = jnp.asarray(x, dtype=jnp.float64)
        finite = jnp.isfinite(x)
        z = (jnp.where(finite, x, self._mu_scalar) - self._mu_scalar) / self._sigma_scalar
        s = _arcsinh_ratio(jnp.where(z < 0, -z, z), self.nu)
        tail = _student_tail(s, self.nu, self._log_beta())
        value = jnp.where(z < 0, tail, 1 - tail)
        limit = jnp.where(jnp.isnan(x), jnp.nan, x > 0)
        return jnp.where(finite, value, limit)

    def _quantile_s(self, p: jax.Array, log_beta: jax.Array) -> jax.Array:
        r"""Solve :math:`P(T>\sqrt{\nu}\sinh s)=p` for the smaller tail."""

        def score(s):
            return _student_tail(s, self.nu, log_beta) - p

        def solve(f, lo):
            def bisect(_, bounds):
                left, right = bounds
                mid = (left + right) / 2
                below = f(mid) > 0
                return jnp.where(below, mid, left), jnp.where(below, right, mid)

            hi = jnp.log(2.) - jnp.log(2 * p) / self.nu
            left, right = jax.lax.fori_loop(0, STUDENT_T_PPF_STEPS, bisect, (lo, hi))
            return jnp.where(p == 0.5, 0., (left + right) / 2)

        return jax.lax.custom_root(score, jnp.zeros_like(p), solve, lambda g, y: y / g(jnp.ones_like(y)))

    def _standard_tail_loss(self, alpha: float) -> jax.Array:
        r"""Return :math:`-E[T\mid T\le t_\alpha]` for a standard Student variable.

        For :math:`\nu>1` and quantile :math:`t_\alpha`, this equals
        :math:`(\nu+t_\alpha^2) f_\nu(t_\alpha)/((\nu-1)\alpha)`.
        Evaluate it in the quantile coordinate to avoid squaring the tail.
        """
        log_beta = self._log_beta()
        s = self._quantile_s(jnp.asarray(min(alpha, 1 - alpha)), log_beta)
        exists = self.nu > 1
        log_loss = (0.5 * jnp.log(self.nu) - log_beta - (self.nu - 1) * _log_cosh(s)
                    - jnp.log(jnp.where(exists, self.nu - 1, 1.)) - jnp.log(alpha))
        return jnp.where(exists, jnp.exp(log_loss), jnp.inf)

    def ppf(self, q: jax.Array) -> jax.Array:
        r"""Invert the smaller tail for :math:`0<q<1` with implicit derivatives.

        For :math:`s\ge0`, the transformed density is proportional to
        :math:`\cosh^{-\nu}(s)`. The tail is at most
        :math:`(2e^{-s})^\nu/2`, giving a finite bracket even for Cauchy tails.
        """
        q = jnp.asarray(q, dtype=jnp.float64)
        interior = (q > 0) & (q < 1)
        p = jnp.where(interior, jnp.where(q < 0.5, q, 1 - q), 0.5)
        s = self._quantile_s(p, self._log_beta())
        z = _scaled_sinh(s, self.nu)
        value = self._mu_scalar + self._sigma_scalar * jnp.where(q < 0.5, -z, z)
        limit = jnp.where(q == 0, -jnp.inf, jnp.where(q == 1, jnp.inf, jnp.nan))
        return jnp.where(interior, value, limit)
