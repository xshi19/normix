"""
Generalized Inverse Gaussian (GIG) distribution as an exponential family.

.. math::

    f(x \\mid p, a, b) = \\frac{(a/b)^{p/2}}{2 K_p(\\sqrt{ab})}
    \\, x^{p-1} \\exp\\!\\left(-\\frac{ax + b/x}{2}\\right), \\quad x > 0

**Exponential family structure:**

.. math::

    h(x) = 1, \\quad t(x) = [\\log x,\\; 1/x,\\; x]

.. math::

    \\theta = [p-1,\\; -b/2,\\; -a/2], \\quad \\theta_2 \\le 0,\\; \\theta_3 \\le 0

.. math::

    \\psi(\\theta) = \\log 2 + \\log K_p(\\sqrt{ab}) + \\tfrac{p}{2}\\log(b/a),
    \\quad p = \\theta_1+1,\\; a = -2\\theta_3,\\; b = -2\\theta_2

.. math::

    \\eta = [E[\\log X],\\; E[1/X],\\; E[X]]

**Special cases:**

- :math:`b \\to 0,\\; p > 0`: GIG → :math:`\\mathrm{Gamma}(p,\\; a/2)`
- :math:`a \\to 0,\\; p < 0`: GIG → :math:`\\mathrm{InvGamma}(-p,\\; b/2)`
- :math:`p = -1/2`: GIG → InverseGaussian

**η→θ rescaling** (balances the forward and inverse moments):

.. math::

    s = \\sqrt{\\eta_2/\\eta_3}, \\quad
    \\tilde{\\eta} = \\bigl(\\eta_1 + \\tfrac{1}{2}\\log(\\eta_2/\\eta_3),\\;
    \\sqrt{\\eta_2\\eta_3},\\; \\sqrt{\\eta_2\\eta_3}\\bigr)

Solve for :math:`\\tilde{\\theta}` at :math:`\\tilde{\\eta}`, then unscale.
The rates :math:`\\tilde{a} = a/s` and :math:`\\tilde{b} = bs` can differ.

**Log-partition triad**

JAX and NumPy use the same centered Bessel quadrature in the interior.
On a face they use Gamma statistics, with a signed permutation for
the inverse law. The JAX rules differentiate the partition and its
gradient in natural coordinates. Inward limits can be signed infinities
when the corresponding moment diverges.
"""
from __future__ import annotations

import operator
from functools import partial
from typing import Optional

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from normix.utils.bessel import _ab_coeffs, _edge, _log_kve, _eval_quad, _moments_from_weights, _restore_scale
from normix.utils.gammainc import _log_gammaincinv
from normix.utils.quadrature import DiscreteMeasure
from normix.utils.rvs import QuantileTable, build_pinv_table
from normix.exponential_family import (
    ExpectationInfo, ExponentialFamily, _check_backend, _checked_rate, _positive_subnormal,
)
from normix.utils.constants import (
    SCENARIO_QUAD_NODES, SCENARIO_QUAD_PANELS,
    SCENARIO_WINDOW_TILTS, SCENARIO_LOG_Y_MAX,
    BESSEL_WINDOW_TILT, GIG_PSI_SMALL_Z_MAX, GIG_PINV_NODES, GIG_SHAPE_QUAD_NODES, BESSEL_QUAD_LOG_DROP,
    BESSEL_QUAD_NODES, BESSEL_WINDOW_ITERS,
    BREGMAN_INVERT_ATOL, GAMMA_NEWTON_TOL, GIG_INIT_RATE_THETA_MAX, GIG_THETA_PERTURB,
)
from normix.fitting.eta import _pack_gig_eta, _unpack_gig_eta
from normix.fitting.solvers import (
    solve_bregman, solve_bregman_multistart,
    make_jit_newton_solver, _require_solved_theta,
)


_GIG_RVS_TINY64 = jnp.finfo(jnp.float64).tiny
_GIG_TDR_MAX_ROUNDS = 256


class GeneralizedInverseGaussian(ExponentialFamily):
    r"""
    Generalized Inverse Gaussian distribution.

    The shape :math:`p` is real for :math:`a,b>0`. The boundary
    :math:`a=0<b` requires :math:`p<0`, and :math:`b=0<a` requires :math:`p>0`.

    At a zero rate, derivatives in that rate are inward limits. The
    partition gradient, Fisher matrix and its derivative require moments
    through orders one, two and three, respectively. On the Gamma face
    the inverse moment of order :math:`k` exists for :math:`k<p`. On the
    inverse-Gamma face the positive moment exists for :math:`k<-p`.
    Finite projections can still be differentiated at a moment pole.
    A divergent component has no finite linearization. Dense higher
    derivatives that mix divergent directions can contain NaNs.
    """

    p: jax.Array
    a: jax.Array
    b: jax.Array

    def __init__(self, p, a, b):
        self.p = jnp.asarray(p, dtype=jnp.float64)
        self.a = _checked_rate(a)
        self.b = _checked_rate(b)

    @classmethod
    def _on_positive_support(cls) -> bool:
        return True

    def _log_density_at_zero(self) -> jax.Array:
        r"""Limit as :math:`x \to 0^+`.

        :math:`b > 0` gives :math:`-\infty` because :math:`e^{-b/(2x)}`
        dominates. :math:`b = 0` is :math:`\mathrm{Gamma}(p, a/2)`.
        """
        log_rate = jnp.log(jnp.where(self.a > 0, self.a, 1.)) - np.log(2.)
        gamma_end = jnp.where(
            self.p < 1.0,
            jnp.inf,
            jnp.where(self.p == 1.0, log_rate, -jnp.inf),
        )
        return jnp.where(self.b > 0.0, -jnp.inf, gamma_end)

    def log_prob(self, x: jax.Array) -> jax.Array:
        r"""Evaluate the log density using the unshifted shape for the partition."""
        x = jnp.asarray(x, dtype=jnp.float64)
        interior, gamma, inverse = self._domain(self.p, self.a, self.b, jnp)
        y = jnp.where(x > 0, x, 1.)
        kernel = (self.p - 1.) * jnp.log(y) - .5 * self.a * y - .5 * self.b / y
        off = jnp.where(x == 0, self._log_density_at_zero(), -jnp.inf)
        density = jnp.where(x > 0, kernel - self.log_partition(), off)
        return jnp.where(interior | gamma | inverse, density, jnp.nan)

    def to_gig(self, *, boundary_eps: float = 0.0) -> "GeneralizedInverseGaussian":
        r"""Identity embedding into the GIG family.

        GIG is already in GIG coordinates, so this returns ``self``. It exists
        so that every subordinator family exposes a uniform ``to_gig()`` for
        the shared prior-to-posterior conjugacy map in the EM E-step (see
        ``JointNormalMixture._posterior_gig_params``).
        ``boundary_eps`` is accepted for API uniformity and ignored.
        """
        del boundary_eps
        return self

    @staticmethod
    def _domain(p, a, b, xp):
        """Classify the supplied rates before taking products or logarithms."""
        finite = xp.isfinite(p) & xp.isfinite(a) & xp.isfinite(b)
        interior = finite & (a > 0) & (b > 0)
        gamma = finite & (b == 0) & (a > 0) & (p > 0)
        inverse = finite & (a == 0) & (b > 0) & (p < 0)
        return interior, gamma, inverse

    @staticmethod
    def _scale(coefficient, value, offset=None):
        """Preserve numerical zero projections of a divergent first derivative.

        Two finite factors give zero for a zero tangent or cotangent
        and signed overflow for a nonzero normal input. For a face
        derivative, multiply the vanishing rate offset and the direction
        separately so either projection can annihilate the term.
        """
        infinite = jnp.isinf(coefficient)
        factor = jnp.where(infinite, jnp.finfo(coefficient.dtype).max, 1.)
        first = jnp.where(infinite, jnp.copysign(factor, coefficient), coefficient)
        if offset is None:
            return (value * first) * factor
        root = jnp.sqrt(factor)
        return ((offset * first) * (value * root)) * root

    @staticmethod
    def _contract(coefficients, tangents, offset=None):
        r"""Contract the last axis with :math:`d\theta=(dp,-db/2,-da/2)`."""
        dp, da, db = tangents
        result = jnp.zeros_like(coefficients[..., 0])
        for i, (d, weight) in enumerate(((dp, 1.), (db, -.5), (da, -.5))):
            if not isinstance(d, jax.custom_derivatives.SymbolicZero):
                result += weight * GIG._scale(coefficients[..., i], d, offset)
        return result

    @staticmethod
    def _face_fisher(shape, rate, rate_scale, inverse, xp, special):
        r"""Fisher matrix on a Gamma face and its reciprocal image.

        In Gamma order :math:`(\log Z,1/Z,Z)`, the normal natural
        coordinate is :math:`t=-c/2` for the vanishing rate :math:`c`.
        The inward derivative at :math:`t=0` is the third cumulant with
        :math:`1/Z`. The reciprocal law negates the log statistic and
        exchanges the power statistics.
        """
        h, r = shape, rate
        u = xp.where(h > 1, h - 1, 1.)
        v = xp.where(h > 2, h - 2, 1.)
        reciprocal = r / (rate_scale * u)
        log_reciprocal_cov = -(r / u) / (rate_scale * u)
        variance = (reciprocal / xp.sqrt(v))**2
        gamma_variance = (rate_scale * xp.sqrt(h) / r)**2
        entries = xp.stack((
            special.polygamma(1, h), xp.where(h > 1, log_reciprocal_cov, -xp.inf), rate_scale / r,
            xp.where(h > 2, variance, xp.inf), xp.where(h > 1, -1 / u, -xp.inf), gamma_variance,
        ), axis=-1)

        def matrix(terms):
            ll, li, lx, ii, ix, xx = (terms[..., i] for i in range(6))
            li, lx = xp.where(inverse, -lx, li), xp.where(inverse, -li, lx)
            ii, xx = xp.where(inverse, xx, ii), xp.where(inverse, ii, xx)
            return xp.stack((ll, li, lx, li, ii, ix, lx, ix, xx), axis=-1).reshape(*h.shape, 3, 3)

        if xp is np:
            return matrix(entries)

        w = xp.where(h > 3, h - 3, 1.)
        third = 4 * variance * reciprocal / w
        decay = 2 / u + 1 / v
        slope = xp.stack((
            xp.where(h > 1, -2 * log_reciprocal_cov / u, xp.inf),
            xp.where(h > 2, -variance * decay, -xp.inf),
            xp.where(h > 1, 1 / u**2, xp.inf),
            xp.where(h > 3, third, xp.inf),
            xp.where(h > 2, -2 * reciprocal / u / v, -xp.inf),
            xp.where(h > 1, 0., xp.where(h == 1, -rate_scale / r, -xp.inf)),
        ), axis=-1)
        return matrix(entries), matrix(slope)

    @staticmethod
    def _interior_statistics(p, a, b, xp, fisher, n_nodes):
        r"""Evaluate the centered Bessel quadrature in physical log coordinates.

        For Fisher derivatives, hold :math:`s_i=\log X_i` fixed and tilt
        the weights by :math:`(\theta-\theta_0)^T(T_i-T_0)`. This avoids
        differentiating the two cancelling log-rate shifts at tiny rates.
        The Fisher derivative needs a window through the third moment.
        On the standard window the centered powers fit in float64. Sum
        them directly for the first moments. The wide window still needs
        separate log scales for both tails.
        """
        if fisher and xp is jnp:
            p0, a0, b0 = jax.lax.stop_gradient((p, a, b))
        else:
            p0, a0, b0 = p, a, b
        z = xp.sqrt(a0) * xp.sqrt(b0)
        shift = .5 * (xp.log(b0) - xp.log(a0))
        log_k, u0, x, log_w, jacobian, combo, kappa, z = _eval_quad(
            p0, z, xp, n_nodes=n_nodes, tilt=3 if fisher else BESSEL_WINDOW_TILT)
        center = shift + u0
        if not fisher and n_nodes == BESSEL_QUAD_NODES:
            shifted = log_w - xp.max(log_w, axis=-1, keepdims=True)
            weights = xp.exp(shifted) * jacobian
            total = xp.sum(weights, axis=-1)
            mean_log = center + xp.sum(weights * x, axis=-1) / total
            power = xp.exp(x)
            minus = xp.sum(weights / power, axis=-1) / total
            plus = xp.sum(weights * power, axis=-1) / total
            eta = xp.stack((mean_log, xp.exp(-center) * minus, xp.exp(center) * plus), axis=-1)
            return eta, xp.log(2.) + log_k + p * shift
        if fisher and xp is jnp:
            def tilt(delta, s, offset):
                half = xp.exp(.5 * (s[..., None] + xp.maximum(offset, 0.)))
                return (delta[..., None] * half) * half * xp.sign(offset) * -xp.expm1(-xp.abs(offset))

            log_w = (log_w + (p - p0)[..., None] * x
                     - .5 * tilt(a - a0, center, x)
                     - .5 * tilt(b - b0, -center, -x))
        mean, cov, *_ = _moments_from_weights(
            x, log_w + xp.log(jacobian), combo, kappa, z, u0, xp)
        if fisher:
            shifts = xp.stack((xp.zeros_like(center), -center, center), axis=-1)
            return _restore_scale(cov, shifts[..., :, None] + shifts[..., None, :], xp)
        eta = xp.stack((center + mean[..., 0], _restore_scale(1 + mean[..., 1], -center, xp),
                        _restore_scale(1 + mean[..., 2], center, xp)), axis=-1)
        return eta, xp.log(2.) + log_k + p * shift

    @staticmethod
    def _statistics(p, a, b, xp, *, fisher=False):
        r"""Evaluate :math:`(\eta,\psi)` or :math:`H` for scalar or broadcast parameters.

        Both backends use the exact law on each face. A finite point
        outside the natural domain has infinite partition and undefined
        normalized moments. A missing moment of a valid law is infinite.
        """
        if xp is np:
            from scipy import special
        else:
            special = jax.scipy.special

        p, a, b = xp.broadcast_arrays(*(xp.asarray(x, dtype=xp.float64) for x in (p, a, b)))
        interior, gamma, inverse = GIG._domain(p, a, b, xp)
        params = xp.where(interior, p, 0.), xp.where(interior, a, 1.), xp.where(interior, b, 1.)
        wide = xp.any(xp.sqrt(params[1]) * xp.sqrt(params[2]) < GIG_PSI_SMALL_Z_MAX)
        evaluate = partial(GIG._interior_statistics, xp=xp, fisher=fisher)

        def interior_statistics():
            if xp is np:
                return evaluate(*params, n_nodes=(2 if wide else 1) * BESSEL_QUAD_NODES)
            return jax.lax.cond(wide, partial(evaluate, n_nodes=2 * BESSEL_QUAD_NODES),
                                partial(evaluate, n_nodes=BESSEL_QUAD_NODES), *params)

        face = gamma | inverse
        shape = xp.where(face, xp.abs(p), 4.)
        twice_rate = xp.where(gamma, a, xp.where(inverse, b, 2.))
        rate_scale = xp.where(twice_rate < 2 * np.finfo(float).tiny, 2., 1.)
        rate = twice_rate * (.5 * rate_scale)
        if fisher:
            boundary = GIG._face_fisher(shape, rate, rate_scale, inverse, xp, special)
            if xp is jnp:
                boundary, slope = boundary
                normal = xp.where(gamma, b, xp.where(inverse, a, 0.))
            boundary = xp.where(face[..., None, None], boundary, xp.nan)
        else:
            def boundary_statistics():
                log_rate = xp.log(twice_rate) - np.log(2.)
                mean_log = special.digamma(shape) - log_rate
                mean = (rate_scale * shape) / rate
                u = xp.where(shape > 1, shape - 1, 1.)
                reciprocal = xp.where(shape > 1, rate / (rate_scale * u), xp.inf)
                eta = xp.stack((xp.where(gamma, mean_log, -mean_log),
                                xp.where(gamma, reciprocal, mean),
                                xp.where(gamma, mean, reciprocal)), axis=-1)
                invalid = xp.where(xp.isfinite(p) & xp.isfinite(a) & xp.isfinite(b), xp.inf, xp.nan)
                return (xp.where(face[..., None], eta, xp.nan),
                        xp.where(face, special.gammaln(shape) - shape * log_rate, invalid))

            if xp is jnp and not p.ndim:
                return jax.lax.cond(interior, interior_statistics, boundary_statistics)
            boundary = boundary_statistics()
        if xp is np and not np.any(interior):
            return boundary
        inner = interior_statistics()
        if fisher:
            matrix = xp.where(interior[..., None, None], inner, boundary)
            if xp is np:
                return matrix
            return matrix, slope, -.5 * normal
        return (xp.where(interior[..., None], inner[0], boundary[0]),
                xp.where(interior, inner[1], boundary[1]))

    @staticmethod
    @jax.jit
    def _log_partition_and_grad(p, a, b):
        return GIG._partition_terms(p, a, b)

    @staticmethod
    @jax.custom_jvp
    def _partition_terms(p, a, b):
        r"""Return :math:`(\eta,\psi)` in statistic order :math:`(\log X,1/X,X)`."""
        return GIG._statistics(p, a, b, jnp)

    @staticmethod
    @partial(_partition_terms.__func__.defjvp, symbolic_zeros=True)
    def _partition_terms_jvp(primals, tangents):
        r"""Apply :math:`(H\,d\theta,\eta^T d\theta)` with separate rate tangents."""
        eta, psi = GIG._partition_terms(*primals)
        fisher, slope, t = GIG._fisher_terms(*primals)
        direction = tuple(
            d if isinstance(d, jax.custom_derivatives.SymbolicZero) else jnp.asarray(d)[..., None]
            for d in tangents)
        d_eta = GIG._contract(fisher, direction) + GIG._contract(slope, direction, t[..., None])
        return (eta, psi), (d_eta, GIG._contract(eta, tangents))

    @staticmethod
    @jax.jit
    def _fisher_terms(p, a, b):
        """Keep the inward slope separate until projection onto the requested statistic."""
        return GIG._statistics(p, a, b, jnp, fisher=True)

    @staticmethod
    def _fisher(p, a, b):
        r"""Return :math:`\operatorname{Cov}(T)` with differentiable inward limits."""
        matrix, slope, t = GIG._fisher_terms(p, a, b)
        return matrix + GIG._scale(slope, t[..., None, None])

    def _gig_layout_eta(self, backend: str = "jax"):
        r"""Split :math:`\eta=\eta_{\rm fin}+m v` along the possibly divergent moment.

        On the Gamma face the tail is the reciprocal moment. On the
        inverse-Gamma face it is the mean. In the interior all moments
        belong to the finite part.
        """
        eta = self.expectation_params_batch(self.p, self.a, self.b, backend)
        _, gamma, inverse = self._domain(self.p, self.a, self.b, jnp)
        mask = jnp.array([False, gamma, inverse])
        tail = jnp.where(gamma, eta[1], jnp.where(inverse, eta[2], 0.))
        return jnp.where(mask, 0., eta), tail, mask.astype(eta.dtype)

    def _divergence_eta(self):
        r"""Center the GIG tail in KL when its value is finite and its variance diverges.

        The residual is zero on the face and has an infinite inward
        derivative. KL can drop it when the chord coefficient vanishes
        while retaining the derivative of the closed-form face value.
        """
        finite, tail, direction = self._gig_layout_eta()
        shape = jnp.abs(self.p)
        singular = ((self.a == 0) | (self.b == 0)) & (shape > 1) & (shape <= 2)
        rate = jnp.where(self.p > 0, self.a, self.b) / 2
        reference = jnp.where(singular, rate, 0.) / jnp.where(singular, shape - 1, 1.)
        return finite + reference * direction, tail - reference, direction

    @classmethod
    def _log_partition_from_theta(cls, theta: jax.Array) -> jax.Array:
        r"""Evaluate :math:`\psi(\theta)` including both exact faces."""
        return cls._log_partition_and_grad(theta[0] + 1., -2 * theta[2], -2 * theta[1])[1]

    def natural_params(self) -> jax.Array:
        return jnp.array([self.p - 1.0, -self.b / 2.0, -self.a / 2.0])

    def _powered_partition(self, q, p_q):
        r"""Keep the zero rate independent of the order on exact faces.

        At order one, use :math:`y=qz` on the Gamma face and
        :math:`y=z/q` on the inverse-Gamma face. The nonzero rate
        absorbs both factors of :math:`q`. Away from one the original
        rates avoid squaring extreme orders.
        """
        gamma, inverse = self.b == 0., self.a == 0.
        fixed = (q == 1.) | (jnp.abs(p_q) <= 1.)
        scale = jnp.where((gamma | inverse) & (q == 1.), q, 1.)
        a = self.a * jnp.where(inverse & fixed, 1., q * scale)
        b = self.b * jnp.where(gamma & fixed, 1., q * scale)
        log_scale = jnp.log(scale)
        return self._log_partition_and_grad(p_q, a, b)[1] + jnp.where(gamma, p_q, -p_q) * log_scale

    def log_density_power(self, alpha: jax.Array) -> jax.Array:
        """Compute the log density-power integral along the GIG face or interior."""
        q = jnp.asarray(alpha, dtype=jnp.float64)
        p = q * self.p + (1. - q)
        interior, gamma, inverse = self._domain(self.p, self.a, self.b, jnp)
        value = self._powered_partition(q, p) - q * self.log_partition()
        return jnp.where(interior | gamma | inverse, value, jnp.nan)

    def _entropy_with_log_moment(self, weight):
        r"""Compute :math:`H(Y) + w E[\log Y]` for the GIG and joint GH laws.

        Integration by parts gives :math:`a E[Y] - b E[1/Y] = 2p`.
        Eliminate the tail moment before differentiating so its divergent
        variance never multiplies a zero rate. At a first-moment pole,
        separate the signed inward slope from the tangential derivatives.
        On the Gamma face just above shape one, the zero entropy slope
        would otherwise subtract terms diverging as :math:`1/(p-1)`.
        """
        p, a, b = self.p, self.a, self.b
        _, gamma, inverse = self._domain(p, a, b, jnp)
        pole = (gamma | inverse) & (jnp.abs(p) <= 1.)
        flat = gamma & (p > 1.) & (p <= 2.) & (weight == 0.)
        normal = jnp.where(gamma, b, a)
        slope = jnp.where(pole, jnp.where(gamma, jnp.inf, -jnp.inf), 0.)
        inward = self._scale(slope, normal)
        offset = jnp.where(flat, b, 0.)
        inward += self._scale(jnp.where(flat, jnp.inf, 0.), offset, offset)
        a = jnp.where(pole & inverse, 0., a)
        b = jnp.where((pole & gamma) | flat, 0., b)
        eta, psi = self._log_partition_and_grad(p, a, b)
        rate = jnp.where(p >= 0, a, b)
        moment = jnp.where(p >= 0, eta[2], eta[1])
        return psi + (1. + weight - p) * eta[0] + (rate * moment - jnp.abs(p)) + inward

    def entropy(self) -> jax.Array:
        r"""Differential entropy with one-sided rate derivatives on both faces."""
        return self._entropy_with_log_moment(0.)

    def log_partition(self) -> jax.Array:
        r"""Evaluate :math:`\psi` without rounding through natural coordinates.

        The E-step shares the compiled partition and moment evaluation.
        Only an exactly zero rate selects a Gamma or inverse-Gamma law.
        """
        return self._log_partition_and_grad(self.p, self.a, self.b)[1]

    @staticmethod
    def sufficient_statistics(x: jax.Array) -> jax.Array:
        x = jnp.asarray(x, dtype=jnp.float64)
        return jnp.array([jnp.log(x), 1.0 / x, x])

    @staticmethod
    def log_base_measure(x: jax.Array) -> jax.Array:
        return jnp.where(x > 0, jnp.zeros((), jnp.float64), -jnp.inf)

    @classmethod
    def _grad_log_partition(cls, theta: jax.Array) -> jax.Array:
        r"""Evaluate :math:`\nabla\psi=E[T]` in natural coordinates."""
        return cls._log_partition_and_grad(theta[0] + 1., -2 * theta[2], -2 * theta[1])[0]

    @classmethod
    def _hessian_log_partition(cls, theta: jax.Array) -> jax.Array:
        r"""Evaluate :math:`\nabla^2\psi=\operatorname{Cov}(T)` in natural coordinates."""
        return cls._fisher(theta[0] + 1., -2 * theta[2], -2 * theta[1])

    @classmethod
    def _log_partition_cpu(cls, theta) -> float:
        r"""Evaluate :math:`\psi(\theta)` on the CPU."""
        return float(cls._statistics(theta[0] + 1., -2 * theta[2], -2 * theta[1], np)[1])

    @classmethod
    def _grad_log_partition_cpu(cls, theta) -> np.ndarray:
        r"""Evaluate the natural gradient on the CPU."""
        return cls._statistics(theta[0] + 1., -2 * theta[2], -2 * theta[1], np)[0]

    @classmethod
    def _hessian_log_partition_cpu(cls, theta) -> np.ndarray:
        r"""Evaluate the Fisher matrix on the CPU."""
        return cls._statistics(theta[0] + 1., -2 * theta[2], -2 * theta[1], np, fisher=True)

    def _stored_statistics(self, backend, *, fisher=False):
        """Use the supplied rates even when their natural coordinates would underflow."""
        _check_backend(backend)
        params = (self.p, self.a, self.b)
        evaluate = GIG._fisher if fisher else GIG._log_partition_and_grad
        if backend == "jax":
            return evaluate(*params)
        if any(isinstance(x, jax.core.Tracer) for x in params):
            return jax.lax.platform_dependent(*params, cpu=evaluate)
        return GIG._statistics(*params, np, fisher=fisher)

    def expectation_params(self, backend: str = "jax") -> jax.Array:
        r"""Return :math:`E[T]` directly from the stored shape and rates."""
        return jnp.asarray(self._stored_statistics(backend)[0])

    def fisher_information(self, backend: str = "jax") -> jax.Array:
        r"""Return :math:`\operatorname{Cov}(T)` directly from the stored shape and rates."""
        return jnp.asarray(self._stored_statistics(backend, fisher=True))

    @staticmethod
    def expectation_params_batch(p, a, b, backend: str = 'jax') -> jax.Array:
        r"""Return batched :math:`(E[\log X],E[1/X],E[X])` in the last axis.

        Inputs broadcast to a common shape. For a batch of length
        :math:`N` the result has shape :math:`(N,3)`. Both backends use
        closed forms on the faces and one batched Bessel quadrature in
        the interior. With ``backend="cpu"``, concrete inputs use NumPy
        and SciPy. Under JAX transformations the same formulas run as
        JAX operations on CPU.
        """
        if backend == 'cpu' and not any(isinstance(x, jax.core.Tracer) for x in (p, a, b)):
            return GIG._expectation_params_batch_cpu(p, a, b)[0]
        return GIG(p, a, b).expectation_params(backend)

    @staticmethod
    def _expectation_params_batch_cpu(p, a, b):
        r"""Return CPU :math:`(\eta,\psi)` as arrays for the mixture E-step."""
        eta, psi = GIG._statistics(p, _checked_rate(a, np), _checked_rate(b, np), np)
        return jnp.asarray(eta), jnp.asarray(psi)

    def mean(self) -> jax.Array:
        r"""Return :math:`E[X]=\eta_3`, or :math:`+\infty` if the mean diverges."""
        return self._log_partition_and_grad(self.p, self.a, self.b)[0][2]

    def _masked_moment(
        self, moment: jax.Array, zero: jax.Array, order: int, *, variance: bool = False,
    ) -> jax.Array:
        r"""Retain the coefficient derivative at zero without multiplying a singular slope by zero.

        The inward derivative of a moment of order :math:`k` needs order
        :math:`k+1` on the inverse-Gamma face and the reciprocal moment
        on the Gamma face. The variance has a finite inward slope
        at :math:`p=1` through cancellation of the two raw moment slopes.
        """
        gamma = (self.b == 0) & (self.p < 1 if variance else self.p <= 1)
        inverse = (self.a == 0) & (-self.p > order) & (-self.p <= order + 1)
        shape = jnp.where(gamma, self.p, 1.)
        alpha = jnp.where(inverse, -self.p, order + 1.)
        a = jnp.where(gamma, self.a, 2.)
        b = jnp.where(inverse, self.b, 2.)
        if variance:
            face = jnp.where(gamma, (2 * jnp.sqrt(shape) / a)**2,
                             (b / (2 * (alpha - 1)) / jnp.sqrt(alpha - 2))**2)
        else:
            face = 1.
            for k in range(order):
                face *= jnp.where(gamma, (2 * (shape + k)) / a, b / (2 * (alpha - k - 1)))
        return jnp.where(zero & (gamma | inverse) & jnp.isfinite(face), face, moment)

    def quadrature(self, n_nodes: int = SCENARIO_QUAD_NODES) -> DiscreteMeasure:
        r"""Construct a probability rule in :math:`s=\log Y`.

        Uses positive Gauss–Legendre weights on eight sinh-mapped panels,
        four on each side of the mode. ``n_nodes`` must be a positive
        multiple of eight. Density and first-moment tilts determine the
        window, with a log-density drop of 40 and representable log nodes
        restricted to :math:`[-700,700]`.

        Nodes and geometric weights are frozen under autodiff; normalized
        density weights remain live. The rule includes the Gamma and
        inverse-gamma boundaries exactly, without a Bessel normalizer.
        First parameter derivatives of expectations are supported; see
        :doc:`/theory/quadrature_scenarios` for the envelope argument and
        the limitations of a fixed rule near a conditional-CDF step.
        """
        if n_nodes < SCENARIO_QUAD_PANELS or n_nodes % SCENARIO_QUAD_PANELS:
            raise ValueError("n_nodes must be a positive multiple of eight")
        nu, a, b = jax.lax.stop_gradient((self.p, self.a, self.b))
        interior, gamma, inverse = self._domain(nu, a, b, jnp)
        nu = eqx.error_if(nu, ~(interior | gamma | inverse), "Quadrature requires a valid GIG law")
        kappa, ac, bc = _ab_coeffs(nu, jnp.sqrt(a) * jnp.sqrt(b), jnp)
        s0 = jnp.where(
            nu >= 0,
            jnp.log(jnp.where(ac > 0, ac, 1.0))
            - jnp.log(jnp.where(a > 0, a / 2, 1.0)),
            jnp.log(jnp.where(b > 0, b / 2, 1.0))
            - jnp.log(jnp.where(bc > 0, bc, 1.0)),
        )
        tail_index = jnp.where(self.a > 0, jnp.inf, -self.p)
        lo = -_edge(nu, ac, bc, -1.0, 0.0,
                    BESSEL_QUAD_LOG_DROP, jnp, BESSEL_WINDOW_ITERS)
        hi = jnp.zeros_like(nu)
        for tilt in SCENARIO_WINDOW_TILTS:
            k = jnp.where(tilt < jax.lax.stop_gradient(tail_index), tilt, 0.0)
            hi = jnp.maximum(hi, _edge(
                nu, ac, bc, 1.0, k, BESSEL_QUAD_LOG_DROP, jnp, BESSEL_WINDOW_ITERS))
        lo = jnp.maximum(lo, -SCENARIO_LOG_Y_MAX - s0)
        hi = jnp.minimum(hi, SCENARIO_LOG_Y_MAX - s0)
        c = jax.lax.rsqrt(kappa)
        half = SCENARIO_QUAD_PANELS // 2
        cuts = jnp.concatenate([
            jnp.linspace(jnp.arcsinh(lo / c), 0.0, half + 1),
            jnp.linspace(0.0, jnp.arcsinh(hi / c), half + 1)[1:],
        ])
        t, w = np.polynomial.legendre.leggauss(n_nodes // SCENARIO_QUAD_PANELS)
        widths = 0.5 * jnp.diff(cuts)
        t_nodes = (0.5 * (cuts[:-1] + cuts[1:]))[:, None] + widths[:, None] * t
        x = (c * jnp.sinh(t_nodes)).ravel()
        log_w = (jnp.log(widths[:, None] * w) + jnp.log(c)
                 + jnp.log(jnp.cosh(t_nodes))).ravel()
        s0, x, log_w = jax.lax.stop_gradient((s0, x, log_w))
        s = s0 + x
        ac_live = (self.a / 2) * jnp.exp(s0)
        bc_live = (self.b / 2) * jnp.exp(-s0)
        log_density = (self.p * x
                       - ac_live * jnp.expm1(jnp.minimum(x, SCENARIO_LOG_Y_MAX))
                       - bc_live * jnp.expm1(jnp.minimum(-x, SCENARIO_LOG_Y_MAX)))
        return DiscreteMeasure(jnp.exp(s), log_w + log_density, tail_index)

    @staticmethod
    def _quadratic_tilt(rate, squared_norm, shape):
        r"""Compose a singular rate slope with a squared norm at zero.

        For :math:`1/2<h\le 1` the partition changes by
        :math:`O(\|x\|^{2h})` (with a log factor at one). Its derivative
        in :math:`x` vanishes even though the rate derivative diverges.
        Keep the independent prior rate live.
        """
        removable = (rate == 0) & (squared_norm == 0) & (shape > .5) & (shape <= 1)
        return jnp.where(removable, 0., squared_norm)

    @staticmethod
    def _mixture_log_partition_diff(p, a, b, d, q, w2):
        r"""Apply the normal likelihood tilt :math:`(-d/2,-Q/2,-\|w\|^2/2)`."""
        order = -d / 2
        delta_a = GIG._quadratic_tilt(a, w2, -(p + order))
        delta_b = GIG._quadratic_tilt(b, q, p + order)
        return GIG._log_partition_diff(p, a, b, order, delta_a, delta_b)

    def _posterior_parameters(self, d, q, w2):
        r"""GIG parameters after the quadratic tilt for conditional moments."""
        p = self.p - d / 2
        w2 = self._quadratic_tilt(self.a, w2, -p)
        return p, self.a + w2, self.b + q

    def _posterior_expectations(self, p, a, b, gamma):
        r"""Keep the drift curvature of each finite posterior projection.

        At zero drift with inverse-Gamma shape :math:`3/2<h\le 2`,
        only the mean has an infinite rate derivative. Its drift slope
        vanishes and its curvature tends to :math:`-\infty` along every
        nonzero direction. Positive definite scatter preserves this sign,
        so the divergent term can use the original drift coordinates.
        Scale both drift factors equally to keep non-unit tangents
        finite until they meet the zero drift.
        """
        eta, psi = self._log_partition_and_grad(p, a, b)
        moments = _unpack_gig_eta(eta)
        _, _, inverse = self._domain(p, a, b, jnp)
        pole = inverse & jnp.all(gamma == 0.) & (-p > 1.5) & (-p <= 2.)
        slope = jnp.where(pole, -jnp.inf, 0.)
        mean = b / (2. * jnp.where(pole, -p - 1., 1.))
        scale = jnp.where(pole, jnp.sqrt(jnp.finfo(eta.dtype).max), 0.)
        mean += self._scale(slope, self.a) - scale * jnp.sum(jnp.square(gamma * scale))
        moments["E_Y"] = jnp.where(pole, mean, moments["E_Y"])
        return {**moments, "psi_post": psi}

    @staticmethod
    def _scaled_partition(p, a, b):
        r"""Separate :math:`\sqrt{ab}` from the log integral to retain small differences."""
        interior, gamma, inverse = GIG._domain(p, a, b, jnp)
        a_safe = jnp.where(interior, a, 1.)
        b_safe = jnp.where(interior, b, 1.)
        sa, sb = jnp.sqrt(a_safe), jnp.sqrt(b_safe)
        z = sa * sb
        if isinstance(p, float) and p == -.5:
            log_k = .5 * (np.log(np.pi / 2) - jnp.log(z))
        else:
            log_k = _log_kve(jnp.where(interior, p, 0.), z)
        scaled = np.log(2.) + .5 * p * (jnp.log(b_safe) - jnp.log(a_safe)) + log_k
        shape = jnp.where(gamma | inverse, jnp.abs(p), 1.)
        rate = jnp.where(gamma, a, jnp.where(inverse, b, 1.))
        face = jax.scipy.special.gammaln(shape) - shape * (jnp.log(rate) - np.log(2.))
        invalid = jnp.where(jnp.isfinite(p) & jnp.isfinite(a) & jnp.isfinite(b), jnp.inf, jnp.nan)
        face = jnp.where(gamma | inverse, face, invalid)
        return (jnp.where(interior, scaled, face),
                jnp.where(interior, sa, 0.), jnp.where(interior, sb, 0.))

    @staticmethod
    def _tilt_change(prior, post, p, order, delta_a, delta_b):
        r"""Subtract the moments using tail dominance at a shared pole.

        The smaller Gamma shape dominates a divergent reciprocal moment.
        At equal shapes the larger Gamma rate gives the larger tail.
        """
        shared = jnp.isinf(prior) & jnp.isinf(post)
        power = jnp.where(p > 0, order, -order)
        rate_change = jnp.where(p > 0, delta_a, delta_b)
        dominance = jnp.where(power == 0, rate_change, -power)
        limit = jnp.where(dominance == 0, 0., jnp.copysign(jnp.inf, dominance))
        return jnp.where(shared, limit[..., None], post - jnp.where(shared, 0., prior))

    @staticmethod
    @jax.custom_jvp
    def _log_partition_diff(p, a, b, order, delta_a, delta_b):
        r"""Return :math:`\psi(\theta+u)-\psi(\theta)` for a power and rate tilt.

        Rationalizing the difference of the two exponential decays keeps
        small density increments when both mixing rates are large.
        """
        prior, sa, sb = GIG._scaled_partition(p, a, b)
        post, sA, sB = GIG._scaled_partition(p + order, a + delta_a, b + delta_b)
        both = (sa > 0) & (sA > 0)
        dz = (sA * (delta_b / jnp.where(both, sB + sb, 1.))
              + sb * (delta_a / jnp.where(both, sA + sa, 1.)))
        return (post - prior) - jnp.where(both, dz, sA * sB - sa * sb)

    @staticmethod
    @partial(_log_partition_diff.__func__.defjvp, symbolic_zeros=True)
    def _log_partition_diff_jvp(primals, tangents):
        r"""Apply :math:`(\eta_{\theta+u}-\eta_\theta)^T d\theta+\eta_{\theta+u}^T du`.

        At zero tilt the two normal slopes cancel even at a mean pole.
        Hold only that zero rate fixed, leaving the order derivative live.
        """
        p, a, b, order, delta_a, delta_b = primals
        value = GIG._log_partition_diff(*primals)
        unchanged = (order == 0) & (delta_a == 0) & (delta_b == 0) & (jnp.abs(p) <= 1)
        a = jnp.where(unchanged & (a == 0), 0., a)
        b = jnp.where(unchanged & (b == 0), 0., b)
        prior, _ = GIG._log_partition_and_grad(p, a, b)
        post, _ = GIG._log_partition_and_grad(p + order, a + delta_a, b + delta_b)
        change = GIG._tilt_change(prior, post, p, order, delta_a, delta_b)
        return value, GIG._contract(change, tangents[:3]) + GIG._contract(post, tangents[3:])

    def raw_moment(self, k: jax.Array) -> jax.Array:
        r"""Return :math:`E[X^k]`, or :math:`+\infty` if the moment diverges.

        For :math:`a,b>0`, :math:`E[X^k] = (b/a)^{k/2}\,K_{p+k}(\sqrt{ab})/K_p(\sqrt{ab})`.
        At :math:`a=0` the inverse-gamma law requires :math:`k<-p`.
        At :math:`b=0` the gamma law requires :math:`k>-p`.
        """
        return self.raw_moments(k)

    def _moment_exists(self, k: jax.Array) -> jax.Array:
        return ((self.a > 0) | (k < -self.p)) & ((self.b > 0) | (k > -self.p))

    def raw_moments(self, ks: jax.Array) -> jax.Array:
        r"""Vectorised :meth:`raw_moment` over orders with one shared prior."""
        ks = jnp.asarray(ks, dtype=jnp.float64)
        interior, gamma, inverse = self._domain(self.p, self.a, self.b, jnp)
        valid = jnp.isfinite(ks) & (interior | gamma | inverse)
        exists = valid & self._moment_exists(ks)
        order = jnp.where(exists, ks, 0.)
        ratio = self._log_partition_diff(self.p, self.a, self.b, order, 0., 0.)
        overflow = ratio > np.log(np.finfo(float).max)
        value = jnp.exp(jnp.where(overflow, 0., ratio))
        return jnp.where(exists & ~overflow, value, jnp.where(valid, jnp.inf, jnp.nan))

    def var(self) -> jax.Array:
        r"""Return :math:`H_{33}=\mathrm{Var}(X)` using the centered covariance.

        At :math:`a=0` the variance is :math:`+\infty` for :math:`p\ge -2`.
        The inward slope needs the third cumulant for :math:`p<-3`.
        On the Gamma face the slope is zero above shape one and
        :math:`1/a` at shape one.
        """
        return self._fisher(self.p, self.a, self.b)[2, 2]

    @staticmethod
    def _gig_log_mode(p, a, b, xp=jnp):
        r"""Mode of :math:`W=\log X` for the numerical grid and rejection envelope.

        For :math:`a,b>0`, put :math:`r=\sqrt{p^2+ab}`. The positive root
        of :math:`a x^2-2p x-b=0` is :math:`(r+p)/a` for :math:`p\ge0`
        and :math:`b/(r-p)` for :math:`p<0`. Take logs before division.
        """
        r = xp.hypot(p, xp.sqrt(a) * xp.sqrt(b))
        log_sum = xp.log(r + xp.abs(p))
        return xp.where(p >= 0, log_sum - xp.log(a), xp.log(b) - log_sum)

    @staticmethod
    def _gig_envelope(p, z, xp):
        r"""Return :math:`\sqrt{r-|p|}` and a two-unit log-density drop bound.

        For :math:`r=\sqrt{p^2+z^2}`, the drop at distance :math:`t\ge0`
        is at least both :math:`r(t-1)` and :math:`2(r-|p|)\sinh^2(t/2)`.
        Beyond the bound, concavity makes :math:`t\exp(\psi(\pm t)/2)`
        nonincreasing, so the same bound encloses the ratio of uniforms.
        """
        r = xp.hypot(p, z)
        root = z / xp.sqrt(r + xp.abs(p))
        return root, xp.minimum(1. + 2. / r, 2. * xp.arcsinh(1. / root))

    @staticmethod
    def _gig_psi(u, p, root, xp=jnp):
        r"""Log density relative to the peak at :math:`u=W-W_0=0`.

        Separate the symmetric term to avoid subtracting the two steep
        exponentials when :math:`\sqrt{ab}` is large.
        """
        v = xp.sign(p) * u
        return -xp.abs(p) * (xp.expm1(v) - v) - 2. * (root * xp.sinh(u / 2.))**2

    @staticmethod
    def _gig_dpsi(u, p, root):
        return -p * jnp.expm1(jnp.sign(p) * u) - root * (root * jnp.sinh(u))

    @staticmethod
    def _gig_tdr_root(p, root, hi, side: float) -> jax.Array:
        r"""Bisect to find the positive root of :math:`\psi(\mathrm{side}\cdot s)=-1`."""
        def bisect_body(_i, carry):
            lo, hi = carry
            mid = 0.5 * (lo + hi)
            wider = GIG._gig_psi(side * mid, p, root) > -1.0
            return jnp.where(wider, mid, lo), jnp.where(wider, hi, mid)

        _, hi = jax.lax.fori_loop(0, BESSEL_WINDOW_ITERS, bisect_body, (jnp.zeros_like(hi), hi))
        return hi

    @staticmethod
    def _gig_tdr_setup(p, a, b):
        r"""Devroye :math:`e^{-1}` TDR envelope in :math:`(p,z,s)` coordinates."""
        w0 = GIG._gig_log_mode(p, a, b)
        root, hi = GIG._gig_envelope(p, jnp.sqrt(a) * jnp.sqrt(b), jnp)
        t = GIG._gig_tdr_root(p, root, hi, 1.0)
        sm = GIG._gig_tdr_root(p, root, hi, -1.0)
        zeta = -GIG._gig_dpsi(t, p, root)
        xi = GIG._gig_dpsi(-sm, p, root)
        tp = t - 1.0 / zeta
        sp = sm - 1.0 / xi
        return dict(
            w0=w0, p=p, root=root,
            t=t, s=sm, zeta=zeta, xi=xi, tp=tp, sp=sp, area=t + sm,
        )

    @staticmethod
    def _gig_tdr_propose(key: jax.Array, env: dict, n: int):
        """One envelope proposal of shape ``(n,)``. Returns ``(u, accept)``."""
        k1, k2, k3 = jax.random.split(key, 3)
        U = jax.random.uniform(k1, (n,), dtype=jnp.float64)
        V = jnp.maximum(
            jax.random.uniform(k2, (n,), dtype=jnp.float64), _GIG_RVS_TINY64,
        )
        W = jnp.maximum(
            jax.random.uniform(k3, (n,), dtype=jnp.float64), _GIG_RVS_TINY64,
        )
        tp, sp, zeta, xi, area = (
            env["tp"], env["sp"], env["zeta"], env["xi"], env["area"],
        )
        inv_xi = 1.0 / xi
        width = tp + sp
        pL = inv_xi / area
        pM = width / area
        left = U < pL
        mid = (U >= pL) & (U < pL + pM)
        u = jnp.where(
            left, -sp + jnp.log(V) / xi,
            jnp.where(mid, -sp + V * width, tp - jnp.log(V) / zeta),
        )
        h = jnp.where(
            left, xi * (u + sp),
            jnp.where(mid, 0.0, -zeta * (u - tp)),
        )
        accept = jnp.log(W) <= GIG._gig_psi(u, env["p"], env["root"]) - h
        return u, accept

    @staticmethod
    def _gig_rvs_boundary(key: jax.Array, p, a, b, n: int) -> jax.Array:
        r"""Exact :math:`a=0` or :math:`b=0`: Gamma, InverseGamma, or off-:math:`\Theta` NaN.

        TDR is defined for :math:`a,b>0`. The small-:math:`z` interior limit
        is still sampled by TDR; this path is only the exact boundary.
        """
        _, gamma, inverse = GIG._domain(p, a, b, jnp)
        shape = jnp.where(gamma | inverse, jnp.abs(p), 1.)
        rate = jnp.where(gamma, a / 2, jnp.where(inverse, b / 2, 1.))
        samples = jax.random.gamma(key, shape, shape=(n,), dtype=jnp.float64)
        return jnp.where(gamma, samples / rate, jnp.where(inverse, rate / samples, jnp.nan))

    @staticmethod
    def _gig_rvs_tdr(key: jax.Array, p, a, b, n: int) -> jax.Array:
        r"""TDR on :math:`w=\log x` for :math:`a,b>0`.

        Envelope tangents at the :math:`e^{-1}` level of the centred log-density
        :math:`\psi`; :func:`jax.lax.while_loop` redraws only unaccepted columns.
        A column that exhausts ``_GIG_TDR_MAX_ROUNDS`` is NaN, never a reject.
        """
        env = GIG._gig_tdr_setup(p, a, b)

        def cond(state):
            _key, done, _u, i = state
            return (~done.all()) & (i < _GIG_TDR_MAX_ROUNDS)

        def body(state):
            key, done, u_out, i = state
            key, sub = jax.random.split(key)
            u, accept = GIG._gig_tdr_propose(sub, env, n)
            u_out = jnp.where(done, u_out, jnp.where(accept, u, u_out))
            return key, done | accept, u_out, i + 1

        u0 = jnp.zeros((n,), dtype=jnp.float64)
        done0 = jnp.zeros((n,), dtype=bool)
        i0 = jnp.asarray(0, dtype=jnp.int32)
        _, done, u, _ = jax.lax.while_loop(cond, body, (key, done0, u0, i0))
        u = jnp.where(done, u, jnp.nan)
        return jnp.exp(env["w0"] + u)

    @staticmethod
    @partial(jax.jit, static_argnames=("n",))
    def _gig_rvs_devroye(key: jax.Array, p, a, b, n: int) -> jax.Array:
        r"""Sample *n* :math:`\mathrm{GIG}(p, a, b)` variates via TDR on :math:`w=\log x`.

        Interior :math:`a,b>0` uses Devroye TDR (acceptance at least
        :math:`e^{-1}`). Exact :math:`a=0` or :math:`b=0` dispatches to
        :math:`\mathrm{Gamma}(p,a/2)` / :math:`\mathrm{InvGamma}(-p,b/2)`
        (or NaN off :math:`\Theta`).

        ``n`` is static. An eager call reuses this compiled loop when ``n``
        and the argument signature match.
        """
        p = jnp.asarray(p, dtype=jnp.float64)
        a = jnp.asarray(a, dtype=jnp.float64)
        b = jnp.asarray(b, dtype=jnp.float64)
        interior, _, _ = GIG._domain(p, a, b, jnp)
        return jax.lax.cond(
            interior,
            lambda _: GIG._gig_rvs_tdr(key, p, a, b, n),
            lambda _: GIG._gig_rvs_boundary(key, p, a, b, n),
            None,
        )

    def mode(self) -> jax.Array:
        r"""Return the nonnegative mode of the density of :math:`X`.

        In the interior it solves :math:`a x^2-2(p-1)x-b=0`. At
        :math:`b=0` the Gamma mode is :math:`2(p-1)/a` for :math:`p>1`
        and zero otherwise. At :math:`a=0` the inverse-gamma mode is
        :math:`b/(2(1-p))`. At :math:`p=1, b=0` the inward slope in
        :math:`b` is infinite and the shape derivative is undefined.
        """
        p, a, b = self.p, self.a, self.b
        interior, gamma, inverse = self._domain(p, a, b, jnp)
        valid = interior | gamma | inverse
        q = p - 1.
        endpoint = gamma & (q == 0)
        # Freeze the scale so the rate product retains both inward derivatives.
        scale = jax.lax.stop_gradient(jnp.maximum(jnp.abs(q), jnp.sqrt(a) * jnp.sqrt(b)))
        scale = jnp.where(valid & ~endpoint, scale, 1.)
        r = scale * jnp.sqrt(jnp.where(endpoint, 1., (q / scale)**2 + (a / scale) * (b / scale)))
        numerator = jnp.where(q < 0, b, q + r)
        denominator = jnp.where(q < 0, r - q, a)
        # Center at one before JAX squares the denominator in the quotient rule.
        unit = jax.lax.stop_gradient(denominator)
        mode = (numerator / unit) / (1. + (denominator - unit) / unit)
        cusp = jnp.sqrt(jnp.where(endpoint, b, 1.)) / jnp.sqrt(jnp.where(endpoint, a, 1.))
        return jnp.where(valid, jnp.where(endpoint, cusp, mode), jnp.nan)

    def cdf(self, x: jax.Array) -> jax.Array:
        r"""Return :math:`F(x) = P(X \le x)`.

        Use the Gamma or inverse-gamma CDF on an exact face. For
        :math:`a,b>0` integrate the centered density of :math:`\log X`
        on the PINV grid. At a zero rate the inward slope is finite
        for :math:`|p|>1` and the inward curvature for :math:`|p|>2`
        at finite positive :math:`x`. See :doc:`/user_guide/cdf_ppf`.
        """
        return self._cdf_or_ppf(jnp.asarray(x, dtype=jnp.float64), inverse=False)

    def ppf(self, q: jax.Array) -> jax.Array:
        r"""Return :math:`F^{-1}(q)` for :math:`0<q<1`.

        For a representable positive quantile the inward derivatives
        have the same existence thresholds as :meth:`cdf`.
        """
        return self._cdf_or_ppf(jnp.asarray(q, dtype=jnp.float64), inverse=True)

    def quantile_table(self) -> QuantileTable:
        r"""Build a reusable PINV table for :math:`a,b>0`.

        The grid is centered at the mode of :math:`\log X` with width
        set by the local curvature. The normalizing constant cancels.
        """
        p, a, b = self.p, self.a, self.b
        z = jnp.sqrt(a) * jnp.sqrt(b)
        w0 = self._gig_log_mode(p, a, b)
        root, _ = self._gig_envelope(p, z, jnp)
        u_grid, x_grid = build_pinv_table(
            lambda u: self._gig_psi(u, p, root), 0.,
            scale=jax.lax.rsqrt(jnp.hypot(p, z)), x_of_w=lambda u: jnp.exp(w0 + u),
            n_grid=GIG_PINV_NODES,
        )
        return QuantileTable(u_grid=u_grid, x_grid=x_grid)

    @partial(jax.jit, static_argnames=("inverse",))
    def _cdf_or_ppf(self, argument: jax.Array, *, inverse: bool) -> jax.Array:
        """Dispatch on the supplied law before building a numerical table."""
        p, a, b = self.p, self.a, self.b
        interior, gamma, inverse_gamma = self._domain(p, a, b, jnp)

        def interpolate():
            table = self.quantile_table()
            return table.ppf(argument) if inverse else table.cdf(argument)

        def boundary():
            shape = jnp.where(gamma, p, jnp.where(inverse_gamma, -p, 1.))
            rate = jnp.where(gamma, a / 2., jnp.where(inverse_gamma, b / 2., 1.))
            normal = jnp.where(gamma, b, jnp.where(inverse_gamma, a, 0.))
            value = GIG._face_cdf_or_ppf(shape, rate, normal, gamma, argument, inverse)
            return jnp.where(gamma | inverse_gamma, value, jnp.nan)

        return jax.lax.cond(interior, interpolate, boundary)

    @staticmethod
    @partial(jax.custom_jvp, nondiff_argnums=(5,))
    def _face_cdf_or_ppf(shape, rate, normal, gamma, argument, inverse):
        """Evaluate the exact face without forming any derivative coefficients."""
        if inverse:
            log_y = _log_gammaincinv(shape, argument, upper=~gamma, with_shape_grad=False) - jnp.log(rate)
            return jnp.exp(jnp.where(gamma, log_y, -log_y))

        active, _, _, _, log_z, z, _ = GIG._face_coordinates(shape, rate, gamma, argument)
        cdf = jnp.where(gamma, jax.scipy.special.gammainc(shape, z),
                        jax.scipy.special.gammaincc(shape, z))
        tiny = z < jnp.finfo(z.dtype).tiny
        log_p = jnp.where(tiny, shape * log_z - jax.scipy.special.gammaln(shape + 1.), 0.)
        tail = jnp.where(gamma, jnp.exp(log_p), -jnp.expm1(log_p))
        cdf = jnp.where(tiny, tail, cdf)
        cdf = jnp.where(jnp.isposinf(z), gamma.astype(cdf.dtype), cdf)
        return jnp.where(active, cdf, jnp.isposinf(argument).astype(cdf.dtype))

    @staticmethod
    def _face_dot(row, tangents, rate):
        """Scale the rate direction before contraction so the PPF never forms x / rate.

        The Hessian uses the same local scale on both axes. Hold that scale
        fixed when differentiating the contraction.
        """
        dh, dr, dc, _, dt = tangents
        dr = dr / jax.lax.stop_gradient(rate)
        return sum(GIG._scale(coefficient, tangent)
                   for coefficient, tangent in zip(row, (dh, dr, dc, dt), strict=True))

    @staticmethod
    @_face_cdf_or_ppf.__func__.defjvp
    def _face_cdf_or_ppf_jvp(inverse, primals, tangents):
        """Keep a divergent curvature separate so a zero cotangent can annihilate it."""
        value, gradient = GIG._face_linearization(*primals, inverse)
        h, r, c, gamma, argument = primals
        x = value if inverse else argument
        pole = (h > 1.) & (h <= 2.) & ((x > 0.) | _positive_subnormal(x)) & jnp.isfinite(x)
        sign = jnp.where(gamma, 1., -1.)
        curvature = jnp.where(pole, (-sign if inverse else sign) * jnp.inf, 0.)
        return value, GIG._face_dot(gradient, tangents, r) + GIG._scale(curvature, tangents[2], c)

    @staticmethod
    def _face_coordinates(shape, rate, gamma, x):
        r"""Return coordinates for the unit-rate Gamma variate :math:`Z=r X^s`.

        Recover log X from the significand when arithmetic flushes X to zero.
        If Z itself underflows, the relative error in the leading term
        :math:`P(h,Z) \sim Z^h/\Gamma(h+1)` is at most :math:`e^Z-1`.
        """
        subnormal = _positive_subnormal(x)
        active = ((x > 0.) | subnormal) & jnp.isfinite(x)
        x = jnp.where(active, x, 1.)
        s = jnp.where(gamma, 1., -1.)
        info = np.finfo(float)
        log_sub = jnp.log(x.view(jnp.int64).astype(x.dtype)) + (info.minexp - info.nmant) * np.log(2.)
        log_x = jnp.where(subnormal, log_sub, jnp.log(x))
        log_z = jnp.log(rate) + s * log_x
        z = jnp.where(gamma, rate * x, rate / x)
        z = jnp.where(subnormal, jnp.exp(log_z), z)
        log_mass = shape * log_z - z - jax.scipy.special.gammaln(shape)
        return active, x, s, log_x, log_z, z, log_mass

    @staticmethod
    @partial(jax.custom_jvp, nondiff_argnums=(5,))
    def _face_linearization(shape, rate, normal, gamma, argument, inverse):
        r"""Differentiate the Gamma law along the face and the tilt :math:`e^{-c/(2Y)}` inward.

        Here :math:`Y=X^s`, where :math:`s=1` on the Gamma face and
        :math:`s=-1` on the inverse-Gamma face. Use the implicit quantile
        derivative for the PPF, with scale factors combined before exponentiation.
        """
        value = GIG._face_cdf_or_ppf(shape, rate, normal, gamma, argument, inverse)
        active, x, s, log_x, log_z, z, log_mass = GIG._face_coordinates(
            shape, rate, gamma, value if inverse else argument)
        shape, z = jnp.broadcast_arrays(shape, z)
        u = jnp.where(shape > 1., shape - 1., 1.)
        tiny = z < jnp.finfo(z.dtype).tiny
        small_score = log_z - jax.scipy.special.digamma(shape + 1.)
        if inverse:
            safe = jnp.where(tiny, 1., z)
            slope = jax.lax.random_gamma_grad(shape, safe) / safe
            dh = s * x * jnp.where(tiny, -small_score / shape, slope)
            dr = -s * x
            dc = s * jnp.exp((1. - s) * log_x - jnp.log(2. * u))
            dt = jnp.exp(log_x - log_mass)
        else:
            dh = s * jnp.where(tiny, jnp.exp(log_mass) / shape * small_score,
                               jax.lax.igamma_grad_a(shape, z))
            dh = jnp.where(jnp.isposinf(z), 0., dh)
            dr = s * jnp.exp(log_mass)
            dc = -s * jnp.exp(log_mass - s * log_x - jnp.log(2. * u))
            dt = jnp.exp(log_mass - log_x)
        dc = jnp.where(shape > 1., dc, (s if inverse else -s) * jnp.inf)
        return value, tuple(jnp.where(active, d, 0.) for d in (dh, dr, dc, dt))

    @staticmethod
    def _gamma_shape_curvature(h, log_z, z):
        r"""Evaluate :math:`P_{hh}(h,z)/(z^h e^{-z}/\Gamma(h))` in the nearer tail.

        In log coordinates the integrand is the centered log score squared
        minus its variance, times the density relative to the endpoint.
        Shift small shapes by :math:`P(h,z)=P(h+1,z)+z^h e^{-z}/\Gamma(h+1)`.
        """
        shift = (h < 1.) & (z < 1.)
        a = jnp.where(shift, h + 1., h)
        score = log_z - jax.scipy.special.digamma(a)
        variance = jax.scipy.special.polygamma(1, a)
        side = jnp.where(z > a, 1., -1.)
        scale = 1. / (jnp.abs(z - a) + jnp.sqrt(z))
        nodes, weights = np.polynomial.legendre.leggauss(GIG_SHAPE_QUAD_NODES)
        u = (side * scale)[..., None] * ((1. + nodes) / (1. - nodes))
        density = jnp.exp(a * u - z[..., None] * jnp.expm1(u))
        moment = (score[..., None] + u)**2 - variance
        integral = -side * scale * jnp.sum(
            density * moment * (2. * weights / (1. - nodes)**2), axis=-1)
        return jnp.where(shift, (z * integral + score**2 - variance) / h, integral)

    @staticmethod
    @_face_linearization.__func__.defjvp
    def _face_linearization_jvp(inverse, primals, tangents):
        """Contract the symmetric Hessian in the same coordinates as the first JVP."""
        h, r, _, gamma, argument = primals
        value, grad = GIG._face_linearization(*primals, inverse)
        active, x, s, log_x, log_z, z, log_mass = GIG._face_coordinates(
            h, r, gamma, value if inverse else argument)
        active = active & jnp.isfinite(z)
        z = jnp.where(active, z, 1.)
        dh, dr, dc, dt = grad
        dc = jnp.where(h > 1., dc, 0.)
        u = jnp.where(h > 1., h - 1., 1.)
        v = jnp.where(h > 2., h - 2., 1.)
        score = log_z - jax.scipy.special.digamma(h)
        k = h - z
        exponential = gamma & (h == 1.)
        shape_curve = GIG._gamma_shape_curvature(h, log_z, z)
        if inverse:
            a = s * dh / x
            hh = x * (a**2 - s * (shape_curve + 2. * score * a + k * a**2))
            hr = -s * dh
            ht = dt * ((s - k) * a - score)
            rr = jnp.where(gamma, -2. * dr, 0.)
            rt = -s * dt
            tt = jnp.where(exponential, jnp.exp(2. * z - jnp.log(r)),
                           (1. - s * k) * jnp.exp(log_x - 2. * log_mass))
            hc = dc * ((s - 1.) * a - 1. / u)
            rc = jnp.where(gamma, 0., 2. * dc)
            ct = jnp.where(gamma, 0., -jnp.exp(2. * log_x - log_mass - jnp.log(u)))
            cc = -dc * (.5 * (jnp.where(gamma, 1. / x, x) + r / u) / v
                        + jnp.where(gamma, 0., x / u))
        else:
            hh = s * jnp.exp(log_mass) * shape_curve
            hr = dr * score
            ht = dt * score
            rr = dr * (k - 1.)
            rt = dt * k
            tt = jnp.where(exponential, -jnp.exp(2. * jnp.log(r) - z),
                           (s * k - 1.) * jnp.exp(log_mass - 2. * log_x))
            hc = dc * (score - 1. / u)
            rc = dc * k
            ct = (z - u) * jnp.exp(log_mass - (s + 1.) * log_x - jnp.log(2. * u))
            cc = s * jnp.exp(log_mass - 2. * s * log_x - jnp.log(4. * v)) * (
                1. + (z / u) * ((3. - h) / u))
        cc = jnp.where(h > 2., cc, 0.)
        rows = ((hh, hr, hc, ht), (hr, rr, rc, rt), (hc, rc, cc, ct), (ht, rt, ct, tt))
        change = tuple(jnp.where(active, GIG._face_dot(row, tangents, r), 0.) for row in rows)
        return (value, grad), (GIG._face_dot(grad, tangents, r), change)

    @partial(jax.jit, static_argnames=("n",))
    def _gig_rvs_pinv(self, n, seed):
        interior, _, _ = self._domain(self.p, self.a, self.b, jnp)
        return jax.lax.cond(
            interior, lambda: self.quantile_table().rvs(n, seed=seed),
            lambda: self._gig_rvs_boundary(jax.random.PRNGKey(seed), self.p, self.a, self.b, n),
        )

    def _gig_rvs_scipy(self, n, seed):
        """Keep SciPy sampling on the CPU, including the log-coordinate envelope."""
        from scipy import stats
        from scipy.stats.sampling import RatioUniforms

        p, a, b = float(self.p), float(self.a), float(self.b)
        interior, gamma, inverse = self._domain(p, a, b, np)
        if gamma:
            return stats.gamma.rvs(p, scale=2. / a, size=n, random_state=seed)
        if inverse:
            return stats.invgamma.rvs(-p, scale=b / 2., size=n, random_state=seed)
        if not interior:
            return np.full(n, np.nan)

        z = np.sqrt(a) * np.sqrt(b)
        if np.finfo(float).eps <= z <= 1. / np.finfo(float).eps:
            scale = np.exp(.5 * (np.log(b) - np.log(a)))
            return stats.geninvgauss.rvs(p, z, scale=scale, size=n, random_state=seed)

        root, width = self._gig_envelope(p, z, np)

        def density(u):
            with np.errstate(over="ignore"):
                return np.exp(self._gig_psi(u, p, root, np))

        sampler = RatioUniforms(density, umax=1., vmin=-width, vmax=width, random_state=seed)
        return np.exp(self._gig_log_mode(p, a, b, np) + sampler.rvs(n))

    def rvs(
        self, n: int, seed: int = 42, method: str = "devroye",
    ) -> jax.Array:
        r"""Sample *n* observations from :math:`\mathrm{GIG}(p, a, b)`.

        Parameters
        ----------
        n : int
            Sample size.
        seed : int
            Integer seed for JAX PRNG (or ``scipy`` ``random_state`` for ``'scipy'``).
        method : str
            Sampling algorithm:

            * ``'devroye'`` (default) — Transformed density rejection (TDR) on
              :math:`\log(x)`, pure JAX, no Bessel functions.
            * ``'pinv'`` — Numerical inverse CDF in JAX.
            * ``'scipy'`` — CPU sampling with ``scipy.stats.geninvgauss``
              or SciPy's ratio of uniforms in log coordinates for extreme rates.

        Notes
        -----
        All methods use the corresponding Gamma or inverse-gamma law on
        an exact face and return NaNs for invalid parameters.
        """
        if method == "devroye":
            key = jax.random.PRNGKey(seed)
            return self._gig_rvs_devroye(key, self.p, self.a, self.b, operator.index(n))

        if method == "pinv":
            return self._gig_rvs_pinv(operator.index(n), seed)

        if method == "scipy":
            return jnp.asarray(self._gig_rvs_scipy(operator.index(n), seed), dtype=jnp.float64)

        raise ValueError(f"Unknown rvs method: {method!r}")

    # ------------------------------------------------------------------
    # KL projection onto special-case sub-families
    # ------------------------------------------------------------------

    def to_gamma(self):
        r"""KL projection onto the :class:`Gamma` family.

        Minimises :math:`D_{\mathrm{KL}}(\mathrm{GIG}\,\|\,q)` over
        :math:`q \in \mathrm{Gamma}` by matching the Gamma sufficient
        statistics under the source GIG:
        :math:`E_{q^*}[\log X] = \eta_1,\; E_{q^*}[X] = \eta_3`. Solved via
        :meth:`Gamma.from_expectation`.
        """
        from normix.distributions.gamma import Gamma
        moments = _unpack_gig_eta(self.expectation_params())
        return Gamma.from_expectation(jnp.array([moments["E_log_Y"], moments["E_Y"]]))

    def to_inverse_gamma(self):
        r"""KL projection onto the :class:`InverseGamma` family.

        Matches :math:`E[-1/X] = -\eta_2,\; E[\log X] = \eta_1`.
        """
        from normix.distributions.inverse_gamma import InverseGamma
        moments = _unpack_gig_eta(self.expectation_params())
        return InverseGamma.from_expectation(jnp.array([-moments["E_inv_Y"], moments["E_log_Y"]]))

    def to_inverse_gaussian(self):
        r"""KL projection onto the :class:`InverseGaussian` family.

        Matches :math:`E[X] = \eta_3,\; E[1/X] = \eta_2`. The closed form
        :math:`\lambda = 1/(\eta_2 - 1/\eta_3)` is well-defined whenever
        :math:`\eta_2 > 1/\eta_3` (Jensen, true for every non-degenerate
        GIG). :meth:`InverseGaussian.from_expectation` rejects equality.
        """
        from normix.distributions.inverse_gaussian import InverseGaussian
        moments = _unpack_gig_eta(self.expectation_params())
        return InverseGaussian.from_expectation(jnp.array([moments["E_Y"], moments["E_inv_Y"]]))

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_natural(cls, theta: jax.Array) -> "GeneralizedInverseGaussian":
        """Convert natural parameters, rejecting positive rate coordinates.

        Zero rate coordinates retain the Gamma and InverseGamma limits.
        The runtime check supports ``jit``, ``vmap``, and differentiation.
        """
        theta = jnp.asarray(theta, dtype=jnp.float64)
        # No tolerance: solver bounds and positive rescaling preserve nonpositive rates.
        theta = eqx.error_if(
            theta, jnp.any(_positive_subnormal(jnp.abs(theta[1:])) | (theta[1:] > 0.0)),
            "GIG.from_natural requires nonpositive, non-subnormal rate coordinates",
        )
        return cls._from_natural_unchecked(theta)

    @classmethod
    def _from_natural_unchecked(cls, theta: jax.Array) -> "GeneralizedInverseGaussian":
        """Convert validated natural coordinates to the stored shape and rates."""
        return cls._from_shifted_natural(theta.at[0].add(1.))

    @classmethod
    def _from_shifted_natural(cls, theta: jax.Array) -> "GeneralizedInverseGaussian":
        """Convert validated or solver-bounded (p, -b/2, -a/2), including NaN failures.

        Carrying p directly preserves the inverse-Gamma shape near one.
        Positive rescaling preserves the rate bounds. This path keeps
        expectation inversion free of callbacks.
        """
        law = object.__new__(cls)
        object.__setattr__(law, 'p', theta[0])
        object.__setattr__(law, 'a', -2. * theta[2])
        object.__setattr__(law, 'b', -2. * theta[1])
        return law

    @classmethod
    def from_expectation(
        cls,
        eta: jax.Array,
        *,
        theta0: Optional[jax.Array] = None,
        maxiter: int = 500,
        tol: float = 1e-10,
        backend: str = "jax",
        method: str = "newton",
        verbose: int = 0,
        return_info: bool = False,
        require_match: bool = False,
    ) -> GeneralizedInverseGaussian | tuple[GeneralizedInverseGaussian, ExpectationInfo]:
        r"""
        Project target moments onto the GIG family, including its two faces.

        Rescaling balances the forward and inverse target moments before
        optimization, reducing sensitivity to the units of :math:`X`.

        The target layout is :math:`\eta=(\ell,m_-,m_+)`, with
        :math:`\ell=E[\log X]`, :math:`m_-=E[1/X]`, and :math:`m_+=E[X]`.
        Entries must be finite, :math:`m_-,m_+>0`, :math:`m_-m_+>1`, and
        :math:`-\log m_-<\ell<\log m_+`. Equality is rejected as a
        degenerate point-mass boundary. These necessary conditions do not
        guarantee an interior GIG solution. Gamma/InverseGamma limits with
        finite moments can satisfy all inequalities strictly.

        Parameters
        ----------
        theta0 : jax.Array, optional
            Warm-start point. If ``None``, uses the selected JAX method
            with multiple starts, or multi-start L-BFGS-B on the CPU backend,
            with InverseGaussian/Gamma/InverseGamma seeds. JAX stops at the
            first finite converged solve, starting with the interior
            inverse-Gaussian seed.
        backend : str
            ``'jax'`` (default): supports ``jit``, forward and reverse
            AD through the free Hessian block. Strictly active coordinates
            have zero derivatives. Switches, singular free blocks and
            failed solves have NaN derivatives.
            ``'cpu'``: eager-only optimization, without JAX AD.
        method : str
            ``'newton'``, ``'lbfgs'``, or ``'bfgs'``.

        return_info : bool
            Return a pair of the model and :class:`~normix.exponential_family.ExpectationInfo`.
            Diagnostics describe the projection before strict rejection.
        require_match : bool
            Require all three moments to match within ``tol`` plus roundoff.
            Use absolute error for the log moment and relative error for
            the other two. Keep both flags static when using ``jit``.

        Raises
        ------
        ValueError
            An eager target violates a necessary moment condition or fails
            the strict match check. Under JAX tracing either returns a NaN
            model with NaN derivatives.
        SolverDidNotConverge
            The solve did not converge. Under ``jit`` the natural
            parameters are NaN instead of a silent model.
        """
        _check_backend(backend)
        eta = jnp.asarray(eta, dtype=jnp.float64)
        if method not in ("newton", "lbfgs", "bfgs"):
            raise ValueError(f"Unknown method {method!r}. Choose 'newton', 'lbfgs', 'bfgs'.")
        if eta.shape != (3,):
            raise ValueError("GIG.from_expectation requires three target moments")
        if theta0 is not None:
            theta0 = jnp.asarray(theta0, dtype=eta.dtype)
        conditions = cls._expectation_conditions(eta)
        traced = any(isinstance(x, jax.core.Tracer) for x in (eta, theta0, conditions, tol))
        kwargs = dict(theta0=theta0, maxiter=maxiter, tol=tol, backend=backend,
                      method=method, verbose=verbose, require_match=require_match, traced=traced)
        if not traced:
            requirements = (
                "finite entries", "E[1/X] > 0", "E[X] > 0",
                "E[X] * E[1/X] > 1", "-log(E[1/X]) < E[log X]",
                "E[log X] < log(E[X])",
            )
            for satisfied, requirement in zip(np.asarray(conditions), requirements, strict=True):
                if not satisfied:
                    raise ValueError(f"GIG.from_expectation requires {requirement}")
            result = cls._project_expectation(eta, **kwargs)
        else:
            def invalid(target):
                nan = jnp.full_like(target, jnp.nan)
                info = ExpectationInfo(False, False, nan, jnp.nan, jnp.zeros_like(target, dtype=bool))
                return cls._from_shifted_natural(nan * target), info

            valid = jnp.all(conditions)
            result = jax.lax.cond(
                valid, lambda target: cls._project_expectation(target, valid=valid, **kwargs), invalid, eta,
            )
        return result if return_info else result[0]

    @staticmethod
    @jax.jit
    def _expectation_conditions(eta: jax.Array) -> jax.Array:
        """Return the necessary moment conditions in validation order."""
        moments = _unpack_gig_eta(eta)
        ell, m_minus, m_plus = moments["E_log_Y"], moments["E_inv_Y"], moments["E_Y"]
        return jnp.array([
            jnp.all(jnp.isfinite(eta)),
            m_minus > 0.0,
            m_plus > 0.0,
            m_minus * m_plus > 1.0,
            ell > -jnp.log(m_minus),
            ell < jnp.log(m_plus),
        ])

    @staticmethod
    @jax.jit
    def _projection_faces(eta, k, rounding):
        r"""Compare each Jensen gap with :math:`\log k-\psi_0(k)`.

        On the Gamma face the fitted reciprocal mean cannot exceed
        the target. This requires shape at least :math:`k=m_-m_+/(m_-m_+-1)`.
        Apply the same test to the reciprocal law for the other face.
        """
        from normix.distributions.gamma import Gamma

        ell, m_minus, m_plus = eta
        threshold = -Gamma._expected_log(k, k, jnp, jax.scipy.special.digamma)
        gaps = jnp.array([jnp.log(m_plus) - ell, jnp.log(m_minus) + ell])
        margin = threshold - gaps
        candidates = margin >= -rounding
        faces = candidates & ~jnp.all(candidates)
        return faces, jnp.any(faces & (margin > rounding))

    @staticmethod
    @jax.jit
    def _projection_info(eta, theta, fitted, solved, faces, tol, rounding) -> ExpectationInfo:
        """Check KKT conditions and matching in original units in one dispatch."""
        active = jnp.array([False, faces[0], faces[1]])
        residual = fitted - eta
        free = jnp.where(active, 0., residual)
        scale = eta.at[0].set(1.)
        limit = (jnp.maximum(tol, BREGMAN_INVERT_ATOL) + rounding) * scale
        converged = (solved & jnp.all(jnp.isfinite(theta)) & jnp.all(jnp.isfinite(residual))
                     & jnp.all(jnp.abs(free) <= limit) & jnp.all(residual <= limit))
        matched = converged & jnp.all(jnp.abs(residual) <= (tol + rounding) * scale)
        return ExpectationInfo(converged, matched, residual, jnp.max(jnp.abs(free)), active)

    @classmethod
    def _project_expectation(cls, target, *, backend, theta0, tol, require_match, traced, valid=True, **kwargs):
        from normix.distributions.gamma import Gamma

        eta = jax.lax.stop_gradient(target)
        product = eta[1] * eta[2]
        k = 1. + 1. / (product - 1.)
        eps = jnp.finfo(eta.dtype).eps
        rounding = 16 * eps * (1. + jnp.abs(eta[0]))
        faces, stable = cls._projection_faces(eta, k, rounding)

        def on_face():
            r"""At the optimum, :math:`|d\log m_{\rm blocked}/d(\log h-\psi_0(h))|\le 2m_-m_+`."""
            gamma = faces[0]
            pair = jnp.array([jnp.where(gamma, eta[0], -eta[0]), jnp.where(gamma, eta[2], eta[1])])
            shape_tol = jnp.clip(0.5 * jnp.minimum(tol, rounding) / product, eps, GAMMA_NEWTON_TOL)
            shape, _ = Gamma._params_from_expectation(pair, backend, tol=shape_tol)
            shape = jnp.where(stable, shape, k)
            rate = shape / pair[1]
            theta = jnp.where(gamma, jnp.array([shape, 0., -rate]),
                              jnp.array([-shape, -rate, 0.]))
            return theta, jnp.asarray(shape > 1.)

        def inside():
            """Under vmap both branches execute. Give discarded lanes an easy symmetric interior solve."""
            moments, start = eta, theta0
            if traced:
                use = valid & ~jnp.any(faces)
                moments = jnp.where(use, eta, jnp.array([0., 2., 2.]))
                if theta0 is not None:
                    start = jnp.where(use, theta0, jnp.array([-1., -.5, -.5]))
            return cls._from_expectation_unchecked(moments, theta0=start, backend=backend, tol=tol, **kwargs)

        if isinstance(faces, jax.core.Tracer):
            theta, solved = jax.lax.cond(jnp.any(faces), on_face, inside)
        else:
            theta, solved = on_face() if bool(jnp.any(faces)) else inside()

        fitted = cls._from_shifted_natural(theta).expectation_params(backend)
        info = cls._projection_info(eta, theta, fitted, solved, faces, tol, rounding)
        theta = _require_solved_theta(theta, info.converged, grad_norm=info.kkt_residual, traced=traced)
        if require_match:
            if not traced and not bool(info.moment_matched):
                raise ValueError("GIG projection does not match all target moments within tolerance")
            theta = jnp.where(info.moment_matched, theta, jnp.nan)
        if backend == "jax":
            theta = cls._implicit_natural_params(
                target, theta, active_bounds=info.active_bounds & stable,
                hessian_fn=lambda t: cls._from_shifted_natural(t).fisher_information(),
            )
        return cls._from_shifted_natural(theta), info

    @classmethod
    def _from_expectation_unchecked(
        cls,
        eta: jax.Array,
        *,
        theta0: Optional[jax.Array] = None,
        maxiter: int = 500,
        tol: float = 1e-10,
        backend: str = "jax",
        method: str = "newton",
        verbose: int = 0,
    ) -> tuple[jax.Array, jax.Array]:
        """Solve on stopped inputs and return (p, -b/2, -a/2) in original units."""
        moments = _unpack_gig_eta(eta)
        ell, m_minus, m_plus = moments["E_log_Y"], moments["E_inv_Y"], moments["E_Y"]

        s = jnp.sqrt(m_minus) / jnp.sqrt(m_plus)
        geom = jnp.sqrt(m_minus) * jnp.sqrt(m_plus)
        eta_scaled = _pack_gig_eta(
            E_log_Y=ell + jnp.log(s), E_inv_Y=geom, E_Y=geom,
        )

        _GIG_BOUNDS = cls._theta_bounds()

        # Select triad functions for the chosen backend
        if backend == "cpu":
            f = cls._log_partition_cpu
            grad_fn = cls._grad_log_partition_cpu
            hess_fn = cls._hessian_log_partition_cpu
        else:
            f = cls._log_partition_from_theta
            grad_fn = cls._grad_log_partition
            hess_fn = cls._hessian_log_partition

        if theta0 is not None:
            theta0 = jax.lax.stop_gradient(theta0)
            theta0_scaled = jnp.array([theta0[0],
                                       theta0[1] * s,
                                       theta0[2] / s])
            theta0_scaled = theta0_scaled.at[1].set(
                jnp.minimum(theta0_scaled[1], GIG_INIT_RATE_THETA_MAX))
            theta0_scaled = theta0_scaled.at[2].set(
                jnp.minimum(theta0_scaled[2], GIG_INIT_RATE_THETA_MAX))

            if backend == "jax" and method == "newton" and verbose <= 0 and not isinstance(tol, jax.core.Tracer):
                theta_scaled, _, _, converged = _gig_jax_newton_jit(
                    eta_scaled, theta0_scaled,
                    max_steps=int(maxiter), tol=float(tol),
                )
            else:
                solver_kwargs: dict = {
                    "bounds": _GIG_BOUNDS,
                    "max_steps": maxiter,
                    "tol": tol,
                    "grad_fn": grad_fn,
                    "hess_fn": hess_fn,
                }

                result = solve_bregman(
                    f, eta_scaled, theta0_scaled,
                    backend=backend, method=method, verbose=verbose,
                    **solver_kwargs,
                )
                theta_scaled = result.theta
                converged = result.converged
        elif backend == "jax":
            theta_scaled, grad_norm, converged, _ = cls._jax_cold_start(
                eta_scaled, maxiter=maxiter, tol=tol, method=method,
            )
            if verbose >= 1 and not isinstance(grad_norm, jax.core.Tracer):
                status = "converged" if bool(converged) else "NOT converged"
                print(f"GIG cold start [jax/{method}]: {status}, |grad|={float(grad_norm):.2e}")
        else:
            result = solve_bregman_multistart(
                cls._log_partition_cpu, eta_scaled, cls._initial_guesses(eta_scaled),
                backend="cpu", method="lbfgs",
                bounds=_GIG_BOUNDS, max_steps=maxiter, tol=tol,
                grad_fn=cls._grad_log_partition_cpu,
                verbose=verbose,
            )
            theta_scaled, converged = result.theta, result.converged

        theta = jnp.array([theta_scaled[0] + 1.,
                           theta_scaled[1] / s,
                           s * theta_scaled[2]])
        return theta, jnp.asarray(converged)

    @classmethod
    def _theta_bounds(cls):
        # θ₁ unbounded, θ₂ ≤ 0, θ₃ ≤ 0
        lower = jnp.array([-jnp.inf, -jnp.inf, -jnp.inf])
        upper = jnp.array([jnp.inf, 0.0, 0.0])
        return (lower, upper)

    @classmethod
    @partial(jax.jit, static_argnames=("cls", "maxiter", "method"))
    def _jax_cold_start(cls, eta_scaled: jax.Array, *, maxiter: int, tol: float, method: str):
        """Compile seed generation and inversion with fixed GIG rate bounds."""
        result = solve_bregman_multistart(
            cls._log_partition_from_theta, eta_scaled,
            cls._initial_guesses(eta_scaled),
            method=method, bounds=cls._theta_bounds(), max_steps=maxiter, tol=tol,
            grad_fn=cls._grad_log_partition, hess_fn=cls._hessian_log_partition,
        )
        return result.theta, result.grad_norm, result.converged, result.num_steps

    @staticmethod
    @jax.jit
    def _initial_guesses(eta_scaled: jax.Array) -> jax.Array:
        """
        Multi-start initial guesses for the scaled GIG problem.

        Tries the interior InverseGaussian seed before the Gamma and
        InverseGamma boundary seeds and their perturbed copies.
        Rate coordinates are clamped to ``GIG_INIT_RATE_THETA_MAX`` for both backends.
        """
        from normix.distributions.gamma import Gamma
        from normix.distributions.inverse_gaussian import InverseGaussian

        moments = _unpack_gig_eta(eta_scaled)
        eps = GIG_THETA_PERTURB
        alpha, beta = Gamma._params_from_expectation(jnp.array([moments["E_log_Y"], moments["E_Y"]]))
        alpha_inv, beta_inv = Gamma._params_from_expectation(jnp.array([-moments["E_log_Y"], moments["E_inv_Y"]]))
        mu, lam = InverseGaussian._params_from_expectation(jnp.array([moments["E_Y"], moments["E_inv_Y"]]))
        starting_points = jnp.array([
            [-1.5, -lam / 2.0, -lam / (2.0 * mu**2)],
            [alpha - 1.0, -eps / 2.0, -beta],
            [-alpha_inv - 1.0, -beta_inv, -eps / 2.0],
        ])
        scales = jnp.array([0.1, 0.5, 2.0, 10.0])
        rates = jnp.minimum(starting_points[:, None, 1:], -eps * scales[None, :, None] / 2.0)
        orders = jnp.broadcast_to(starting_points[:, None, :1], (3, 4, 1))
        perturbed = jnp.concatenate((orders, rates), axis=-1).reshape(-1, 3)
        seeds = jnp.concatenate((starting_points, perturbed))
        return seeds.at[:, 1:].set(jnp.minimum(seeds[:, 1:], GIG_INIT_RATE_THETA_MAX))


_gig_jax_newton_jit = make_jit_newton_solver(
    f=GeneralizedInverseGaussian._log_partition_from_theta,
    grad_fn=GeneralizedInverseGaussian._grad_log_partition,
    hess_fn=GeneralizedInverseGaussian._hessian_log_partition,
    bounds=GeneralizedInverseGaussian._theta_bounds(),
)


# Convenience alias
GIG = GeneralizedInverseGaussian
