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

from normix.utils.bessel import _ab_coeffs, _edge, _log_kve, _eval_quad, _moments_from_weights
from normix.utils.quadrature import DiscreteMeasure
from normix.utils.rvs import QuantileTable, build_pinv_table
from normix.exponential_family import ExponentialFamily, _check_backend
from normix.utils.constants import (
    SCENARIO_QUAD_NODES, SCENARIO_QUAD_PANELS,
    SCENARIO_WINDOW_TILTS, SCENARIO_LOG_Y_MAX,
    BESSEL_WINDOW_TILT, GIG_DEGEN_THRESHOLD, BESSEL_QUAD_LOG_DROP,
    BESSEL_QUAD_NODES, BESSEL_WINDOW_ITERS, BESSEL_WINDOW_HI_MAX,
    THETA_FLOOR, GIG_THETA_PERTURB,
)
from normix.fitting.eta import _pack_gig_eta, _unpack_gig_eta
from normix.fitting.solvers import (
    solve_bregman, solve_bregman_multistart,
    make_jit_newton_solver, _require_solved_theta,
)


_GIG_RVS_TINY64 = jnp.finfo(jnp.float64).tiny
_GIG_TDR_DOUBLE_ITERS = 8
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
        self.a = jnp.asarray(a, dtype=jnp.float64)
        self.b = jnp.asarray(b, dtype=jnp.float64)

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
        r"""Apply a signed slope without contaminating zero projections.

        Represent a signed infinity by two finite factors whose product
        overflows for every nonzero normal input. For a face correction,
        apply one factor to the vanishing rate and split the other across
        the tangent product. This preserves zero in both transpose orders.
        Opposing infinities in a sum have no finite linearization.
        """
        infinite = jnp.isinf(coefficient)
        factor = jnp.where(infinite, jnp.finfo(coefficient.dtype).max, 1.)
        first = jnp.where(infinite, jnp.sign(coefficient) * factor, coefficient)
        if offset is None:
            return (value * first) * factor
        root = jnp.sqrt(factor)
        return ((offset * first) * (value * root)) * root

    @staticmethod
    def _split_slope(x):
        r"""Keep the finite part and the first factor of a signed infinity separate."""
        pole = jnp.isinf(x)
        return jnp.where(pole, 0., x), jnp.where(pole, jnp.copysign(jnp.finfo(x.dtype).max, x), 0.)

    @staticmethod
    def _project_slope(parts, tangents):
        r"""Complete the overflow only after both coordinate projections.

        The two parts have separate JVPs. A finite gradient can have an
        infinite derivative, and a divergent gradient still has a signed
        inward derivative. Multiplying an already infinite derivative by
        a basis vector would lose every orthogonal projection.

        A zero pole factor can have a divergent derivative. Keep the
        reciprocal-precision gain for that derivative, but apply it
        only after multiplying by the pole factor in either AD mode.
        """
        finite, pole = parts
        info = jnp.finfo(pole.dtype)
        scale = jnp.where(pole != 0., info.max, 1. / info.eps)
        result = jnp.zeros_like(finite[..., 0])
        for i, d in enumerate(tangents):
            if not isinstance(d, jax.custom_derivatives.SymbolicZero):
                result += finite[..., i] * d + GIG._project_pole(pole[..., i], scale[..., i], d)
        return result

    @staticmethod
    def _project_pole(pole, scale, d):
        r"""Multiply by the pole factor before the scale in the map and its transpose.

        For pole factor :math:`p` and scale :math:`s`, the symmetric system
        :math:`(y - s p x, x) = (0, d)` has :math:`y = (p d) s`.
        Its explicit inverse keeps the same evaluation order for a
        cotangent. Transposing the product directly would scale the
        cotangent first, which can overflow even when :math:`p=0`.
        """
        def matvec(pair):
            x, y = pair
            return jnp.stack((y - (pole * x) * scale, x))

        def solve(_, pair):
            a, b = pair
            return jnp.stack((b, a + (pole * b) * scale))

        rhs = jnp.stack((jnp.zeros_like(pole), jnp.broadcast_to(d, pole.shape)))
        return jax.lax.custom_linear_solve(matvec, rhs, solve, symmetric=True)[1]

    @staticmethod
    def _natural_direction(dp, da, db):
        return tuple(d if isinstance(d, jax.custom_derivatives.SymbolicZero) else weight * d
                     for d, weight in zip((dp, db, da), (1., -.5, -.5), strict=True))

    @staticmethod
    def _slope_jvp(parts, direction):
        """Project each finite factor before restoring the scale of a pole."""
        def apply(part):
            result = jnp.zeros_like(part[..., 0])
            for i, d in enumerate(direction):
                if not isinstance(d, jax.custom_derivatives.SymbolicZero):
                    result += part[..., i] * jnp.asarray(d)[..., None]
            return result

        return tuple(map(apply, parts))

    @staticmethod
    def _face_fisher(shape, rate, inverse, xp, special):
        r"""Fisher matrix on a Gamma face and its reciprocal image.

        In Gamma order :math:`(\log Z,1/Z,Z)`, the normal natural
        coordinate is :math:`t=-c/2` for the vanishing rate :math:`c`.
        At :math:`t=0`, the coefficients of :math:`t` and :math:`t^2/2`
        are joint cumulants with one and two additional copies of
        :math:`1/Z`. The reciprocal law negates the log statistic and
        exchanges the power statistics.
        """
        h, r = shape, rate
        u = xp.where(h > 1, h - 1, 1.)
        v = xp.where(h > 2, h - 2, 1.)
        reciprocal = r / u
        variance = reciprocal**2 / v
        entries = xp.stack((
            special.polygamma(1, h), xp.where(h > 1, -reciprocal / u, -xp.inf), 1 / r,
            xp.where(h > 2, variance, xp.inf), xp.where(h > 1, -1 / u, -xp.inf), h / r / r,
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
            xp.where(h > 1, 2 * reciprocal / u**2, xp.inf),
            xp.where(h > 2, -variance * decay, -xp.inf),
            xp.where(h > 1, 1 / u**2, xp.inf),
            xp.where(h > 3, third, xp.inf),
            xp.where(h > 2, -2 * reciprocal / u / v, -xp.inf),
            xp.where(h > 1, 0., xp.where(h == 1, -1 / r, -xp.inf)),
        ), axis=-1)
        curvature = xp.stack((
            xp.where(h > 2, variance * (decay**2 + 2 / u**2 + 1 / v**2), xp.inf),
            xp.where(h > 3, -third * (3 / u + 1 / v + 1 / w), -xp.inf),
            xp.where(h > 2, 2 * reciprocal * decay / u / v, xp.inf),
            xp.where(h > 4, variance**2 * (30 * h - 66) / w / xp.where(h > 4, h - 4, 1.), xp.inf),
            xp.where(h > 3, -12 * variance / u / w, -xp.inf),
            xp.where(h > 2, 2 / u**2 / v, xp.where(h > 1, xp.inf, -xp.inf)),
        ), axis=-1)
        return matrix(entries), matrix(slope), matrix(curvature)

    @staticmethod
    def _interior_statistics(p, a, b, xp, fisher, n_nodes):
        r"""Evaluate the centered Bessel quadrature in physical log coordinates.

        For Fisher derivatives, hold :math:`s_i=\log X_i` fixed and tilt
        the weights by :math:`(\theta-\theta_0)^T(T_i-T_0)`. This avoids
        differentiating the two cancelling log-rate shifts at tiny rates.
        A fourth-order window covers two derivatives of the covariance.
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
            p0, z, xp, n_nodes=n_nodes, tilt=4 if fisher else BESSEL_WINDOW_TILT)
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
            def displacement(s, offset):
                return (xp.exp(s[..., None] + xp.maximum(offset, 0.))
                        * xp.sign(offset) * -xp.expm1(-xp.abs(offset)))

            log_w = (log_w + (p - p0)[..., None] * x
                     - .5 * (a - a0)[..., None] * displacement(center, x)
                     - .5 * (b - b0)[..., None] * displacement(-center, -x))
        mean, cov, *_ = _moments_from_weights(
            x, log_w + xp.log(jacobian), combo, kappa, z, u0, xp)
        minus, plus = xp.exp(-center), xp.exp(center)
        if fisher:
            scales = xp.stack((xp.ones_like(center), minus, plus), axis=-1)
            return cov * scales[..., :, None] * scales[..., None, :]
        eta = xp.stack((center + mean[..., 0], minus * (1 + mean[..., 1]),
                        plus * (1 + mean[..., 2])), axis=-1)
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
        wide = xp.any(xp.sqrt(params[1]) * xp.sqrt(params[2]) < GIG_DEGEN_THRESHOLD)
        evaluate = partial(GIG._interior_statistics, xp=xp, fisher=fisher)

        def interior_statistics():
            if xp is np:
                return evaluate(*params, n_nodes=(2 if wide else 1) * BESSEL_QUAD_NODES)
            return jax.lax.cond(wide, partial(evaluate, n_nodes=2 * BESSEL_QUAD_NODES),
                                partial(evaluate, n_nodes=BESSEL_QUAD_NODES), *params)

        face = gamma | inverse
        shape = xp.where(face, xp.abs(p), 5.)
        rate = xp.where(gamma, a / 2, xp.where(inverse, b / 2, 1.))
        if fisher:
            normal = xp.where(gamma, b, xp.where(inverse, a, 0.))
            boundary = GIG._face_fisher(shape, rate, inverse, xp, special)
            if xp is jnp:
                boundary, slope, curvature = boundary
            boundary = xp.where(face[..., None, None], boundary, xp.nan)
        else:
            def boundary_statistics():
                log_rate = xp.log(rate)
                mean_log = special.digamma(shape) - log_rate
                mean = shape / rate
                reciprocal = xp.where(shape > 1, rate / xp.where(shape > 1, shape - 1, 1.), xp.inf)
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
            return matrix, slope, curvature, -.5 * normal, gamma, inverse
        return (xp.where(interior[..., None], inner[0], boundary[0]),
                xp.where(interior, inner[1], boundary[1]))

    @staticmethod
    def _log_partition_and_grad(p, a, b):
        eta, psi, _ = GIG._partition_terms(p, a, b)
        return eta, psi

    @staticmethod
    @jax.custom_jvp
    @jax.jit
    def _partition_terms(p, a, b):
        r"""Return :math:`(\eta,\psi)` in statistic order :math:`(\log X,1/X,X)`."""
        eta, psi = GIG._statistics(p, a, b, jnp)
        return eta, psi, GIG._split_slope(eta)

    @staticmethod
    @partial(_partition_terms.__func__.defjvp, symbolic_zeros=True)
    def _partition_terms_jvp(primals, tangents):
        r"""Apply :math:`(H\,d\theta,\eta^T d\theta)` with separate rate tangents."""
        dp, da, db = tangents
        eta, psi, parts = GIG._partition_terms(*primals)
        fisher = GIG._fisher_terms(*primals, split=True)
        natural = GIG._natural_direction(dp, da, db)
        direction = tuple(
            d if isinstance(d, jax.custom_derivatives.SymbolicZero) else jnp.asarray(d)[..., None]
            for d in natural)
        d_eta = GIG._project_slope(fisher, direction)
        d_psi = GIG._project_slope(parts, natural)
        return (eta, psi, parts), (d_eta, d_psi, GIG._slope_jvp(fisher, natural))

    @staticmethod
    @partial(jax.jit, static_argnames=("split",))
    def _fisher_terms(p, a, b, *, split):
        r"""Split the Fisher matrix and its inward derivative before projection.

        For the normal index :math:`n`, the face slope is
        :math:`S_{ij}=\partial_n H_{ij}=\partial_j H_{ni}`.
        Finite entries have ordinary tangential derivatives. At a pole
        of :math:`H_{ni}` the constant infinity loses those derivatives,
        so supply the same cumulants in the two tangential directions.
        """
        matrix, slope, curvature, t, gamma, inverse = GIG._statistics(p, a, b, jnp, fisher=True)
        normal = t[..., None, None]
        matrix = matrix + GIG._scale(curvature, .5 * normal, normal)
        theta = jnp.stack(jnp.broadcast_arrays(p, -.5 * b, -.5 * a), axis=-1)
        is_normal = jnp.stack((jnp.zeros_like(gamma), gamma, inverse), axis=-1)
        tangent = jnp.where(is_normal, 0., theta - jax.lax.stop_gradient(theta))
        singular = jnp.isinf(matrix) & (gamma | inverse)[..., None, None]

        multiply = operator.mul if split else GIG._scale

        def expand(value, derivative):
            mixed = jnp.sum(multiply(derivative, tangent[..., None, :]), axis=-1)
            correction = jnp.where(is_normal[..., :, None], mixed[..., None, :], mixed[..., :, None])
            return value + multiply(derivative, normal) + jnp.where(singular, correction, 0.)

        if not split:
            return expand(matrix, slope)
        return tuple(map(expand, GIG._split_slope(matrix), GIG._split_slope(slope)))

    @staticmethod
    def _fisher(p, a, b):
        r"""Return :math:`\operatorname{Cov}(T)` with differentiable inward limits."""
        return GIG._fisher_terms(p, a, b, split=False)

    def _gig_layout_eta(self, backend: str = "jax"):
        r"""Split :math:`\eta=\eta_{\rm fin}+m v` along the possibly divergent moment.

        On the Gamma face the tail is the reciprocal moment. On the
        inverse-Gamma face it is the mean. In the interior all moments
        belong to the finite part.
        """
        _check_backend(backend)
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

    @staticmethod
    def expectation_params_batch(p, a, b, backend: str = 'jax') -> jax.Array:
        r"""Return batched :math:`(E[\log X],E[1/X],E[X])` in the last axis.

        Inputs broadcast to a common shape. For a batch of length
        :math:`N` the result has shape :math:`(N,3)`. Both backends use
        closed forms on the faces and one batched Bessel quadrature in
        the interior.
        """
        if backend == 'cpu':
            return GIG._expectation_params_batch_cpu(p, a, b)[0]
        return GIG._log_partition_and_grad(p, a, b)[0]

    @staticmethod
    def _expectation_params_batch_cpu(p, a, b):
        r"""Return CPU :math:`(\eta,\psi)` as arrays for the mixture E-step."""
        eta, psi = GIG._statistics(p, a, b, np)
        return jnp.asarray(eta), jnp.asarray(psi)

    def mean(self) -> jax.Array:
        r"""Return :math:`E[X]=\eta_3`, or :math:`+\infty` if the mean diverges."""
        return self._log_partition_and_grad(self.p, self.a, self.b)[0][2]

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
        w2 = self._quadratic_tilt(self.a, w2, -p - 1)
        return p, self.a + w2, self.b + q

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
        face = jnp.where(gamma | inverse, face, jnp.inf)
        return (jnp.where(interior, scaled, face),
                jnp.where(interior, sa, 0.), jnp.where(interior, sb, 0.))

    @staticmethod
    def _tilt_change(prior, post, params, rank):
        r"""Subtract matching moments or cumulants, resolving shared poles first.

        At a common zero rate the smaller Gamma shape dominates each
        divergent integral, including logarithmic divergence at equality.
        With equal shapes, the larger Gamma rate gives the larger tail.
        """
        p, _, _, order, delta_a, delta_b = params
        shared = jnp.isinf(prior) & jnp.isinf(post)
        power = jnp.where(p > 0, order, -order)
        rate_change = jnp.where(p > 0, delta_a, delta_b)
        dominance = jnp.sign(jnp.where(power == 0, rate_change, -power))
        dominance = dominance.reshape(dominance.shape + (1,) * rank)
        limit = jnp.where(dominance == 0, 0., jnp.copysign(jnp.inf, dominance * jnp.sign(post)))
        return jnp.where(shared, limit, post - jnp.where(shared, 0., prior))

    @staticmethod
    def _tilt_gradient(params, moment):
        r"""Return the log gradient and the factored slopes in base and tilt coordinates."""
        p, a, b, k, da, db = params
        prior, _ = GIG._log_partition_and_grad(p, a, b)
        post, _ = GIG._log_partition_and_grad(p + k, a + da, b + db)
        delta = GIG._tilt_change(prior, post, params, rank=1)
        score = jnp.concatenate((delta, post), axis=-1)
        gradient = score if moment is None else moment[..., None] * score
        return score, GIG._split_slope(gradient)

    @staticmethod
    @jax.custom_jvp
    def _tilt_slopes(params, moment):
        return GIG._tilt_gradient(params, moment)[1]

    @staticmethod
    @partial(_tilt_slopes.__func__.defjvp, symbolic_zeros=True)
    def _tilt_slopes_jvp(primals, tangents):
        r"""Differentiate the tilt with the difference of Fisher matrices.

        For a raw moment, add the outer product of log-moment gradients
        before scaling by the moment. At a pole the variance diverges
        faster than the square of the mean, and a shape derivative adds
        a logarithmic factor to the leading power.
        """
        params, moment = primals
        p, a, b, k, da, db = params
        score, parts = GIG._tilt_gradient(params, moment)
        prior = GIG._fisher(p, a, b)
        post = GIG._fisher(p + k, a + da, b + db)
        change = GIG._tilt_change(prior, post, params, rank=2)
        if moment is not None:
            change, post_mixed = GIG._moment_curvature(p, k, change, post, score)
        else:
            post_mixed = post
        base = jnp.concatenate((change, post_mixed), axis=-1)
        tilt = jnp.concatenate((post_mixed.swapaxes(-1, -2), post), axis=-1)
        matrix = jnp.concatenate((base, tilt), axis=-2)
        if moment is not None:
            finite = jnp.where(jnp.isinf(score), 0., score)
            matrix = matrix + finite[..., :, None] * finite[..., None, :]
            matrix = moment[..., None, None] * matrix
        d = tangents[0]
        direction = GIG._natural_direction(*d[:3]) + GIG._natural_direction(*d[3:])
        return parts, GIG._slope_jvp(GIG._split_slope(matrix), direction)

    @staticmethod
    def _moment_curvature(p, k, change, post, score):
        r"""Resolve mixed derivatives of a power moment at a mean pole.

        Write :math:`M=r^{-q}R(t)` with :math:`h=|p|, q=k\,\mathrm{sign}(p)`
        and :math:`t=ab/4`. The mixed natural derivative divided by
        :math:`M` is :math:`((1-q)R'+tR'')/R`. For :math:`0<h\le1`
        and positive :math:`q`, the leading singular term has sign
        :math:`h-q`. At equality it cancels, leaving the linear term
        of the Gamma ratio if :math:`2h>1`, or a negative divergence.

        When the prior dominates, differentiating the leading rate
        singularity in the order only differentiates its multiplier
        :math:`M`. Its log derivative is the tilted mean of :math:`\log X`.
        """
        h, q = jnp.abs(p), jnp.sign(p) * k
        equal = jnp.where(h > .5, -h / jnp.where(h > .5, 2 * h - 1, 1.), -jnp.inf)
        limit = jnp.where(h == q, equal, jnp.copysign(jnp.inf, h - q))
        prior_dominates = (h <= 1) & (q > 0)
        mixed = change[..., 1, 2]
        mixed = jnp.where(prior_dominates & jnp.isinf(mixed), limit, mixed)
        change = change.at[..., 1, 2].set(mixed).at[..., 2, 1].set(mixed)
        tail, log_mean = score[..., :3], score[..., 3:4]
        active = prior_dominates[..., None] & jnp.isinf(tail) & (log_mean != 0.)
        order = jnp.where(active, jnp.where(active, tail, 0.) * log_mean, post[..., :, 0])
        return change, post.at[..., :, 0].set(order)

    @staticmethod
    @partial(jax.custom_jvp, nondiff_argnums=(6,))
    def _log_partition_diff(p, a, b, order, delta_a, delta_b, exponentiate=False):
        r"""Return :math:`\psi(\theta+u)-\psi(\theta)` or its exponential for a raw moment.

        Rationalizing the difference of the two exponential decays keeps
        small density increments when both mixing rates are large.
        """
        prior, sa, sb = GIG._scaled_partition(p, a, b)
        post, sA, sB = GIG._scaled_partition(p + order, a + delta_a, b + delta_b)
        both = (sa > 0) & (sA > 0)
        dz = (sA * (delta_b / jnp.where(both, sB + sb, 1.))
              + sb * (delta_a / jnp.where(both, sA + sa, 1.)))
        diff = (post - prior) - jnp.where(both, dz, sA * sB - sa * sb)
        if not exponentiate:
            return diff
        overflow = diff > np.log(np.finfo(float).max)
        return jnp.where(overflow, jnp.inf, jnp.exp(jnp.where(overflow, 0., diff)))

    @staticmethod
    @partial(_log_partition_diff.__func__.defjvp, symbolic_zeros=True)
    def _log_partition_diff_jvp(exponentiate, primals, tangents):
        r"""Apply :math:`(\eta_{\theta+u}-\eta_\theta)^T d\theta+\eta_{\theta+u}^T du`."""
        value = GIG._log_partition_diff(*primals, exponentiate)
        moment = jnp.where(jnp.isinf(value), 0., value) if exponentiate else None
        parts = GIG._tilt_slopes(primals, moment)
        direction = GIG._natural_direction(*tangents[:3]) + GIG._natural_direction(*tangents[3:])
        return value, GIG._project_slope(parts, direction)

    def raw_moment(self, k: jax.Array) -> jax.Array:
        r"""Return :math:`E[X^k]`, or :math:`+\infty` if the moment diverges.

        For :math:`a,b>0`, :math:`E[X^k] = (b/a)^{k/2}\,K_{p+k}(\sqrt{ab})/K_p(\sqrt{ab})`.
        At :math:`a=0` the inverse-gamma law requires :math:`k<-p`.
        At :math:`b=0` the gamma law requires :math:`k>-p`.
        """
        return self.raw_moments(k)

    def raw_moments(self, ks: jax.Array) -> jax.Array:
        r"""Vectorised :meth:`raw_moment` over orders with one shared prior."""
        ks = jnp.asarray(ks, dtype=jnp.float64)
        interior, gamma, inverse = self._domain(self.p, self.a, self.b, jnp)
        exists = interior | (gamma & (ks > -self.p)) | (inverse & (ks < -self.p))
        order = jnp.where(exists, ks, 0.)
        value = self._log_partition_diff(self.p, self.a, self.b, order, 0., 0., exponentiate=True)
        return jnp.where(exists, value, jnp.where(interior | gamma | inverse, jnp.inf, jnp.nan))

    def var(self) -> jax.Array:
        r"""Return :math:`H_{33}=\mathrm{Var}(X)` using the centered covariance.

        At :math:`a=0` the variance is :math:`+\infty` for :math:`p\ge -2`.
        The inward slope needs the third cumulant for :math:`p<-3`.
        On the Gamma face the slope is zero above shape one and
        :math:`1/a` at shape one.
        """
        return self._fisher(self.p, self.a, self.b)[2, 2]

    @staticmethod
    def _gig_log_mode(p, a, b) -> jax.Array:
        r"""Log-mode of :math:`W=\log X`, or of :math:`X` when called with :math:`p-1`.

        Interior (:math:`a>0`, :math:`b>0`):

        .. math::

            w_0 = s + \operatorname{asinh}(p/z),
            \qquad z=\sqrt{ab},\; s=\tfrac12\log(b/a).

        At an exact boundary the asinh form is :math:`\infty-\infty`; the
        rationalized :math:`x`-space pair is used instead:

        .. math::

            e^{w_0}
            = \begin{cases}
                (|p|+r)/a & p\ge 0 \\
                b/(|p|+r) & p<0
              \end{cases},
            \qquad r=\sqrt{p^2+ab}.

        For the density of :math:`X` pass :math:`p-1`; for the log-density
        of :math:`W` pass :math:`p`.
        """
        tiny = jnp.asarray(np.finfo(np.float64).tiny)
        p = jnp.asarray(p, dtype=jnp.float64)
        a = jnp.asarray(a, dtype=jnp.float64)
        b = jnp.asarray(b, dtype=jnp.float64)
        z = jnp.sqrt(jnp.maximum(a, 0.0) * jnp.maximum(b, 0.0))
        interior = (a > 0.0) & (b > 0.0)
        a_pos = jnp.maximum(a, tiny)
        b_pos = jnp.maximum(b, tiny)
        s = 0.5 * (jnp.log(b_pos) - jnp.log(a_pos))
        w_asinh = s + jnp.arcsinh(p / jnp.maximum(z, tiny))
        r = jnp.hypot(p, z)
        abs_p = jnp.abs(p)
        x0 = jnp.where(
            p >= 0.0,
            (abs_p + r) / jnp.maximum(a, tiny),
            b / jnp.maximum(abs_p + r, tiny),
        )
        w_rat = jnp.log(jnp.maximum(x0, tiny))
        return jnp.where(interior, w_asinh, w_rat)

    @staticmethod
    def _gig_psi(u, p, c_R, c_L):
        r""":math:`\psi(u)=p u - \tfrac{c_R}{2}\operatorname{expm1}(u)
        - \tfrac{c_L}{2}\operatorname{expm1}(-u)`."""
        return p * u - 0.5 * c_R * jnp.expm1(u) - 0.5 * c_L * jnp.expm1(-u)

    @staticmethod
    def _gig_dpsi(u, p, c_R, c_L):
        return p - 0.5 * c_R * jnp.exp(u) + 0.5 * c_L * jnp.exp(-u)

    @staticmethod
    def _gig_tdr_root(p, c_R, c_L, side: float) -> jax.Array:
        r"""Positive root of :math:`\psi(\mathrm{side}\cdot s)=-1` via doubling then bisection."""
        tiny = jnp.asarray(np.finfo(np.float64).tiny)
        hi_max = jnp.asarray(BESSEL_WINDOW_HI_MAX, dtype=jnp.float64)
        coeff = jnp.where(side > 0.0, 0.5 * c_R, 0.5 * c_L)
        hi = jnp.minimum(
            jnp.maximum(jnp.log1p(1.0 / jnp.maximum(coeff, tiny)), 1.0),
            hi_max,
        )

        def psi_at(x):
            return GIG._gig_psi(side * x, p, c_R, c_L)

        def double_body(_i, hi):
            return jnp.minimum(jnp.where(psi_at(hi) > -1.0, hi * 2.0, hi), hi_max)

        hi = jax.lax.fori_loop(0, _GIG_TDR_DOUBLE_ITERS, double_body, hi)
        lo = jnp.zeros((), dtype=jnp.float64)

        def bisect_body(_i, carry):
            lo, hi = carry
            mid = 0.5 * (lo + hi)
            wider = psi_at(mid) > -1.0
            return jnp.where(wider, mid, lo), jnp.where(wider, hi, mid)

        _, hi = jax.lax.fori_loop(0, BESSEL_WINDOW_ITERS, bisect_body, (lo, hi))
        return hi

    @staticmethod
    def _gig_tdr_setup(p, a, b):
        r"""Devroye :math:`e^{-1}` TDR envelope in :math:`(p,z,s)` coordinates."""
        tiny = jnp.asarray(np.finfo(np.float64).tiny)
        z = jnp.maximum(jnp.sqrt(a) * jnp.sqrt(b), tiny)
        w0 = GIG._gig_log_mode(p, a, b)
        r = jnp.hypot(p, z)
        abs_p = jnp.abs(p)
        A = r + abs_p
        B = z * (z / jnp.maximum(A, tiny))
        c_R = jnp.where(p >= 0.0, A, B)
        c_L = jnp.where(p >= 0.0, B, A)
        t = GIG._gig_tdr_root(p, c_R, c_L, 1.0)
        sm = GIG._gig_tdr_root(p, c_R, c_L, -1.0)
        zeta = jnp.maximum(-GIG._gig_dpsi(t, p, c_R, c_L), tiny)
        xi = jnp.maximum(GIG._gig_dpsi(-sm, p, c_R, c_L), tiny)
        tp = t - 1.0 / zeta
        sp = sm - 1.0 / xi
        return dict(
            w0=w0, p=p, c_R=c_R, c_L=c_L,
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
        accept = jnp.log(W) <= GIG._gig_psi(u, env["p"], env["c_R"], env["c_L"]) - h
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
        boundary = (a <= 0.0) | (b <= 0.0)
        return jax.lax.cond(
            boundary,
            lambda _: GIG._gig_rvs_boundary(key, p, a, b, n),
            lambda _: GIG._gig_rvs_tdr(key, p, a, b, n),
            None,
        )

    def mode(self) -> jax.Array:
        r"""Mode :math:`x^\star = \exp(w_0)` with :math:`w_0` from ``_gig_log_mode(p-1, a, b)``.

        Unique positive critical point of the log-density for every
        :math:`p` with :math:`a, b > 0`. The density vanishes
        super-exponentially at 0 when :math:`b > 0`; it does not diverge
        there for :math:`p < 1`. At :math:`b=0,\,p>1` this is the Gamma
        mode :math:`2(p-1)/a`; at :math:`a=0,\,p<0` the InverseGamma mode
        :math:`b/(2(1-p))`.
        """
        return jnp.exp(self._gig_log_mode(self.p - 1.0, self.a, self.b))

    def cdf(self, x: jax.Array) -> jax.Array:
        r"""CDF :math:`F(x) = P(X \le x)`.

        Trapezoidal CDF on a :math:`w = \log x` grid built from
        :meth:`log_prob`; seeded at :math:`\log` :meth:`mode`.  In the
        small-:math:`z` Gamma / InverseGamma regimes (see
        ``_cdf_or_ppf``) delegates to the limiting CDF.

        JIT-compatible: the degeneracy test uses :func:`jax.lax.cond`
        (no host ``float()`` casts).
        """
        return self._cdf_on_positive_line(
            x, lambda z: self._cdf_or_ppf(z, inverse=False))

    def ppf(self, q: jax.Array) -> jax.Array:
        r"""Quantile (inverse CDF) :math:`F^{-1}(q)` via the PINV table.

        JIT-compatible: see :meth:`cdf`.
        """
        q = jnp.asarray(q, dtype=jnp.float64)
        return self._cdf_or_ppf(q, inverse=True)

    def quantile_table(self) -> QuantileTable:
        r"""Frozen PINV table (non-degenerate regime only).

        Degenerate Gamma / InverseGamma limits bypass the table in
        :meth:`cdf` / :meth:`ppf`; hold this object when evaluating many
        quantiles at fixed non-degenerate parameters.
        """
        log_kernel = lambda w: self.log_prob(jnp.exp(w)) + w
        u_grid, x_grid = build_pinv_table(
            log_kernel, self._gig_log_mode(self.p - 1.0, self.a, self.b),
            x_of_w=jnp.exp,
        )
        return QuantileTable(u_grid=u_grid, x_grid=x_grid)

    def _cdf_or_ppf(self, argument: jax.Array, *, inverse: bool) -> jax.Array:
        """Shared JIT-safe CDF / PPF with degenerate Gamma / InvGamma limits."""
        p, a, b = self.p, self.a, self.b
        interior, gamma, inverse_gamma = self._domain(p, a, b, jnp)
        z = jnp.sqrt(jnp.where(interior, a, 1.)) * jnp.sqrt(jnp.where(interior, b, 1.))
        limit = (z < GIG_DEGEN_THRESHOLD) & (jnp.abs(p) * (np.log(2.) - jnp.log(z)) > BESSEL_QUAD_LOG_DROP)
        use_gamma = gamma | (limit & (p > 0))
        use_invg = inverse_gamma | (limit & (p < 0))
        use_degen = use_gamma | use_invg

        def _degen(z_):
            from normix.distributions.gamma import Gamma
            from normix.distributions.inverse_gamma import InverseGamma
            g = Gamma(
                alpha=jnp.where(use_gamma, p, 1.),
                beta=jnp.where(use_gamma, a / 2.0, 1.),
            )
            ig = InverseGamma(
                alpha=jnp.where(use_invg, -p, 1.),
                beta=jnp.where(use_invg, b / 2.0, 1.),
            )
            if inverse:
                return jnp.where(use_gamma, g.ppf(z_), ig.ppf(z_))
            return jnp.where(use_gamma, g.cdf(z_), ig.cdf(z_))

        def _pinv(z_):
            table = self.quantile_table()
            if inverse:
                return table.ppf(z_)
            return table.cdf(z_)

        return jax.lax.cond(use_degen, _degen, _pinv, argument)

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
            * ``'pinv'`` — Numerical inverse CDF (CPU table build + JAX sampling),
              no Bessel. Best for large *n* with fixed parameters.
            * ``'scipy'`` — ``scipy.stats.geninvgauss`` (CPU, original fallback).
        """
        if method == "devroye":
            key = jax.random.PRNGKey(seed)
            return self._gig_rvs_devroye(key, self.p, self.a, self.b, operator.index(n))

        if method == "pinv":
            return self.quantile_table().rvs(n, seed=seed)

        if method == "scipy":
            from scipy import stats
            b_sp = float(np.sqrt(float(self.a) * float(self.b)))
            scale = float(np.sqrt(float(self.b) / float(self.a)))
            samples = stats.geninvgauss.rvs(
                p=float(self.p), b=b_sp, scale=scale,
                size=n, random_state=seed,
            )
            return jnp.asarray(samples, dtype=jnp.float64)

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
        GIG); :meth:`InverseGaussian.from_expectation` clamps near
        degenerate inputs.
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
            theta, jnp.any(theta[1:] > 0.0),
            "GIG.from_natural requires theta[1] <= 0 and theta[2] <= 0",
        )
        return cls._from_natural_unchecked(theta)

    @classmethod
    def _from_natural_unchecked(cls, theta: jax.Array) -> "GeneralizedInverseGaussian":
        """Convert validated or solver-bounded coordinates, including NaN failures.

        Solvers enforce nonpositive rate bounds; positive rescaling preserves
        their signs. This path keeps expectation inversion free of callbacks.
        """
        return cls(p=theta[0] + 1.0, a=-2.0 * theta[2], b=-2.0 * theta[1])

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
    ) -> "GeneralizedInverseGaussian":
        r"""
        :math:`\eta \to \theta` via :math:`\eta`-rescaling + optimization.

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
            AD through :math:`d\theta=H(\theta)^{-1}d\eta`. Solves and
            initial guesses are not differentiated. Singular, nonfinite,
            or bound-active solutions have NaN derivatives.
            ``'cpu'``: eager-only optimization, without JAX AD.
        method : str
            ``'newton'``, ``'lbfgs'``, or ``'bfgs'``.

        Raises
        ------
        ValueError
            An eager target violates a necessary moment condition, before
            any solve. Under JAX tracing an invalid target returns a NaN
            model with NaN derivatives; scalar ``jit`` skips the solve.
        SolverDidNotConverge
            The solve did not converge. Under ``jit`` the natural
            parameters are NaN instead of a silent model.
        """
        _check_backend(backend)
        eta = jnp.asarray(eta, dtype=jnp.float64)
        moments = _unpack_gig_eta(eta)
        ell, m_minus, m_plus = moments["E_log_Y"], moments["E_inv_Y"], moments["E_Y"]
        conditions = jnp.array([
            jnp.all(jnp.isfinite(eta)),
            m_minus > 0.0,
            m_plus > 0.0,
            m_minus * m_plus > 1.0,
            ell > -jnp.log(m_minus),
            ell < jnp.log(m_plus),
        ])
        kwargs = dict(theta0=theta0, maxiter=maxiter, tol=tol, backend=backend,
                      method=method, verbose=verbose)
        if not isinstance(eta, jax.core.Tracer):
            requirements = (
                "finite entries", "E[1/X] > 0", "E[X] > 0",
                "E[X] * E[1/X] > 1", "-log(E[1/X]) < E[log X]",
                "E[log X] < log(E[X])",
            )
            for satisfied, requirement in zip(np.asarray(conditions), requirements, strict=True):
                if not satisfied:
                    raise ValueError(f"GIG.from_expectation requires {requirement}")
            return cls._from_expectation_unchecked(eta, **kwargs)
        return jax.lax.cond(
            jnp.all(conditions),
            lambda target: cls._from_expectation_unchecked(target, **kwargs),
            lambda target: cls._from_natural_unchecked(jnp.full_like(target, jnp.nan) * target),
            eta,
        )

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
    ) -> "GeneralizedInverseGaussian":
        """Invert a target that passed the public moment-domain check."""
        eta_target = jnp.asarray(eta, dtype=jnp.float64)
        eta = jax.lax.stop_gradient(eta_target) if backend == "jax" else eta_target
        moments = _unpack_gig_eta(eta)
        ell, m_minus, m_plus = moments["E_log_Y"], moments["E_inv_Y"], moments["E_Y"]

        s = jnp.sqrt(m_minus / m_plus)
        geom = jnp.sqrt(m_minus * m_plus)
        eta_scaled = _pack_gig_eta(
            E_log_Y=ell + 0.5 * jnp.log(m_minus / m_plus), E_inv_Y=geom, E_Y=geom,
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
            theta0 = jax.lax.stop_gradient(jnp.asarray(theta0, dtype=jnp.float64))
            theta0_scaled = jnp.array([theta0[0],
                                       theta0[1] * s,
                                       theta0[2] / s])
            theta0_scaled = theta0_scaled.at[1].set(
                jnp.minimum(theta0_scaled[1], THETA_FLOOR))
            theta0_scaled = theta0_scaled.at[2].set(
                jnp.minimum(theta0_scaled[2], THETA_FLOOR))

            if backend == "jax" and method == "newton" and verbose <= 0:
                theta_scaled, _, grad_norm, converged = _gig_jax_newton_jit(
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
                grad_norm = result.grad_norm
                converged = result.converged
            theta_scaled = _require_solved_theta(
                theta_scaled, converged, grad_norm=grad_norm,
                traced=isinstance(eta_target, jax.core.Tracer),
            )
        elif backend == "jax":
            theta_scaled, grad_norm, converged, _ = cls._jax_cold_start(
                eta_scaled, maxiter=maxiter, tol=tol, method=method,
            )
            if verbose >= 1 and not isinstance(grad_norm, jax.core.Tracer):
                status = "converged" if bool(converged) else "NOT converged"
                print(f"GIG cold start [jax/{method}]: {status}, |grad|={float(grad_norm):.2e}")
            theta_scaled = _require_solved_theta(
                theta_scaled, converged, grad_norm=grad_norm,
                traced=isinstance(eta_target, jax.core.Tracer),
            )
        else:
            result = solve_bregman_multistart(
                cls._log_partition_cpu, eta_scaled, cls._initial_guesses(eta_scaled),
                backend="cpu", method="lbfgs",
                bounds=_GIG_BOUNDS, max_steps=maxiter, tol=tol,
                grad_fn=cls._grad_log_partition_cpu,
                verbose=verbose,
            )
            theta_scaled = _require_solved_theta(
                result.theta, result.converged, grad_norm=result.grad_norm,
            )

        theta = jnp.array([theta_scaled[0],
                           theta_scaled[1] / s,
                           s * theta_scaled[2]])
        if backend == "jax":
            theta = cls._implicit_natural_params(eta_target, theta)
        return cls._from_natural_unchecked(theta)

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
        Rate coordinates are clamped to ``THETA_FLOOR`` for both backends.
        """
        from normix.distributions.gamma import Gamma
        from normix.distributions.inverse_gamma import InverseGamma
        from normix.distributions.inverse_gaussian import InverseGaussian

        moments = _unpack_gig_eta(eta_scaled)
        eps = GIG_THETA_PERTURB
        gamma = Gamma.from_expectation(jnp.array([moments["E_log_Y"], moments["E_Y"]]))
        invgamma = InverseGamma.from_expectation(jnp.array([-moments["E_inv_Y"], moments["E_log_Y"]]))
        invgauss = InverseGaussian.from_expectation(jnp.array([moments["E_Y"], moments["E_inv_Y"]]))
        starting_points = jnp.array([
            [-1.5, -invgauss.lam / 2.0, -invgauss.lam / (2.0 * invgauss.mu**2)],
            [gamma.alpha - 1.0, -eps / 2.0, -gamma.beta],
            [-invgamma.alpha - 1.0, -invgamma.beta, -eps / 2.0],
        ])
        scales = jnp.array([0.1, 0.5, 2.0, 10.0])
        rates = jnp.minimum(starting_points[:, None, 1:], -eps * scales[None, :, None] / 2.0)
        orders = jnp.broadcast_to(starting_points[:, None, :1], (3, 4, 1))
        perturbed = jnp.concatenate((orders, rates), axis=-1).reshape(-1, 3)
        seeds = jnp.concatenate((starting_points, perturbed))
        return seeds.at[:, 1:].set(jnp.minimum(seeds[:, 1:], THETA_FLOOR))


_gig_jax_newton_jit = make_jit_newton_solver(
    f=GeneralizedInverseGaussian._log_partition_from_theta,
    grad_fn=GeneralizedInverseGaussian._grad_log_partition,
    hess_fn=GeneralizedInverseGaussian._hessian_log_partition,
    bounds=GeneralizedInverseGaussian._theta_bounds(),
)


# Convenience alias
GIG = GeneralizedInverseGaussian
