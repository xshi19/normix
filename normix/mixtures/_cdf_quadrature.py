r"""Tail probabilities and quantiles of a scalar normal variance–mean mixture.

For :math:`X\mid Y\sim N(\mu+\gamma Y,\sigma^2Y)` and :math:`Y\sim\mathrm{GIG}(p,a,b)`,

.. math::

    P(X\le x)=\int_{-\infty}^{\infty}
    \Phi\!\left(\frac{x-\mu-\gamma e^u}{\sigma e^{u/2}}\right) f_{\log Y}(u)\,du.

Each evaluation places its own composite Gauss–Legendre rule in :math:`u=\log Y`.
"""
from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.lax import stop_gradient
from jax.scipy.special import gammainc, gammaln, log_ndtr, ndtr, ndtri

from normix.distributions.generalized_inverse_gaussian import GeneralizedInverseGaussian as GIG
from normix.exponential_family import _positive_subnormal
from normix.utils.constants import (
    MIXTURE_CDF_DECAY_LEVELS, MIXTURE_CDF_DROPS, MIXTURE_CDF_LOG_Y_MAX, MIXTURE_CDF_NARROW,
    MIXTURE_CDF_OUTER_NODES, MIXTURE_CDF_OUTER_PANELS, MIXTURE_CDF_PANEL_NODES, MIXTURE_CDF_PROBES,
    MIXTURE_CDF_REACH_MIN, MIXTURE_CDF_REACH_PROBES, MIXTURE_CDF_REFINE, MIXTURE_CDF_REFINE_RANGE,
    MIXTURE_CDF_SCALE_RANGE, MIXTURE_CDF_SERIES_RADIUS, MIXTURE_CDF_SERIES_TERMS,
    MIXTURE_CDF_SPLITS, MIXTURE_CDF_WALLS, MIXTURE_CDF_Z_LEVELS,
    MIXTURE_PPF_ACCEPT, MIXTURE_PPF_MARGIN, MIXTURE_PPF_STEPS, MIXTURE_PPF_TOL,
)

_GL_X, _GL_W = np.polynomial.legendre.leggauss(MIXTURE_CDF_PANEL_NODES)
_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(MIXTURE_CDF_PANEL_NODES)
_GH_W = _GH_W / np.sqrt(2 * np.pi)
_OUT_X, _OUT_W = np.polynomial.legendre.leggauss(MIXTURE_CDF_OUTER_NODES)
_DROPS = np.array(MIXTURE_CDF_DROPS)
_HALF = np.array(MIXTURE_CDF_Z_LEVELS)
_LEVELS = np.concatenate([-_HALF[::-1], [0.], _HALF])
_LOG_DECAY = np.log(np.geomspace(*MIXTURE_CDF_DECAY_LEVELS, len(_LEVELS)))
_PAIRED = np.concatenate([_HALF, _HALF])
_PAIR_SIDE = np.concatenate([-np.ones_like(_HALF), np.ones_like(_HALF)])
_LOG_WALLS = np.log(np.array(MIXTURE_CDF_WALLS))
_SIDES = np.array([[-1.], [1.]])
_REACH = np.geomspace(MIXTURE_CDF_REACH_MIN, 2 * MIXTURE_CDF_LOG_Y_MAX, MIXTURE_CDF_REACH_PROBES)
_LOG_SQRT_2PI = 0.5 * np.log(2 * np.pi)
_EPS = np.finfo(float).eps
_MAX = np.finfo(float).max
_FLOOR = -_MAX / 4


def _coefficients(p, A, B):
    r"""Return the mode, curvature and :math:`(Ae^{u_0},Be^{-u_0})` of :math:`e^{pu-Ae^u-Be^{-u}}`."""
    kappa = jnp.hypot(p, 2 * jnp.sqrt(A) * jnp.sqrt(B))
    total = kappa + jnp.abs(p)
    large, small = total / 2, 2 * (A / total) * B
    up = p >= 0
    log_mode = jnp.where(up, jnp.log(large) - jnp.log(jnp.where(up, A, 1.)),
                         jnp.log(jnp.where(up, 1., B)) - jnp.log(large))
    return log_mode, kappa, jnp.where(up, large, small), jnp.where(up, small, large)


def _expm1_minus(v):
    r"""Evaluate :math:`e^v-1-v` without cancellation near zero."""
    small = jnp.abs(v) < MIXTURE_CDF_SERIES_RADIUS
    w = jnp.where(small, v, 0.)
    series = 1 / 10
    for n in range(9, 2, -1):
        series = (1 + w * series) / n
    return jnp.where(small, w * w / 2 * (1 + w * series), jnp.expm1(v) - v)


def _drop(v, p, A0, B0):
    r"""Log density at offset :math:`v` from the mode, relative to its peak."""
    return -jnp.abs(p) * _expm1_minus(jnp.sign(p) * v) - 4 * jnp.minimum(A0, B0) * jnp.sinh(v / 2) ** 2


def _rough_drop(v, p, A0, B0):
    """Cheaper form of :func:`_drop` for placing nodes."""
    return p * v - A0 * jnp.expm1(v) - B0 * jnp.expm1(-v)


def _reach(p, A0, B0, side, depth, tilt=0.):
    """Distance from the mode past which the tilted log density stays ``depth`` below its peak."""
    seen = _rough_drop(side * _REACH, p, A0, B0) + tilt * _REACH
    inside = seen > jnp.maximum(jnp.max(seen), 0.) - depth
    last = jnp.max(jnp.where(inside, np.arange(len(_REACH)), -1))
    return jnp.asarray(_REACH)[jnp.minimum(last + 1, len(_REACH) - 1)]


def _rule(cuts, x, w):
    mid, half = (cuts[1:] + cuts[:-1]) / 2, jnp.abs(cuts[1:] - cuts[:-1]) / 2
    return (mid[:, None] + half[:, None] * x).ravel(), (half[:, None] * w).ravel()


def _outer(p, A0, B0, lo, hi, log_mode):
    """Coarse nodes beyond both edges, covering the first tilted moment."""
    parts = []
    for side, edge in ((-1., lo), (1., hi)):
        far = jnp.clip(side * _reach(p, A0, B0, side, _DROPS[-1], 1.),
                       -MIXTURE_CDF_LOG_Y_MAX - log_mode, MIXTURE_CDF_LOG_Y_MAX - log_mode)
        span = jnp.maximum(side * (far - edge), 0.)
        grid = jnp.sinh(np.linspace(0., 1., MIXTURE_CDF_OUTER_PANELS + 1) * jnp.arcsinh(span))
        parts.append(_rule(edge + side * grid, _OUT_X, _OUT_W))
    return jnp.concatenate([parts[0][0], parts[1][0]]), jnp.concatenate([parts[0][1], parts[1][1]])


def _series(shape, t):
    r"""Return :math:`S` with :math:`\int_0^t s^{h-1}e^{-s}ds=t^he^{-t}S/h`."""
    total = jnp.ones_like(t)
    for n in range(MIXTURE_CDF_SERIES_TERMS, 0, -1):
        total = 1 + t * total / (shape + n)
    return total


def _log_damped(m, c):
    r"""Log of :math:`\int_0^\infty e^{-mw}\varphi(c\,e^{-w/2})\,dw`."""
    q = (c / 2) * c
    small = q < 1
    qs, ql = jnp.where(small, q, 0.), jnp.where(small, 1., jnp.minimum(q, _MAX))
    near = -qs - jnp.log(m) + jnp.log(_series(m, qs))
    log_q = 2 * jnp.log(jnp.where(small, 1., jnp.abs(c))) - np.log(2.)
    far = gammaln(m) + jnp.log(gammainc(m, ql)) - m * log_q
    return jnp.where(small, near, far) - _LOG_SQRT_2PI


def _log_power_average(s, c):
    r"""Log of :math:`s\int_0^\infty e^{-sw}\Phi(c\,e^{-w/2})\,dw`."""
    damped = _log_damped(s + 0.5, c) + jnp.log(jnp.where(c == 0, 1., jnp.abs(c))) - np.log(2.)
    below = jnp.logaddexp(log_ndtr(c), damped)
    above = jnp.log1p(-jnp.exp(jnp.logaddexp(log_ndtr(-c), damped)))
    return jnp.where(c == 0, -np.log(2.), jnp.where(c < 0, below, above))


def _tangent(coefficient, value):
    """Zero-valued term whose derivative in ``value`` is ``coefficient``."""
    return GIG._scale(stop_gradient(coefficient), value - stop_gradient(value))


def _weighted(weights, values):
    return jnp.sum(jnp.where(weights > 0, weights * values, 0.))


class _Score:
    r"""Conditional score :math:`z(v)=D e^{-v/2}-G e^{v/2}` in frozen coordinates."""

    def __init__(self, D, G):
        self.D, self.G = D, G
        both = (D != 0) & (G != 0)
        self.same = both & ((D > 0) == (G > 0))
        self.opposite = both & ~self.same
        self.log_d = jnp.log(jnp.where(D != 0, jnp.abs(D), 1.))
        self.log_g = jnp.log(jnp.where(G != 0, jnp.abs(G), 1.))
        self.center = jnp.where(both, self.log_d - self.log_g, 0.)
        self.amplitude = jnp.where(both, jnp.exp(np.log(2.) + (self.log_d + self.log_g) / 2), 1.)

    def __call__(self, v):
        e = jnp.exp(v / 2)
        # Measuring from the crossing keeps narrow transitions resolved.
        step = -jnp.sign(self.G) * (self.amplitude * jnp.sinh((v - self.center) / 2))
        return jnp.where(self.same, step, self.D / e - self.G * e)

    def roots(self):
        """Offsets at which the score meets the fixed levels; NaN marks a missing root."""
        amp = self.amplitude
        same = self.center + 2 * jnp.arcsinh(-jnp.sign(self.G) * _LEVELS / amp)
        ratio = _PAIRED / amp
        crossed = ratio > 1
        opposite = self.center + _PAIR_SIDE * 2 * jnp.arccosh(jnp.where(crossed, ratio, 1.))
        opposite = jnp.concatenate([opposite, self.center[None]])
        flat = jnp.where(self.D != 0, 2 * (self.log_d - _LOG_DECAY), jnp.nan)
        drift = jnp.where(self.G != 0, 2 * (_LOG_DECAY - self.log_g), jnp.nan)
        return jnp.where(self.same, same, jnp.where(self.opposite, opposite,
                                                    jnp.where(self.G == 0, flat, drift)))


def _panels(p, A0, B0, kappa, log_mode, score):
    r"""Choose panel edges from the envelope :math:`\log f-\min(z,0)^2/2`."""
    def envelope(v):
        z = jnp.minimum(score(v), 0.)
        return _rough_drop(v, p, A0, B0) - (z / 2) * z

    low, high = -MIXTURE_CDF_LOG_Y_MAX - log_mode, MIXTURE_CDF_LOG_Y_MAX - log_mode
    sa = jnp.hypot(jnp.sqrt(A0), score.G / np.sqrt(2.))
    sb = jnp.hypot(jnp.sqrt(B0), score.D / np.sqrt(2.))
    proper = ((sa > 0) | (p < 0)) & ((sb > 0) | (p > 0))
    k1 = jnp.where(proper, jnp.hypot(p, 2 * sa * sb), kappa)
    log_half = jnp.log((k1 + jnp.abs(p)) / 2)
    up = p >= 0
    v1 = jnp.where(up, log_half - 2 * jnp.log(jnp.where(proper & up, sa, 1.)),
                   2 * jnp.log(jnp.where(proper & ~up, sb, 1.)) - log_half)
    v1 = jnp.clip(jnp.where(proper, v1, 0.), low, high)

    starts = jnp.stack([jnp.clip(score.center, low, high), jnp.zeros_like(v1), v1])
    heights = envelope(starts)
    best = jnp.argmax(heights)
    top, peak = starts[best], heights[best]
    e = jnp.exp(top / 2)
    slope = jnp.abs(score.D / e + score.G * e) / 2
    scale = jnp.clip(jax.lax.rsqrt(jnp.where(best == 1, kappa, k1) + slope * slope),
                     *MIXTURE_CDF_SCALE_RANGE)

    def height(v):
        h = envelope(v) - peak
        return jnp.where(h > _FLOOR, h, _FLOOR)

    probes = scale * jnp.sinh(jnp.linspace(0.5, jnp.arcsinh(2 * MIXTURE_CDF_LOG_Y_MAX / scale),
                                           MIXTURE_CDF_PROBES))
    grid = jnp.concatenate([jnp.zeros(1), probes])
    seen = jnp.concatenate([jnp.zeros((2, 1)), height(top + _SIDES * probes)], axis=1)
    below = seen[:, None, :] < -_DROPS[None, :, None]
    j = jnp.maximum(jnp.where(below.any(axis=2), jnp.argmax(below, axis=2), MIXTURE_CDF_PROBES), 1)
    x0, x1 = grid[j - 1], grid[j]
    h0, h1 = jnp.take_along_axis(seen, j - 1, 1), jnp.take_along_axis(seen, j, 1)

    def fraction(h0, h1):
        return (-_DROPS - h0) / jnp.minimum(h1 - h0, -np.finfo(float).tiny)

    for _ in range(MIXTURE_CDF_REFINE):
        xm = x0 + jnp.clip(fraction(h0, h1), *MIXTURE_CDF_REFINE_RANGE) * (x1 - x0)
        hm = height(top + _SIDES * xm)
        inside = hm > -_DROPS
        x0, h0 = jnp.where(inside, xm, x0), jnp.where(inside, hm, h0)
        x1, h1 = jnp.where(inside, x1, xm), jnp.where(inside, h1, hm)
    offsets = x0 + jnp.clip(fraction(h0, h1), 0., 1.) * (x1 - x0)
    lo = jnp.maximum(top - x1[0, -1], low)
    hi = jnp.minimum(top + x1[1, -1], high)

    roots = score.roots()
    right = jnp.where(A0 > 0, _LOG_WALLS - jnp.log(jnp.where(A0 > 0, A0, 1.)), lo)
    left = jnp.where(B0 > 0, jnp.log(jnp.where(B0 > 0, B0, 1.)) - _LOG_WALLS, lo)
    cuts = jnp.concatenate([jnp.stack([lo, hi, top]), top - offsets[0, :-1], top + offsets[1, :-1],
                            right, left, jnp.where(jnp.isnan(roots), lo, roots)])
    cuts = jnp.sort(jnp.clip(cuts, lo, hi))
    widths, widest = jax.lax.top_k(jnp.diff(cuts), MIXTURE_CDF_SPLITS)
    cuts = jnp.sort(jnp.concatenate([cuts, cuts[widest] + widths / 2]))
    return lo, hi, peak, cuts


class _MixtureQuadrature(eqx.Module):
    r"""Prepared CDF and quantile evaluator for one scalar mixture.

    ``sigma`` is :math:`\sqrt{\Sigma}` and ``(p, a, b)`` are GIG parameters.
    Every method takes one scalar; batch with :func:`jax.vmap`.
    Parameters outside the GIG domain, positive subnormal rates and
    nonpositive ``sigma`` give NaN.

    Notes
    -----
    The target accuracy is a relative error of :math:`10^{-10}` for tail
    probabilities down to :math:`10^{-12}`. ``cdf`` and ``sf`` each integrate
    their own tail, so the larger of the two carries an absolute error.

    Only first derivatives are supported, in every parameter and in the
    argument. They are evaluated on fixed nodes. Higher derivatives are zero
    or otherwise meaningless. On an exact GIG face, a divergent derivative is a
    signed infinity:

    - :math:`\partial_\gamma F=-\infty` when :math:`a=\gamma=0` and :math:`|p|\le 1/2`;
    - :math:`\partial_x F=+\infty` when :math:`b=0`, :math:`x=\mu` and :math:`p\le 1/2`;
    - the inward derivative in the zero rate diverges when :math:`|p|\le 1`,
      except at the median of a symmetric law, where it is zero.

    Quantile derivatives follow from the implicit function theorem.
    """

    mu: Array
    gamma: Array
    sigma: Array
    p: Array
    a: Array
    b: Array
    log_mode: Array
    log_peak: Array
    moments: Array
    valid: Array

    @classmethod
    def build(cls, mu: Array, gamma: Array, sigma: Array, p: Array, a: Array, b: Array
              ) -> "_MixtureQuadrature":
        """Evaluate the normalizer and moments of the mixing law once."""
        mu, gamma, sigma, p, a, b = (jnp.asarray(v, dtype=jnp.float64) for v in (mu, gamma, sigma, p, a, b))
        interior, gamma_face, inverse_face = GIG._domain(p, a, b, jnp)
        valid = ((interior | gamma_face | inverse_face) & jnp.isfinite(mu) & jnp.isfinite(gamma)
                 & jnp.isfinite(sigma) & (sigma > 0) & ~_positive_subnormal(a) & ~_positive_subnormal(b))
        q, qa, qb = (stop_gradient(jnp.where(valid, v, w)) for v, w in ((p, 0.), (a, 1.), (b, 1.)))
        moments, log_z = GIG._log_partition_and_grad(q, qa, qb)
        log_mode, _, A0, B0 = _coefficients(q, qa / 2, qb / 2)
        return cls(mu, gamma, sigma, p, a, b, log_mode, q * log_mode - A0 - B0 - log_z, moments, valid)

    @classmethod
    def from_model(cls, model) -> "_MixtureQuadrature":
        """Prepare the evaluator of a univariate GH, NIG, VG or NInvG model."""
        law = model.subordinator().to_gig()
        return cls.build(model._mu_scalar, model._gamma_scalar, model._sigma_scalar, law.p, law.a, law.b)

    def _frozen(self):
        live = (self.mu, self.gamma, self.sigma, self.p, self.a, self.b)
        return tuple(stop_gradient(jnp.where(self.valid, v, w))
                     for v, w in zip(live, (0., 0., 1., 0., 1., 1.), strict=True))

    def _tail(self, d, g, *, deep=False, full=True):
        r"""Log lower tail in standardized coordinates and its log-derivatives.

        Returns :math:`\log T` followed by its derivatives in ``d, g, p, a, b``.
        With ``full=False`` only the derivative in ``d`` is complete.
        """
        _, _, _, p, a, b = self._frozen()
        _, kappa, A0, B0 = _coefficients(p, a / 2, b / 2)
        root = jnp.exp(self.log_mode / 2)
        score = _Score(d / root, g * root)
        lo, hi, peak, cuts = _panels(p, A0, B0, kappa, self.log_mode, score)
        v, width = _rule(cuts, _GL_X, _GL_W)
        z, e = score(v), jnp.exp(v / 2)
        log_w = _drop(v, p, A0, B0) + self.log_peak

        if deep:
            log_h = log_w + log_ndtr(z)
            shift = jnp.max(jnp.where(width > 0, log_h, -jnp.inf))
            shift = jnp.where(jnp.isfinite(shift), shift, 0.)
            h = width * jnp.exp(log_h - shift)
        else:
            shift = jnp.maximum(peak + self.log_peak, -2 * MIXTURE_CDF_LOG_Y_MAX)
            h = width * jnp.exp(log_w - shift) * ndtr(z)
        total = jnp.sum(h)
        safe = jnp.where(total > 0, total, 1.)
        ref0 = shift + jnp.log(safe)
        log_t = jnp.where(total > 0, ref0, -jnp.inf)
        h = h / safe
        dens = width * jnp.exp(log_w - (z / 2) * z - _LOG_SQRT_2PI - ref0)
        g_d, g_g = _weighted(dens, 1 / e), -_weighted(dens, e)

        narrow = score.same & (score.amplitude > MIXTURE_CDF_NARROW)
        amp = jnp.where(narrow, score.amplitude, 1.)
        offset = 2 * jnp.arcsinh(-jnp.sign(score.G) * _GH_X / amp)
        vn = jnp.where(narrow, score.center, 0.) + offset
        jac = _GH_W * jnp.exp(_drop(vn, p, A0, B0) + self.log_peak - ref0) / ((amp / 2) * jnp.cosh(offset / 2))
        en = jnp.exp(vn / 2)
        g_d = jnp.where(narrow, jnp.sum(jac / en), g_d)
        g_g = jnp.where(narrow, -jnp.sum(jac * en), g_g)

        inverse, gamma_face = a == 0, b == 0
        shape = jnp.abs(p)
        rate_pole = (inverse | gamma_face) & (shape <= 1)
        half_pole = (inverse | gamma_face) & (shape <= 0.5)

        edge = jnp.where(inverse, hi, lo)
        direction = jnp.where(inverse, 1., -1.)
        log_e = direction * edge
        # An edge short of the mode occurs only where the score falls away.
        face = (inverse | gamma_face) & (log_e > 0)
        t = jnp.where(face, jnp.where(inverse, B0, A0) * jnp.exp(-log_e), 0.)
        s = jnp.where(face, shape, 2.)
        base = _series(s, t)
        log_mass = jnp.where(face, _drop(edge, p, A0, B0) + self.log_peak + jnp.log(base / s), -jnp.inf)
        outward = jnp.where(inverse, -score.G, score.D)
        inward = jnp.where(inverse, score.D, -score.G) * jnp.exp(-edge * direction / 2)
        flat = face & (outward == 0)
        c = jnp.where(flat, inward, 0.)
        z_edge = jnp.where(face & ~flat, score(edge), 0.)
        log_avg = jnp.where(flat, _log_power_average(s, c),
                            jnp.where(outward > 0, jnp.where(z_edge < 0, log_ndtr(z_edge), 0.), -jnp.inf))
        log_r = jnp.where(face, log_mass + log_avg, -jnp.inf)

        log_all = jnp.logaddexp(log_t, log_r)
        ref = jnp.where(jnp.isfinite(log_all), log_all, 0.)
        keep = jnp.exp(log_t - ref)
        rest = jnp.exp(log_r - ref)
        log_share = jnp.where(flat, log_mass + jnp.log(s) - ref, -jnp.inf)

        grow = jnp.where(s > 0.5, s - 0.5, 1.)
        out_half = log_share + log_e / 2 + _log_damped(grow, c)
        in_half = log_share - log_e / 2 + _log_damped(s + 0.5, c)
        r_d = jnp.exp(jnp.where(inverse, in_half, out_half) - self.log_mode / 2)
        r_g = -jnp.exp(jnp.where(inverse, out_half, in_half) + self.log_mode / 2)
        g_d = keep * g_d / root + r_d
        g_g = keep * g_g * root + r_g
        g_d = jnp.where(gamma_face & half_pole & (d == 0), jnp.inf, g_d)
        g_g = jnp.where(inverse & half_pole & (g == 0), -jnp.inf, g_g)
        if not full:
            return log_all, g_d

        mean_v = self.moments[0] - self.log_mode
        mean_inv = jnp.where(gamma_face & rate_pole, 0., self.moments[1] * root * root)
        mean_y = jnp.where(inverse & rate_pole, 0., self.moments[2] / root / root)

        ov, ow = _outer(p, A0, B0, lo, hi, self.log_mode)
        oh = jnp.where(inverse | gamma_face, 0., ow) \
            * jnp.exp(_rough_drop(ov, p, A0, B0) + self.log_peak - ref0) * ndtr(score(ov))
        vv, hh = jnp.concatenate([v, ov]), jnp.concatenate([h, oh])
        m_v = keep * _weighted(hh, vv - mean_v)
        m_y = keep * _weighted(hh, jnp.exp(vv) - mean_y)
        m_i = keep * _weighted(hh, jnp.exp(-vv) - mean_inv)

        r1 = jnp.where(s > 1, s - 1, 1.)
        log_out = jnp.where(flat, log_share + log_e + _log_power_average(r1, c) - jnp.log(r1),
                            log_r - ref + log_e + jnp.log((s / r1) * _series(r1, t) / base))
        log_in = jnp.where(flat, log_share - log_e + _log_power_average(s + 1, c) - jnp.log(s + 1),
                           log_r - ref - log_e + jnp.log((s / (s + 1)) * _series(s + 1, t) / base))
        out_m = jnp.where(rate_pole, 0., jnp.exp(log_out))
        in_m = jnp.exp(log_in)
        m_v = m_v + rest * (edge + direction / s - mean_v)
        m_y = m_y + jnp.where(inverse, out_m, in_m) - rest * mean_y
        m_i = m_i + jnp.where(inverse, in_m, out_m) - rest * mean_inv
        g_a = -(m_y / 2) * root * root
        g_b = -(m_i / 2) / root / root

        # Sign of the limiting excess E[(Phi - T) Y^(+-1)] where that moment diverges.
        lead = jnp.where(inverse, jnp.where(g != 0, -g, -d), jnp.where(d != 0, d, -g))
        pole = jnp.where(lead == 0, 0., -jnp.sign(lead) * jnp.inf)
        g_a = jnp.where(inverse & rate_pole, pole, g_a)
        g_b = jnp.where(gamma_face & rate_pole, pole, g_b)
        return log_all, g_d, g_g, m_v, g_a, g_b

    def _slopes(self, grads, d, g, sign):
        """Map standardized log-derivatives to ``(x, mu, gamma, sigma, p, a, b)``."""
        g_d, g_g, g_p, g_a, g_b = grads
        sigma = self._frozen()[2]
        dx = sign * g_d / sigma
        ds = -(jnp.where(d == 0, 0., g_d * d) + jnp.where(g == 0, 0., g_g * g)) / sigma
        return dx, -dx, sign * g_g / sigma, ds, g_p, g_a, g_b

    def _probability(self, x, upper, log):
        mu, gamma, sigma, *_ = self._frozen()
        x = jnp.asarray(x, dtype=jnp.float64)
        finite = jnp.isfinite(x)
        sign = -1. if upper else 1.
        d = sign * (stop_gradient(jnp.where(finite, x, mu)) - mu) / sigma
        g = sign * gamma / sigma
        log_t, *grads = self._tail(d, g, deep=log)
        live = jnp.isfinite(log_t) & finite
        if log:
            value, scale = jnp.minimum(log_t, 0.), 1.
        else:
            value = scale = jnp.minimum(jnp.exp(log_t), 1.)
            live = live & (value > 0)
        inputs = (jnp.where(finite, x, 0.), self.mu, self.gamma, self.sigma, self.p, self.a, self.b)
        value = value + sum(_tangent(jnp.where(live, c * scale, 0.), v)
                            for c, v in zip(self._slopes(grads, d, g, sign), inputs, strict=True))
        above = (x > 0) != upper
        end = jnp.where(above, 0. if log else 1., -jnp.inf if log else 0.)
        return jnp.where(self.valid & ~jnp.isnan(x), jnp.where(finite, value, end), jnp.nan)

    def cdf(self, x: Array) -> Array:
        r"""Return :math:`P(X\le x)`."""
        return self._probability(x, False, False)

    def sf(self, x: Array) -> Array:
        r"""Return :math:`P(X>x)`, integrated directly."""
        return self._probability(x, True, False)

    def logcdf(self, x: Array) -> Array:
        r"""Return :math:`\log P(X\le x)`, also below the float64 range of the CDF."""
        return self._probability(x, False, True)

    def logsf(self, x: Array) -> Array:
        r"""Return :math:`\log P(X>x)`."""
        return self._probability(x, True, True)

    def _solve(self, target, g):
        r"""Solve :math:`T(d)=` ``target`` by safeguarded Newton steps on :math:`\log T`.

        The search runs in :math:`d=h\sinh t`. Next to a cusp of the density at
        :math:`d=0` it runs in :math:`|d|=e^t` on the side that holds the root.
        """
        _, _, _, p, a, b = self._frozen()
        _, _, A0, B0 = _coefficients(p, a / 2, b / 2)
        root = jnp.exp(self.log_mode / 2)
        # A low mixing value sets the scale so that quantiles near zero stay resolved.
        low = root * jnp.exp(-_reach(p, A0, B0, -1., _DROPS[2]) / 2)
        h = low + jnp.abs(g) * low * low
        goal = jnp.log(target)
        cusp = (b == 0) & (p < 1)
        at_zero = jax.lax.cond(cusp, lambda: self._tail(jnp.zeros_like(g), g, full=False)[0],
                               lambda: jnp.zeros_like(g))
        side = jnp.where(cusp, jnp.where(at_zero > goal, -1., 1.), 1.)
        top = jnp.log(_MAX / 4)

        def to_d(t):
            return jnp.where(cusp, side * jnp.exp(jnp.where(cusp, t, 0.)), h * jnp.sinh(jnp.where(cusp, 0., t)))

        def jacobian(t):
            return jnp.where(cusp, jnp.exp(jnp.where(cusp, t, 0.)), h * jnp.cosh(jnp.where(cusp, 0., t)))

        def to_t(d):
            return jnp.where(cusp, jnp.log(jnp.where(cusp, jnp.abs(d), 1.)), jnp.arcsinh(d / h))

        t_min = jnp.where(cusp, -top, -(top - jnp.log(h)))
        t_max = jnp.where(cusp, top, top - jnp.log(h))

        def cond(state):
            return (state[0] < MIXTURE_PPF_STEPS) & ~state[6]

        def body(state):
            i, t, lo, hi, r_lo, r_hi, _, step = state
            log_t, g_d = self._tail(to_d(t), g, full=False)
            known = jnp.isfinite(log_t)
            r = jnp.where(known, side * (log_t - goal), -side * _MAX)
            slope = g_d * jacobian(t)
            usable = known & jnp.isfinite(slope) & (slope > 0)
            slope = jnp.where(usable, slope, 1.)
            lo, r_lo = jnp.where(r < 0, t, lo), jnp.where(r < 0, r, r_lo)
            hi, r_hi = jnp.where(r > 0, t, hi), jnp.where(r > 0, r, r_hi)
            move = -r / slope
            grain = _EPS * (1 + jnp.abs(t))
            boxed = jnp.isfinite(lo) & jnp.isfinite(hi)
            width = jnp.where(boxed, hi - lo, 1.)
            close = jnp.abs(r) <= MIXTURE_PPF_TOL + 8 * grain * jnp.where(usable, slope, 0.)
            done = close | (boxed & (width <= 4 * grain))

            trial = t + move
            inside = usable & (trial > lo) & (trial < hi) & (trial > t_min) & (trial < t_max)
            linear = boxed & (jnp.abs(r_lo) < _MAX) & (jnp.abs(r_hi) < _MAX) & (i % 4 != 3)
            w = jnp.where(linear, jnp.clip(-r_lo / jnp.where(linear, r_hi - r_lo, 1.), MIXTURE_PPF_MARGIN, 1 - MIXTURE_PPF_MARGIN), 0.5)
            fallback = jnp.where(boxed, lo + w * width, jnp.where(r < 0, t + step, t - step))
            trial = jnp.clip(jnp.where(inside, trial, fallback), t_min, t_max)
            step = jnp.where(inside | boxed, step, 2 * step)
            final = jnp.where(usable & close, t + move, t)
            return i + 1, jnp.where(done, final, trial), lo, hi, r_lo, r_hi, done, step

        guess = g * root * root + root * ndtri(target)
        guess = jnp.where(cusp & (guess * side <= 0), side * h, guess)
        inf = jnp.asarray(jnp.inf)
        init = (0, to_t(guess), -inf, inf, -inf, inf, jnp.asarray(False), jnp.asarray(1.))
        t = jax.lax.while_loop(cond, body, init)[1]
        hit = cusp & (jnp.abs(at_zero - goal) <= MIXTURE_PPF_TOL)
        return jnp.where(hit, 0., to_d(t)), jacobian(t) * (1 + jnp.abs(t))

    def _quantile(self, q, upper):
        r"""Quantile with implicit derivatives :math:`\partial_\theta Q=-\partial_\theta T/\partial_x T`."""
        q = jnp.asarray(q, dtype=jnp.float64)
        mu, gamma, sigma, *_ = self._frozen()
        q0 = stop_gradient(q)
        inside = (q0 > 0) & (q0 < 1)
        qs = jnp.where(inside, q0, 0.5)
        sign = jnp.where((qs > 0.5) != upper, -1., 1.)
        target = jnp.where(qs > 0.5, 1 - qs, qs)
        g = sign * gamma / sigma
        d, unit = self._solve(target, g)
        d = jnp.where((g == 0) & (qs == 0.5), 0., d)
        log_t, *grads = self._tail(d, g)
        g_d = grads[0]
        rounding = 64 * _EPS * g_d * (unit + jnp.abs(mu) / sigma)
        solved = (g_d > 0) & (jnp.abs(log_t - jnp.log(target)) <= MIXTURE_PPF_ACCEPT + rounding)
        grads[0] = jnp.where(solved, g_d, 1.)
        dx, _, dg, ds, dp, da, db = self._slopes(grads, d, g, sign)
        dq = jnp.where(qs > 0.5, -1., 1.) / target

        def implicit(c):
            return jnp.where(jnp.isinf(c) & jnp.isinf(dx), jnp.nan, -c / dx)

        terms = ((dq / dx, jnp.where(inside, q, 0.5)), (jnp.ones_like(d), self.mu), (implicit(dg), self.gamma),
                 (implicit(ds), self.sigma), (implicit(dp), self.p), (implicit(da), self.a),
                 (implicit(db), self.b))
        x = mu + sigma * sign * d
        value = jnp.where(solved, x + sum(_tangent(c, v) for c, v in terms), jnp.nan)
        end = jnp.where((q0 == 1) != upper, jnp.inf, -jnp.inf)
        out = jnp.where(inside, value, jnp.where((q0 == 0) | (q0 == 1), end, jnp.nan))
        return jnp.where(self.valid, out, jnp.nan)

    def ppf(self, q: Array) -> Array:
        r"""Return :math:`x` with :math:`P(X\le x)=q`, or NaN if the solve fails."""
        return self._quantile(q, False)

    def isf(self, q: Array) -> Array:
        r"""Return :math:`x` with :math:`P(X>x)=q`, or NaN if the solve fails."""
        return self._quantile(q, True)
