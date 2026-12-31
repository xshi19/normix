"""
Pure-JAX inverse of the regularised incomplete gamma function.

JAX exposes :func:`jax.scipy.special.gammainc` (the regularised lower
incomplete gamma :math:`P(a, x) = \\gamma(a, x)/\\Gamma(a)`) but does not
ship its inverse. :func:`gammaincinv` solves :math:`P(a, x) = q` by
Halley iteration in log coordinates, with JIT and vmap support.
This is the JAX analogue of :func:`scipy.special.gammaincinv`.
"""
from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammainc, gammaincc, gammaln, ndtri, zeta


@jax.jit
def gammaincinv(
    a: jax.Array, q: jax.Array, max_iter: int = 20, tol: float = 1e-12,
    *, upper: bool = False,
) -> jax.Array:
    r"""Solve :math:`P(a, x) = q` for :math:`x` by Halley iteration.

    JAX equivalent of :func:`scipy.special.gammaincinv`.

    Parameters
    ----------
    a
        Shape parameter, :math:`a > 0`.
    q
        Probability, :math:`q \in [0, 1]`.
    max_iter
        Maximum iterations (typically converges in <10 steps).
    tol
        Residual tolerance on the log of the smaller tail probability.
    upper
        Solve :math:`Q(a, x) = 1-P(a, x) = q` for a supplied upper tail.

    Notes
    -----
    The Wilson--Hilferty cube-root normal approximation supplies the
    central seed. Near zero, :math:`P(a,x) \sim x^a/\Gamma(a+1)`.
    A final Halley step in log coordinates preserves probability
    curvature. The implicit Gamma quantile derivative gives the shape
    slope without dividing two underflowing derivatives. This supports
    first derivatives for :math:`0<q<1` and representable positive roots.
    An unconverged solve returns NaN.
    The density :math:`p(a,x)=x^{a-1}e^{-x}/\Gamma(a)` is evaluated in log space.
    """
    return jnp.exp(_log_gammaincinv(a, q, max_iter, tol, upper=upper))


@partial(jax.jit, static_argnames=("with_shape_grad",))
def _log_gammaincinv(a, q, max_iter=20, tol=1e-12, *, upper=False, with_shape_grad=True):
    a, q = jnp.broadcast_arrays(jnp.asarray(a, jnp.float64), jnp.asarray(q, jnp.float64))
    valid = (a > 0) & jnp.isfinite(a) & (q >= 0) & (q <= 1)
    a = jnp.where(valid, a, 1.)
    right = jnp.where(upper, q <= .5, q > .5)
    target = jnp.where(valid & (q > 0) & (q < 1), jnp.where(q <= .5, q, 1. - q), .5)
    shape = jax.lax.stop_gradient(a)
    scale = jnp.where(right & (shape <= 1.), shape, 1.)
    root = _solve_tail(shape, target, right, scale, max_iter, tol)
    if with_shape_grad:
        value = jax.lax.stop_gradient(jnp.exp(root))
        safe = jnp.where(value > 0, value, 1.)
        root += ((a - shape) / scale) * (jax.lax.random_gamma_grad(shape, safe) * scale / safe)
    endpoint = jnp.where(right, jnp.inf, -jnp.inf)
    return jnp.where(valid, jnp.where((q == 0) | (q == 1), endpoint, root), jnp.nan)


def _log_gamma_ratio(a):
    r"""Evaluate :math:`\log\Gamma(1+a)/a` without rounding small shapes away.

    For :math:`0<a\le 1/8` the alternating series remainder is bounded by
    :math:`\zeta(19)a^{18}/19`.
    """
    n = jnp.arange(18., 1., -1.)
    series = a * jnp.polyval(zeta(n, 1.) / n, -a) - np.euler_gamma
    return jnp.where(a <= 1 / 8, series, gammaln(1. + a) / a)


def _log_tail(a, t, right, ratio, scale):
    r"""Integrate the Taylor series of :math:`e^{-x}` for :math:`0<x<1`.

    For :math:`a\le1` the upper tail is scaled by :math:`1/a`.
    Separate the constant term to evaluate the complement with
    :math:`\operatorname{expm1}`. The omitted integral is bounded by
    :math:`x^{a+19}/((a+19)19!)` before normalization.
    """
    x = jnp.exp(t)
    small_x = (a <= 1.) & (t < 0.)
    y = jnp.where(small_x, x, 0.)
    series = 0.
    for n in range(18, 0, -1):
        series = -y * (1. / (a + n) + series) / n
    u = jnp.where(small_x, t - ratio, -1.)
    z = a * u
    complement = -jnp.where(z == 0., u, jnp.expm1(z) / a) - jnp.exp(z) * series
    small = jnp.where(right, jnp.log(complement), z + jnp.log1p(a * series))
    direct = jnp.log(jnp.where(right, gammaincc(a, x), gammainc(a, x)) / scale)
    return jnp.where(small_x, small, direct)


def _solve_tail(a, target, right, scale, max_iter, tol):
    r"""Iterate in :math:`t=\log x` using the log density of :math:`t`.

    When a trial tail underflows, use the first two terms from integration
    by parts with log-density slope :math:`a-x`. At the smallest normal
    probability leave room for the final cubic correction to the supplied
    target, so its CDF stays in range.
    """
    log_goal = jnp.log(target / scale)
    target, log_target = jax.lax.stop_gradient((target, log_goal))
    info = jnp.finfo(a.dtype)
    log_target += jnp.where(target < 2 * info.tiny, jnp.cbrt(info.eps), 0.)
    log_p = jnp.where(right, jnp.log1p(-target), log_target)
    ratio = _log_gamma_ratio(a)
    power = log_p / a + ratio
    below_range = jnp.isneginf(log_p / a)
    z = jnp.where(right, -1., 1.) * ndtri(target)
    wh = a * (1. - 1. / (9. * a) + z / (3. * jnp.sqrt(a))) ** 3
    seed = jnp.where((a < 1.) & right, -log_target, wh)
    log_x = jnp.where(power < -jnp.log(2.), power, jnp.log(jnp.maximum(seed, jnp.exp(power))))
    log_gamma = jnp.where(right & (a <= 1.), ratio * a, gammaln(a))

    def body(state):
        i, t, active = state
        x = jnp.exp(t)
        log_prob = _log_tail(a, t, right, ratio, scale)
        log_density = a * t - x - log_gamma
        underflow = jnp.isneginf(log_prob)
        slope = jnp.where(underflow, a - x, 1.)
        estimate = log_density - jnp.log(jnp.abs(slope)) - x / slope**2
        log_prob = jnp.where(underflow, estimate, log_prob)
        residual = log_prob - log_target
        step = jnp.where(right, residual, -residual) * jnp.exp(log_prob - log_density)
        halley = 1. + .5 * ((a - x) * step + residual)
        trial = t + step / jnp.where(underflow | (halley <= 0.), 1., halley)
        return i + 1, jnp.where(active, trial, t), active & (jnp.abs(residual) > tol)

    def cond(state):
        i, _, active = state
        return (i < max_iter) & jnp.any(active)

    _, t, _ = jax.lax.while_loop(cond, body, (0, log_x, jnp.isfinite(log_x)))
    log_prob = _log_tail(a, t, right, ratio, scale)
    rounding = info.eps * (jnp.abs(a * t) + jnp.exp(t) + jnp.abs(log_gamma))
    converged = jnp.isfinite(log_prob) & (jnp.abs(log_prob - log_target) <= tol + rounding)
    log_density = a * t - jnp.exp(t) - log_gamma
    slope = jnp.where(right, -1., 1.) * jnp.exp(log_density - log_prob)
    step = (log_goal - log_prob) / slope
    delta = step / (1. + .5 * (a - jnp.exp(t) - slope) * step)
    root = jnp.where(converged, t + delta, jnp.nan)
    return jnp.where(below_range, -jnp.inf, root)
