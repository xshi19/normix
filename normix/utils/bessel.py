"""
Log modified Bessel function of the second kind.

One centered whole-line Gauss–Legendre kernel (S10) implements both
``log_kv`` and :func:`log_kv_moments`. Geometry is frozen under
``stop_gradient``; autodiff of ``log_kv`` yields cumulants of that
discrete measure. No regimes, no ``lax.cond``, no ``custom_jvp``, no
finite differences.

backend='jax'  (default): JAX arrays, JIT-able, differentiable.
backend='cpu'           : the same sums in NumPy.
"""
from __future__ import annotations

from contextlib import nullcontext

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from normix.utils.constants import (
    BESSEL_QUAD_NODES, BESSEL_QUAD_LOG_DROP, BESSEL_WINDOW_TILT,
    BESSEL_WINDOW_ITERS, BESSEL_WINDOW_HI_MAX, BESSEL_PANEL_FLOOR,
)

# ---------------------------------------------------------------------------
# Moment-quadrature kernel (S10) — one kernel, two array backends
# ---------------------------------------------------------------------------
#
# 2 K_ν(z) = ∫_R exp(ν u − z cosh u) du.  Mode u0 = asinh(ν/z),
# κ = √(ν²+z²), x = u − u0.  Nodes/weights/window are frozen under
# stop_gradient; the log-sum-exp identity is then exact for that geometry,
# so jax.grad / jax.hessian of log_kv are cumulants of the discrete measure.
#
# In the centered exponent, z(cosh(u0+x) - cosh(u0)) is evaluated as
# 2 z sinh(u0+x/2) sinh(x/2), with the exponential factors combined in log space.

if BESSEL_QUAD_NODES % 2 != 0:
    raise ValueError("BESSEL_QUAD_NODES must be even (two equal GL panels)")


def _gl_nodes(n_nodes: int):
    n_half = n_nodes // 2
    t, w = np.polynomial.legendre.leggauss(n_half)
    t = np.tile(t, 2)
    return t, t**2, np.tile(np.log(w), 2), np.arange(t.size) < n_half


_GL_NP = _gl_nodes(BESSEL_QUAD_NODES)
_GL_J = tuple(jnp.asarray(arr) for arr in _GL_NP)
_N_DOUBLE = 8
_LOG_TWO = np.log(2.0)


class BesselMoments(eqx.Module):
    r"""Frozen quadrature moments of :math:`(x, e^{-x}-1, e^{x}-1)`.

    The discrete exponential family lives on the centered coordinate
    :math:`x = u - u_0` with :math:`u_0 = \operatorname{asinh}(\nu/z)`.
    Geometry is constant under AD (see :func:`log_kv_moments`); ``mean``
    and ``cov`` are the mean and centered Gram of
    :math:`s = (x, \operatorname{expm1}(-x), \operatorname{expm1}(x))`.
    ``cov`` is PSD to rounding (relative-ε entries). Argument-jet views
    are projections of
    :math:`w = 2\sinh(u_0 + x/2)\sinh(x/2)`, not reconstructions from
    ``cov``.

    Parameters
    ----------
    log_k : jax.Array
        :math:`\log K_\nu(z)`, broadcast shape of ``(v, z)``.
    u0 : jax.Array
        Mode :math:`\operatorname{asinh}(\nu/z)`.
    mean : jax.Array
        :math:`E[s]`, shape ``(..., 3)``.
    cov : jax.Array
        :math:`\mathrm{Cov}[s]`, shape ``(..., 3, 3)``.
    d_arg : jax.Array
        :math:`\partial_z \log K_\nu = -(\cosh u_0 + E[w])`.
    d2_arg : jax.Array
        :math:`\partial_{zz} \log K_\nu = \mathrm{Var}(w)`.
    d2_order_arg : jax.Array
        :math:`\partial_{\nu z} \log K_\nu = -\mathrm{Cov}(x, w)`.
    """

    log_k: Array
    u0: Array
    mean: Array
    cov: Array
    d_arg: Array
    d2_arg: Array
    d2_order_arg: Array

    @property
    def d_order(self) -> Array:
        r""":math:`\partial_\nu \log K_\nu = E[u] = u_0 + E[x]`."""
        return self.u0 + self.mean[..., 0]

    @property
    def d2_order(self) -> Array:
        r""":math:`\partial_{\nu\nu} \log K_\nu = \mathrm{Var}(u) > 0`."""
        return self.cov[..., 0, 0]


def _is_jax(xp) -> bool:
    return xp is jnp


def _stop_grad(x, xp):
    if _is_jax(xp):
        return jax.lax.stop_gradient(x)
    return x


def _logsumexp(a, xp, axis: int = -1, keepdims: bool = False):
    if _is_jax(xp):
        return jax.scipy.special.logsumexp(a, axis=axis, keepdims=keepdims)
    from scipy.special import logsumexp as np_logsumexp
    return np_logsumexp(a, axis=axis, keepdims=keepdims)


def _fori(n: int, body, init, xp):
    """``body(carry) -> carry``, unrolled in numpy and ``fori_loop`` in JAX."""
    if _is_jax(xp):
        return jax.lax.fori_loop(0, n, lambda _i, c: body(c), init)
    carry = init
    for _ in range(n):
        carry = body(carry)
    return carry


def _as_arrays(v, z, xp):
    v = xp.asarray(v, dtype=xp.float64)
    z = xp.asarray(z, dtype=xp.float64)
    if _is_jax(xp):
        shape = jnp.broadcast_shapes(v.shape, z.shape)
    else:
        shape = np.broadcast_shapes(np.shape(v), np.shape(z))
    v = xp.broadcast_to(v, shape)
    z = xp.broadcast_to(z, shape)
    tiny = xp.asarray(np.finfo(np.float64).tiny, dtype=xp.float64)
    z = xp.where(z < tiny, tiny, z)
    return v, z


def _ab_coeffs(v, z, xp):
    r"""Stable :math:`(\kappa, (\kappa+\nu)/2, (\kappa-\nu)/2)` with
    :math:`\kappa-\nu = z(z/(\kappa+\lvert\nu\rvert))` (mirrored for
    :math:`\nu<0`). Grouping avoids overflow of :math:`z^2` for
    :math:`z\gtrsim 10^{155}`."""
    kappa = xp.hypot(v, z)
    va = xp.abs(v)
    tiny = xp.asarray(np.finfo(np.float64).tiny, dtype=xp.float64)
    kp = kappa + va
    km = z * (z / xp.maximum(kp, tiny))
    pos = v >= 0
    a = xp.where(pos, 0.5 * kp, 0.5 * km)
    b = xp.where(pos, 0.5 * km, 0.5 * kp)
    return kappa, a, b


def _edge(v, a, b, side, k, P: float, xp, n_iters: int, *, log_coeff=None):
    r"""Outer :math:`s>0` such that :math:`g_k(\mathrm{side}\cdot s) \le -P`.

    The growing exponential has coefficient :math:`z e^{\mathrm{side}\,u_0}/2`.
    Its logarithm remains representable when the coefficient underflows.
    """
    coeff = xp.where(side > 0.0, a, b)
    other = xp.where(side > 0.0, b, a)
    hi_max = BESSEL_WINDOW_HI_MAX
    if log_coeff is None:
        log_coeff = xp.where(coeff > 0, xp.log(xp.where(coeff > 0, coeff, 1.0)), -np.inf)
    else:
        hi_max *= 2  # The centered window can span both tails in u.
    hi = xp.clip(xp.logaddexp(0.0, np.log(P) - log_coeff), 1.0, hi_max)

    def wider(s):
        growth = xp.exp(xp.minimum(log_coeff + s, np.log(np.finfo(float).max)))
        combo = (growth - other) * (-xp.expm1(-s))
        return (v + k) * side * s - combo > -P

    def double_step(hi):
        return xp.minimum(xp.where(wider(hi), hi * 2.0, hi), hi_max)

    hi = _fori(_N_DOUBLE, double_step, hi, xp)
    lo = xp.zeros_like(hi)

    def bisect_step(carry):
        lo, hi = carry
        mid = 0.5 * (lo + hi)
        grow = wider(mid)
        return xp.where(grow, mid, lo), xp.where(grow, hi, mid)

    _, hi = _fori(n_iters, bisect_step, (lo, hi), xp)
    return hi


def _geometry(v, z, xp, *, log_drop: float, tilt: int, n_iters: int):
    r"""Mode, :math:`\kappa`, and the tilt-covering window in :math:`x`.

    Monotonicity in :math:`k` puts the widest right/left edges at
    :math:`k=+\mathrm{tilt}` and :math:`k=-\mathrm{tilt}`, respectively.
    Both searches share one leading axis.
    """
    kappa, a, b = _ab_coeffs(v, z, xp)
    large = xp.abs(v) > z
    u0 = xp.where(large, xp.sign(v) * (xp.log(kappa + xp.abs(v)) - xp.log(z)),
                  xp.arcsinh(xp.where(large, 0.0, v) / z))
    side = xp.asarray([1.0, -1.0], dtype=xp.float64).reshape(
        (2,) + (1,) * kappa.ndim,
    )
    log_coeff = xp.log(z) - _LOG_TWO + side * u0
    edges = _edge(v, a, b, side, side * int(tilt), float(log_drop), xp, n_iters,
                  log_coeff=log_coeff)
    floor = xp.asarray(BESSEL_PANEL_FLOOR, dtype=xp.float64)
    x_lo = xp.minimum(-edges[1], -floor)
    x_hi = xp.maximum(edges[0], floor)
    return u0, kappa, a, b, x_lo, x_hi


def _nodes_and_logw(x_lo, x_hi, xp, n_nodes: int):
    r"""Return GL nodes and factored weights on :math:`[x_\mathrm{lo},0]\cup[0,x_\mathrm{hi}]`.

    Each weight is the exponential of its base log weight times the node's Jacobian factor.
    """
    if n_nodes == BESSEL_QUAD_NODES:
        t, t_sq, logw, left = _GL_J if _is_jax(xp) else _GL_NP
    else:
        t, t_sq, logw, left = _gl_nodes(n_nodes)
    width_lo, width_hi = xp.abs(x_lo), xp.abs(x_hi)
    a_lo = 1.0 / xp.sqrt(1.0 + xp.maximum(width_lo - n_nodes // 2, 0.0))
    a_hi = 1.0 / xp.sqrt(1.0 + xp.maximum(width_hi - n_nodes // 2, 0.0))
    log_ja_lo = xp.log(0.5 * width_lo * a_lo)
    log_ja_hi = xp.log(0.5 * width_hi * a_hi)

    edge = xp.where(left, x_lo[..., None], x_hi[..., None])
    width = xp.where(left, width_lo[..., None], width_hi[..., None])
    a = xp.where(left, a_lo[..., None], a_hi[..., None])
    log_ja = xp.where(left, log_ja_lo[..., None], log_ja_hi[..., None])
    inv_d = 1.0 / xp.sqrt(a + (1.0 - a) * t_sq)
    nodes = (0.5 * width) * (t * inv_d) + 0.5 * edge
    return nodes, logw + log_ja, inv_d * inv_d * inv_d


def _restore_scale(value, shift, xp):
    """Apply a log scale even when its exponential exceeds float64 range."""
    factor = xp.exp(0.25 * shift)
    with np.errstate(over="ignore") if xp is np else nullcontext():
        return (((value * factor) * factor) * factor) * factor


def _moments_from_weights(x, log_w, combo, kappa, z, u0, xp):
    r"""Centered Gram of the sufficient statistics and argument projections.

    The columns of the Gram factor are :math:`\sqrt{p_i}(s_i-E[s])`.
    Each column carries a log scale so both factors of a representable
    cross moment survive the matrix product. ``combo`` holds
    :math:`z(\cosh(u_0+x)-\cosh u_0)` on the same nodes.
    """
    log_p = log_w - _logsumexp(log_w, xp, axis=-1, keepdims=True)
    mag = -xp.expm1(-xp.abs(x)) * xp.sign(x)
    s = xp.stack([x, -mag, mag], axis=-1)
    growth = xp.stack([xp.zeros_like(x), xp.maximum(-x, 0.0), xp.maximum(x, 0.0)], axis=-1)
    log_weights = log_p[..., None] + growth
    shift = _stop_grad(xp.maximum(xp.max(log_weights, axis=-2), 0.0), xp)
    mean = xp.sum(xp.exp(log_weights - shift[..., None, :]) * s, axis=-2)

    half_log_p = 0.5 * log_p[..., None]
    peak = xp.max(half_log_p + growth, axis=-2)
    headroom = xp.clip(xp.max(peak, axis=-1, keepdims=True),
                       0.0, 0.25 * np.log(np.finfo(float).max))
    scale = _stop_grad(peak - headroom, xp)
    r = (xp.exp(half_log_p + growth - scale[..., None, :]) * s
         - xp.exp(half_log_p + (shift - scale)[..., None, :]) * mean[..., None, :])
    cov = xp.matmul(xp.swapaxes(r, -1, -2), r)
    cov = _restore_scale(cov, scale[..., None, :] + scale[..., :, None], xp)
    mean = _restore_scale(mean, shift, xp)

    p = xp.exp(log_p)
    ew = xp.sum(p * combo, axis=-1)
    dw = combo - ew[..., None]
    d_arg = -(kappa + ew) / z
    ratio = xp.sqrt(xp.sum(p * dw * dw, axis=-1)) / z
    overflow = ratio > np.sqrt(np.finfo(np.float64).max)
    safe = xp.where(overflow, 1.0, ratio)
    d2_arg = xp.where(overflow, xp.inf, safe * safe)
    rw = xp.exp(0.5 * log_p - scale[..., :1]) * dw
    mixed = _restore_scale(xp.sum(r[..., 0] * rw, axis=-1), 2 * scale[..., 0], xp)
    mixed -= xp.where(u0 == 0.0, _stop_grad(mixed, xp), 0.0)
    d2_order_arg = -mixed / z
    return mean, cov, d_arg, d2_arg, d2_order_arg


def _eval_quad(
    v, z, xp, *,
    scaled: bool = False,
    n_nodes: int = BESSEL_QUAD_NODES,
    log_drop: float = BESSEL_QUAD_LOG_DROP,
    tilt: int = BESSEL_WINDOW_TILT,
    n_iters: int = BESSEL_WINDOW_ITERS,
):
    r"""Evaluate the log integral and retain its nodes, weights and argument score.

    With ``scaled=True``, ``log_k`` includes the shift :math:`+z`.
    """
    v, z = _as_arrays(v, z, xp)
    v0 = _stop_grad(v, xp)
    z0 = _stop_grad(z, xp)
    u0, kappa0, _, _, x_lo, x_hi = _geometry(
        v0, z0, xp, log_drop=log_drop, tilt=tilt, n_iters=n_iters,
    )
    if scaled:
        root = xp.sqrt(z0)
        t = tilt / root
        radius = (t + xp.hypot(t, xp.sqrt(2.0 * log_drop))) / root
        x_lo = xp.maximum(x_lo, -radius)
        x_hi = xp.minimum(x_hi, radius)
    # Pair wide panels across u=0 when both signs carry mass.
    wide = xp.clip(xp.maximum(-x_lo, x_hi) / (n_nodes // 2) - 1.0, 0.0, 1.0)
    paired = wide * (1.0 - xp.tanh(v0 * u0) ** 2)
    radius_u = xp.maximum(-x_lo - u0, x_hi + u0)
    x, log_w_base, inv_d3 = _nodes_and_logw(
        x_lo - paired * (radius_u + x_lo), x_hi + paired * (radius_u - x_hi), xp, n_nodes,
    )
    x = x - (paired * u0)[..., None]
    half = 0.5 * x
    mid = u0[..., None] + half
    outward = xp.where(v0[..., None] >= 0.0, x, -x)
    growth = xp.maximum(xp.maximum(outward, 0.0), -outward - 2.0 * xp.abs(u0[..., None]))
    envelope = xp.exp((xp.log(kappa0 + xp.abs(v0)) - _LOG_TWO)[..., None] + growth)
    combo = (envelope * xp.sign(mid) * (-xp.expm1(-2.0 * xp.abs(mid)))
             * xp.sign(half) * (-xp.expm1(-xp.abs(x))))
    offset = v0 * (v0 / (kappa0 + z0)) if scaled else kappa0
    scale = z / z0
    log_weights_base = log_w_base + v[..., None] * x - scale[..., None] * combo
    peak = _stop_grad(xp.max(log_weights_base, axis=-1, keepdims=True), xp)
    alive = log_weights_base >= peak - log_drop
    log_f = xp.where(alive, log_weights_base - peak, -np.inf)
    log_n = peak[..., 0] + xp.log(xp.sum(inv_d3 * xp.exp(log_f), axis=-1))
    log_two = xp.asarray(_LOG_TWO, dtype=xp.float64)
    log_k = v * u0 - scale * offset + log_n - log_two
    # An exponential tilt in the Gram can recover mass outside the value mask.
    return log_k, u0, x, log_weights_base, inv_d3, combo, kappa0, z0


def _log_kve(v, z) -> Array:
    r"""Evaluate :math:`\log(e^z K_\nu(z))` on the frozen quadrature."""
    return _eval_quad(v, z, jnp, scaled=True)[0]


def _moments_xp(v, z, xp, **cfg) -> BesselMoments:
    log_k, u0, x, log_weights_base, inv_d3, combo, kappa, z = _eval_quad(v, z, xp, **cfg)
    log_weights = log_weights_base + xp.log(inv_d3)
    mean, cov, d_arg, d2_arg, d2_order_arg = _moments_from_weights(
        x, log_weights, combo, kappa, z, u0, xp,
    )
    return BesselMoments(
        log_k=log_k, u0=u0, mean=mean, cov=cov,
        d_arg=d_arg, d2_arg=d2_arg, d2_order_arg=d2_order_arg,
    )


def _log_kv_quad_jax(v, z) -> Array:
    return _eval_quad(v, z, jnp)[0]


def _log_kv_quad_cpu(v, z):
    return _eval_quad(v, z, np)[0]


def _moments_jax(v, z) -> BesselMoments:
    return _moments_xp(v, z, jnp)


def _moments_cpu(v, z) -> BesselMoments:
    return _moments_xp(v, z, np)


_BACKENDS = {
    'jax': (_log_kv_quad_jax, _moments_jax),
    'cpu': (_log_kv_quad_cpu, _moments_cpu),
}


def log_kv_moments(v, z, backend: str = 'jax') -> BesselMoments:
    r"""Log :math:`K_\nu(z)` and the moment bundle of the quadrature measure.

    One centered whole-line Gauss–Legendre kernel; ``backend`` selects the
    array library (JAX or NumPy), not a different approximation. Geometry
    is frozen under :func:`jax.lax.stop_gradient`, so the log-sum-exp
    identity is exact for any fixed nodes and

    .. math::

        \partial_\nu \log K = E[u], \qquad
        \partial_{\nu\nu} \log K = \mathrm{Var}(u) > 0.

    The reference grid for the first two derivatives covers :math:`10^{-10} \le z
    \le 10^8` and :math:`|\nu| \le 300`. For smaller arguments,
    :func:`log_kv` describes the tested orders and first-derivative accuracy.
    Moment fields can overflow independently. For example, at
    :math:`\nu=1/2`, :math:`\partial_{zz}\log K=1/(2z^2)`.

    Parameters
    ----------
    v : scalar or array
        Order (any real; :math:`\nu=0` is an ordinary point).
    z : scalar or array
        Positive argument. Subnormal inputs use the smallest normal float64
        argument for all fields, including the derivative views.
    backend : 'jax' or 'cpu', optional
        Array backend. ``'jax'`` is JIT-able and differentiable; ``'cpu'``
        is the same sums in NumPy.

    Returns
    -------
    BesselMoments
        ``log_k``, ``u0``, ``mean`` (shape ``(..., 3)``), ``cov``
        (shape ``(..., 3, 3)``). Jet views: ``d_order``, ``d_arg``,
        ``d2_order``, ``d2_order_arg``, ``d2_arg``. Argument jets
        (``d_arg``, ``d2_arg``, ``d2_order_arg``) are stored projections
        of :math:`w=2\sinh(u_0+x/2)\sinh(x/2)`, not affine images of
        ``cov``.

    Notes
    -----
    At normal arguments, ``jax.grad(lambda z: log_kv(v, z))(z)`` equals ``d_arg``.
    The order gradient equals ``d_order``. Both are
    derivatives of the frozen quadrature, not finite differences. GIG
    uses this bundle so :math:`\eta` and the Fisher come from one pass.
    """
    if backend not in _BACKENDS:
        raise ValueError(
            f"backend must be one of {list(_BACKENDS)}, got {backend!r}"
        )
    return _BACKENDS[backend][1](v, z)


def log_kv(v, z, backend: str = 'jax') -> jax.Array:
    r"""
    :math:`\log K_v(z)` — log modified Bessel function of the second kind.

    Parameters
    ----------
    v : scalar or array
        Order (any real; :math:`K_v = K_{-v}`; :math:`\nu=0` is ordinary).
    z : scalar or array
        Positive argument. The lower evaluation limit is the smallest normal
        float64, approximately :math:`2.225\times10^{-308}`. Positive subnormal
        inputs return the value at that limit and have zero argument gradient.
    backend : str, optional
        ``'jax'`` (default) or ``'cpu'``. Both use the same quadrature;
        ``'jax'`` is JIT-able and differentiable.

    Returns
    -------
    jax.Array
        Same broadcast shape as ``(v, z)``.

    Notes
    -----
    A 192-point Gauss–Legendre sum of the whole-line integrand for
    :math:`K_\nu`. At normal arguments, ``jax.grad`` with respect to ``z`` equals
    :func:`log_kv_moments` ``d_arg``; with respect to ``v`` it equals
    ``d_order``.

    Tiny-argument tests reach the float64 floor at orders
    :math:`0, 0.3, 0.5, 1, 2.5, -1.7, 50`. On that grid the nonzero orders
    have relative errors below :math:`10^{-9}` in value and :math:`10^{-7}`
    in representable first derivatives. At order zero the value and argument
    derivative have relative errors below :math:`5\times10^{-10}` and
    :math:`10^{-5}`, respectively.

    At :math:`\nu=1/2` on float64 JAX 0.9.1 CPU, the argument Hessian is
    NaN from the normal floor through :math:`2.2013224863670844\times10^{-307}`.
    It is :math:`+\infty` from the next float through approximately
    :math:`5.27384330743153\times10^{-155}`, where :math:`1/(2z^2)` overflows.
    The NaN boundary depends on the order. It occurs when a retained node's
    scaled cosh difference times :math:`1/z` overflows during autodiff.

    Examples
    --------
    Evaluate at a single point (JAX backend, JIT-able).
    Enable float64 before importing normix:

    >>> import jax
    >>> jax.config.update("jax_enable_x64", True)
    >>> import jax.numpy as jnp
    >>> from normix import log_kv
    >>> float(log_kv(v=0.5, z=1.0))        # doctest: +ELLIPSIS
    -0.774...

    CPU backend (same kernel in NumPy):

    >>> float(log_kv(v=0.5, z=1.0, backend='cpu'))  # doctest: +ELLIPSIS
    -0.774...

    Symmetry :math:`K_v(z) = K_{-v}(z)`:

    >>> abs(float(log_kv(0.5, 2.0)) - float(log_kv(-0.5, 2.0))) < 1e-10
    True

    Differentiable via JAX:

    >>> import jax
    >>> dlogkv_dz = jax.grad(lambda z: log_kv(0.5, z))(jnp.array(1.0))
    >>> float(dlogkv_dz) < 0   # K_v decreases with z
    True
    """
    if backend == 'cpu':
        return _BACKENDS['cpu'][0](v, z)
    return _BACKENDS['jax'][0](v, z)
