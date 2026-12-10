"""
Generic RVS utilities for univariate distributions.

:func:`build_pinv_table` builds a quantile table from any univariate
log-kernel in pure JAX (trapezoidal CDF on a :math:`w`-grid).  Distributions
supply ``log_kernel(w)`` from their own ``log_prob`` (plus a Jacobian when
working in :math:`w = \\log x`).  :class:`QuantileTable` holds the grids for
amortised ``cdf`` / ``ppf`` / ``rvs``; :func:`rvs_pinv` samples via inverse
lookup.
"""
from __future__ import annotations

from typing import Callable, Optional

import equinox as eqx
import jax
import jax.numpy as jnp


class QuantileTable(eqx.Module):
    r"""Frozen PINV quantile table (a pytree — jit/vmap/scan-safe).

    Built once via :func:`build_pinv_table` (or a distribution's
    :meth:`quantile_table`); reuse across repeated ``cdf`` / ``ppf`` /
    ``rvs`` calls so the 4000-point grid is not rebuilt each time.
    """

    u_grid: jax.Array
    x_grid: jax.Array

    def cdf(self, x: jax.Array) -> jax.Array:
        r"""CDF lookup :math:`F(x)` via linear interpolation on the table."""
        x = jnp.asarray(x, dtype=jnp.float64)
        return jnp.interp(x, self.x_grid, self.u_grid, left=0.0, right=1.0)

    def ppf(self, q: jax.Array) -> jax.Array:
        r"""Quantile lookup :math:`F^{-1}(q)` via linear interpolation."""
        q = jnp.asarray(q, dtype=jnp.float64)
        return jnp.interp(q, self.u_grid, self.x_grid)

    def rvs(self, n: int, seed: int = 42) -> jax.Array:
        r"""Inverse-CDF sample of size ``n`` from this table."""
        key = jax.random.PRNGKey(seed)
        return rvs_pinv(key, self.u_grid, self.x_grid, n)


def _tail_extent(
    log_kernel: Callable[[jax.Array], jax.Array],
    mode: jax.Array,
    signed_scale: jax.Array,
    thresh: jax.Array,
) -> jax.Array:
    r"""Find the density cutoff along a sinh grid by bisecting in :math:`\log t`."""
    finfo = jnp.finfo(mode.dtype)
    t_max = 0.5 * jnp.log(finfo.max)

    def body(_, carry):
        lo, hi = carry
        mid = 0.5 * (lo + hi)
        below = ~(log_kernel(mode + signed_scale * jnp.sinh(jnp.exp(mid))) >= thresh)
        return jnp.where(below, lo, mid), jnp.where(below, mid, hi)

    lo, _ = jax.lax.fori_loop(0, 64, body, (jnp.log(finfo.tiny), jnp.log(t_max)))
    return jnp.exp(lo)


def build_pinv_table(
    log_kernel: Callable[[jax.Array], jax.Array],
    mode: jax.Array,
    *,
    scale: float | jax.Array = 1.0,
    x_of_w: Optional[Callable[[jax.Array], jax.Array]] = None,
    n_grid: int = 4000,
    tail_eps: float = 1e-14,
) -> tuple[jax.Array, jax.Array]:
    r"""Build a PINV quantile table on a grid uniform in :math:`t`.

    The trapezoidal rule integrates on :math:`w = m + s\sinh(t)`,
    where :math:`m` is the anchor and :math:`s` is the body width.
    If the anchor is an integrable pole, it lies halfway between two knots in :math:`t`.

    Parameters
    ----------
    log_kernel
        Callable ``w -> log f(w)`` for a univariate density on the
        *internal* :math:`w`-axis.  For support :math:`(0, \infty)` with
        :math:`w = \log x`, pass ``log_kernel(w) = log_prob(exp(w)) + w``.
        For support :math:`\mathbb{R}` with :math:`w = x`, pass
        ``log_kernel(w) = log_prob(w)``.
    mode
        Anchor on the :math:`w`-axis for the two tail searches.
    scale
        Positive body width in :math:`w` units.
    x_of_w
        Map internal :math:`w` to the observation axis (default identity).
        Use ``jnp.exp`` when :math:`w = \log x`.
    n_grid
        Number of grid points for the trapezoidal CDF.
    tail_eps
        Density at each grid edge as a fraction of the anchor density.
        At a pole, the reference density is taken one body width to the right.

    Returns
    -------
    u_grid, x_grid
        JAX arrays of shape ``(n_grid,)`` — trapezoidal CDF values and
        corresponding :math:`x` values for ``jnp.interp`` in ``ppf`` /
        ``cdf``.
    """
    if x_of_w is None:
        x_of_w = lambda w: w

    mode = jnp.asarray(mode, dtype=jnp.float64)
    scale = jnp.asarray(scale, dtype=jnp.float64)
    log_anchor = log_kernel(mode)
    at_pole = jnp.isposinf(log_anchor)
    log_ref = jax.lax.cond(at_pole, lambda: log_kernel(mode + scale), lambda: log_anchor)
    thresh = log_ref + jnp.log(tail_eps)

    t_left = _tail_extent(log_kernel, mode, -scale, thresh)
    t_right = _tail_extent(log_kernel, mode, scale, thresh)
    steps = jnp.asarray(n_grid - 1, dtype=mode.dtype)
    dt = (t_left + t_right) / steps
    shift = jnp.where(at_pole, jnp.remainder(t_left, dt) - dt / 2, 0.0)
    left = t_left - shift
    right = t_right + shift
    finfo = jnp.finfo(mode.dtype)
    span = jnp.maximum(jnp.maximum(left, right), finfo.tiny)
    u = jnp.linspace(-left / span, right / span, n_grid)
    z = u * span
    # scale * sinh(u * span) = (scale * span) * u * sinh(z) / z
    small = jnp.abs(z) <= jnp.sqrt(6 * finfo.eps)
    w_grid = mode + (scale * span) * (u * jnp.where(small, 1.0, jnp.sinh(z) / z))

    log_f = jax.vmap(log_kernel)(w_grid)
    f = jnp.exp(log_f - jnp.max(log_f))
    dw = jnp.diff(w_grid)
    avg_f = 0.5 * (f[:-1] + f[1:])
    cdf_inner = jnp.cumsum(avg_f * dw)
    cdf = jnp.concatenate([jnp.zeros(1, dtype=jnp.float64), cdf_inner])
    cdf = cdf / cdf[-1]
    cdf = cdf.at[0].set(0.0).at[-1].set(1.0)
    x_grid = jax.vmap(x_of_w)(w_grid)
    return cdf, x_grid


def rvs_pinv(
    key: jax.Array,
    u_grid: jax.Array,
    x_grid: jax.Array,
    n: int,
) -> jax.Array:
    r"""Sample *n* observations via numerical inverse CDF.

    Parameters
    ----------
    key
        JAX PRNG key.
    u_grid, x_grid
        Arrays returned by :func:`build_pinv_table`.
    n
        Sample size.

    Returns
    -------
    samples
        Array of shape ``(n,)``.
    """
    u = jax.random.uniform(key, (n,), dtype=jnp.float64)
    return jnp.interp(u, u_grid, x_grid)
