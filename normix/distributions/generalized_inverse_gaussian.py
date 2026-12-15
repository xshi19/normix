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

**Log-Partition Triad Overrides:**

- ``_log_partition_from_theta`` : JAX, uses ``log_kv(backend='jax')``
- ``_grad_log_partition``       : affine image of one ``log_kv_moments`` call
- ``_hessian_log_partition``    : :math:`H = D\\,\\mathrm{cov}\\,D` from the same bundle
- ``_log_partition_cpu``        : numpy + ``log_kv(backend='cpu')``
- ``_grad_log_partition_cpu`` : same affine image, NumPy backend
- ``_hessian_log_partition_cpu``: same covariance, NumPy backend
"""
from __future__ import annotations

import operator
from functools import partial
from typing import Optional, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from normix.utils.bessel import log_kv, log_kv_moments, _ab_coeffs, _edge, _log_kve, _moments_xp
from normix.utils.quadrature import DiscreteMeasure
from normix.utils.rvs import QuantileTable, build_pinv_table
from normix.exponential_family import ExponentialFamily, _check_backend
from normix.utils.constants import (
    SCENARIO_QUAD_NODES, SCENARIO_QUAD_PANELS,
    SCENARIO_WINDOW_TILTS, SCENARIO_LOG_Y_MAX,
    LOG_EPS, TINY, GIG_DEGEN_THRESHOLD, BESSEL_QUAD_LOG_DROP,
    BESSEL_QUAD_NODES, BESSEL_WINDOW_ITERS, BESSEL_WINDOW_HI_MAX,
    THETA_FLOOR, GIG_THETA_PERTURB,
)
from normix.fitting.eta import _pack_gig_eta, _unpack_gig_eta
from normix.fitting.solvers import (
    solve_bregman, solve_bregman_multistart,
    make_jit_newton_solver, _require_solved_theta,
)


def _gig_boundaries(p, a, b):
    """Identify the exact gamma and inverse-gamma laws."""
    return (b == 0) & (a > 0) & (p > 0), (a == 0) & (b > 0) & (p < 0)


def _wide_bessel_moments(p, z, xp=jnp):
    """Resolve the tilted tails on the wider quadrature panels at small arguments."""
    return _moments_xp(p, z, xp, n_nodes=2 * BESSEL_QUAD_NODES)


@jax.custom_vjp
def _boundary_moment(value, zero_rate, alpha, beta, order):
    r"""Add the one-sided rate derivative of :math:`E[Z^q]` for gamma :math:`Z=X` or :math:`1/X`."""
    return value


def _boundary_moment_fwd(value, zero_rate, alpha, beta, order):
    return value, (value, alpha, beta, order)


def _boundary_moment_bwd(residuals, cotangent):
    value, alpha, beta, order = residuals
    active = (cotangent != 0) & (order != 0)
    finite = (alpha > 1) & (alpha + order > 1)
    denominator = jnp.where(finite, (alpha - 1) * (alpha + order - 1), 1.0)
    slope = 0.5 * beta * order * jnp.where(active & finite, value, 0.0) / denominator
    slope = jnp.where(finite, slope, jnp.copysign(jnp.inf, order))
    return cotangent, cotangent * jnp.where(active, slope, 0.0), None, None, None


_boundary_moment.defvjp(_boundary_moment_fwd, _boundary_moment_bwd)


def _gig_degeneracy_flags(p, a, b, xp):
    r"""Small-:math:`z` GIG limit predicate and off-domain flag.

    The one-term Gamma / InverseGamma form is used iff

    .. math::

        z < z_{\max} \quad\text{and}\quad |p|\log(2/z) > C,

    with :math:`z_{\max}=` ``GIG_DEGEN_THRESHOLD`` (bounds the
    :math:`O(z^2)` remainder) and :math:`C=` ``BESSEL_QUAD_LOG_DROP``
    (bounds the :math:`\rho_{|p|}` truncation). Form is
    :math:`\operatorname{sign}(p)`. Combinations outside :math:`\Theta`
    (:math:`b=0,\,p\le 0`; :math:`a=0,\,p\ge 0`) set ``off_theta``.
    """
    p = xp.asarray(p, dtype=xp.float64)
    a = xp.maximum(xp.asarray(a, dtype=xp.float64), 0.0)
    b = xp.maximum(xp.asarray(b, dtype=xp.float64), 0.0)
    z = xp.sqrt(a * b)
    inf = xp.asarray(np.inf, dtype=xp.float64)
    tiny = xp.asarray(np.finfo(np.float64).tiny, dtype=xp.float64)
    log_2_over_z = xp.where(z > 0.0, xp.log(2.0 / xp.maximum(z, tiny)), inf)
    # np.where evaluates both arms: avoid 0 * +∞ → NaN when p=0, z=0.
    safe_log = xp.where(p == 0.0, xp.zeros_like(log_2_over_z), log_2_over_z)
    nats = xp.abs(p) * safe_log
    use_limit = (z < GIG_DEGEN_THRESHOLD) & (nats > BESSEL_QUAD_LOG_DROP)
    off_theta = ((b <= 0.0) & (p <= 0.0)) | ((a <= 0.0) & (p >= 0.0))
    use_gamma = use_limit & (p > 0.0) & (a > 0.0)
    use_invg = use_limit & (p < 0.0) & (b > 0.0)
    return use_gamma, use_invg, off_theta, z


def _log_gig_partition(p, a, b, *, split_decay=False):
    r"""Log integral of :math:`w^{p-1}\exp[-(aw+b/w)/2]` over positive :math:`w`.

    With ``split_decay``, return :math:`(\psi+\sqrt{ab},\sqrt a,\sqrt b)`
    in the interior and :math:`(\psi,0,0)` on a face.
    """
    gamma, invg, divergent, _ = _gig_degeneracy_flags(p, a, b, jnp)
    divergent = divergent | (a < 0) | (b < 0)
    interior = ~(gamma | invg | divergent)
    a_safe = jnp.where(interior, a, 1.0)
    b_safe = jnp.where(interior, b, 1.0)
    sqrt_a, sqrt_b = jnp.sqrt(a_safe), jnp.sqrt(b_safe)
    z = sqrt_a * sqrt_b
    if isinstance(p, float) and p == -0.5:
        log_k = 0.5 * (np.log(np.pi / 2) - jnp.log(z))
    else:
        log_k = _log_kve(jnp.where(interior, p, 0.0), z)
    scaled = np.log(2.0) + 0.5 * p * (jnp.log(b_safe) - jnp.log(a_safe)) + log_k

    shape = jnp.where(gamma, p, jnp.where(invg, -p, 1.0))
    rate = jnp.where(gamma, a, jnp.where(invg, b, 1.0))
    face = jax.scipy.special.gammaln(shape) - shape * (jnp.log(rate) - np.log(2.0))
    other_rate = jnp.where(gamma, b, a)
    zero_rate = jnp.where((shape > 1) & (other_rate == 0), other_rate, 0.0)
    face -= (0.25 * rate) * zero_rate / jnp.where(shape > 1, shape - 1.0, 1.0)
    face = jnp.where(divergent, jnp.inf, face)
    if split_decay:
        return (jnp.where(interior, scaled, face),
                jnp.where(interior, sqrt_a, 0.0), jnp.where(interior, sqrt_b, 0.0))
    return jnp.where(interior, scaled - z, face)


def _log_gig_partition_ratio(p, a, b, d, q, w2):
    r""":math:`\psi(p-d/2,a+w^2,b+Q)-\psi(p,a,b)` for a normal mixture."""
    prior, sa, sb = _log_gig_partition(p, a, b, split_decay=True)
    post, sA, sB = _log_gig_partition(p - 0.5 * d, a + w2, b + q, split_decay=True)
    both_interior = (sa > 0) & (sA > 0)
    dz = (sA * (q / jnp.where(both_interior, sB + sb, 1.0))
          + sb * (w2 / jnp.where(both_interior, sA + sa, 1.0)))
    return (post - prior) - jnp.where(both_interior, dz, sA * sB - sa * sb)


_GIG_RVS_TINY64 = jnp.finfo(jnp.float64).tiny
_GIG_TDR_DOUBLE_ITERS = 8
_GIG_TDR_MAX_ROUNDS = 256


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


def _gig_psi(u, p, c_R, c_L):
    r""":math:`\psi(u)=p u - \tfrac{c_R}{2}\operatorname{expm1}(u)
    - \tfrac{c_L}{2}\operatorname{expm1}(-u)`."""
    return p * u - 0.5 * c_R * jnp.expm1(u) - 0.5 * c_L * jnp.expm1(-u)


def _gig_dpsi(u, p, c_R, c_L):
    return p - 0.5 * c_R * jnp.exp(u) + 0.5 * c_L * jnp.exp(-u)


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
        return _gig_psi(side * x, p, c_R, c_L)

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


def _gig_tdr_setup(p, a, b):
    r"""Devroye :math:`e^{-1}` TDR envelope in :math:`(p,z,s)` coordinates."""
    tiny = jnp.asarray(np.finfo(np.float64).tiny)
    z = jnp.maximum(jnp.sqrt(a) * jnp.sqrt(b), tiny)
    w0 = _gig_log_mode(p, a, b)
    r = jnp.hypot(p, z)
    abs_p = jnp.abs(p)
    A = r + abs_p
    B = z * (z / jnp.maximum(A, tiny))
    c_R = jnp.where(p >= 0.0, A, B)
    c_L = jnp.where(p >= 0.0, B, A)
    t = _gig_tdr_root(p, c_R, c_L, 1.0)
    sm = _gig_tdr_root(p, c_R, c_L, -1.0)
    zeta = jnp.maximum(-_gig_dpsi(t, p, c_R, c_L), tiny)
    xi = jnp.maximum(_gig_dpsi(-sm, p, c_R, c_L), tiny)
    tp = t - 1.0 / zeta
    sp = sm - 1.0 / xi
    return dict(
        w0=w0, p=p, c_R=c_R, c_L=c_L,
        t=t, s=sm, zeta=zeta, xi=xi, tp=tp, sp=sp, area=t + sm,
    )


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
    accept = jnp.log(W) <= _gig_psi(u, env["p"], env["c_R"], env["c_L"]) - h
    return u, accept


def _gig_rvs_boundary(key: jax.Array, p, a, b, n: int) -> jax.Array:
    r"""Exact :math:`a=0` or :math:`b=0`: Gamma, InverseGamma, or off-:math:`\Theta` NaN.

    TDR is defined for :math:`a,b>0`. The small-:math:`z` interior limit
    is still sampled by TDR; this path is only the exact boundary.
    """
    alpha_g = jnp.maximum(p, LOG_EPS)
    beta_g = jnp.maximum(a / 2.0, LOG_EPS)
    alpha_ig = jnp.maximum(-p, LOG_EPS)
    beta_ig = jnp.maximum(b / 2.0, LOG_EPS)
    g = jax.random.gamma(key, alpha_g, shape=(n,), dtype=jnp.float64)
    x_gamma = g / beta_g
    g_ig = jax.random.gamma(key, alpha_ig, shape=(n,), dtype=jnp.float64)
    x_invg = beta_ig / g_ig
    use_gamma = (b <= 0.0) & (p > 0.0) & (a > 0.0)
    use_invg = (a <= 0.0) & (p < 0.0) & (b > 0.0)
    nan = jnp.full((n,), jnp.nan, dtype=jnp.float64)
    return jnp.where(use_gamma, x_gamma, jnp.where(use_invg, x_invg, nan))


def _gig_rvs_tdr(key: jax.Array, p, a, b, n: int) -> jax.Array:
    r"""TDR on :math:`w=\log x` for :math:`a,b>0`.

    Envelope tangents at the :math:`e^{-1}` level of the centred log-density
    :math:`\psi`; :func:`jax.lax.while_loop` redraws only unaccepted columns.
    A column that exhausts ``_GIG_TDR_MAX_ROUNDS`` is NaN, never a reject.
    """
    env = _gig_tdr_setup(p, a, b)

    def cond(state):
        _key, done, _u, i = state
        return (~done.all()) & (i < _GIG_TDR_MAX_ROUNDS)

    def body(state):
        key, done, u_out, i = state
        key, sub = jax.random.split(key)
        u, accept = _gig_tdr_propose(sub, env, n)
        u_out = jnp.where(done, u_out, jnp.where(accept, u, u_out))
        return key, done | accept, u_out, i + 1

    u0 = jnp.zeros((n,), dtype=jnp.float64)
    done0 = jnp.zeros((n,), dtype=bool)
    i0 = jnp.asarray(0, dtype=jnp.int32)
    _, done, u, _ = jax.lax.while_loop(cond, body, (key, done0, u0, i0))
    u = jnp.where(done, u, jnp.nan)
    return jnp.exp(env["w0"] + u)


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
        lambda _: _gig_rvs_boundary(key, p, a, b, n),
        lambda _: _gig_rvs_tdr(key, p, a, b, n),
        None,
    )


class GeneralizedInverseGaussian(ExponentialFamily):
    r"""
    Generalized Inverse Gaussian distribution.

    The shape :math:`p` is real for :math:`a,b>0`. The boundary
    :math:`a=0<b` requires :math:`p<0`, and :math:`b=0<a` requires :math:`p>0`.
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
        log_rate = jnp.log(self.a / 2.0)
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

    def _gig_layout_eta(self, backend: str = "jax"):
        r"""GIG-layout :math:`(E[\log X], E[1/X], E[X])` as :math:`(\eta_{\mathrm{fin}}, m, v)`.

        At the Gamma (:math:`b\to 0`) or InverseGamma (:math:`a\to 0`) boundary
        the possibly-infinite moment uses the closed-form subordinator split;
        in the interior all moments are finite Bessel ratios. ``backend`` is
        accepted for a uniform subordinator signature; the interior branch
        uses the JAX moment bundle (KL calls this at the default).
        """
        del backend
        return self._gig_layout_eta_split()

    def _gig_layout_eta_split(self):
        r"""Degenerate-aware split. See ``_gig_layout_eta``."""
        p, a, b = self.p, self.a, self.b
        use_gamma, use_invg, _, _ = _gig_degeneracy_flags(p, a, b, jnp)

        alpha_g = jnp.maximum(p, LOG_EPS)
        beta_g = jnp.maximum(a / 2.0, LOG_EPS)
        E_log_g = jax.scipy.special.digamma(alpha_g) - jnp.log(beta_g)
        E_X_g = alpha_g / beta_g
        m_g = jnp.where(alpha_g > 1.0, beta_g / (alpha_g - 1.0), jnp.inf)
        eta_g = jnp.array([E_log_g, 0.0, E_X_g])
        v_g = jnp.array([0.0, 1.0, 0.0])

        alpha_ig = jnp.maximum(-p, LOG_EPS)
        beta_ig = jnp.maximum(b / 2.0, LOG_EPS)
        E_log_ig = jnp.log(beta_ig) - jax.scipy.special.digamma(alpha_ig)
        E_inv_ig = alpha_ig / beta_ig
        m_ig = jnp.where(alpha_ig > 1.0, beta_ig / (alpha_ig - 1.0), jnp.inf)
        eta_ig = jnp.array([E_log_ig, E_inv_ig, 0.0])
        v_ig = jnp.array([0.0, 0.0, 1.0])

        eta_int = type(self)._grad_log_partition(self.natural_params())
        m_int = jnp.zeros((), dtype=eta_int.dtype)
        v_int = jnp.zeros_like(eta_int)

        eta = jnp.where(use_gamma, eta_g, jnp.where(use_invg, eta_ig, eta_int))
        m = jnp.where(use_gamma, m_g, jnp.where(use_invg, m_ig, m_int))
        v = jnp.where(use_gamma, v_g, jnp.where(use_invg, v_ig, v_int))
        return eta, m, v

    def _divergence_eta(self):
        r"""Degenerate-aware GIG split mirroring the :math:`\psi` branches."""
        return self._gig_layout_eta()

    # ------------------------------------------------------------------
    # Tier 1: Exponential family interface
    # ------------------------------------------------------------------

    @staticmethod
    def _log_partition_from_theta(theta: jax.Array) -> jax.Array:
        r"""
        :math:`\psi(\theta) = \log 2 + \log K_p(\sqrt{ab}) + (p/2)(\log b - \log a)`.

        Small-:math:`z` limit (see ``_gig_degeneracy_flags``): Gamma
        if :math:`p>0`, InverseGamma if :math:`p<0`. Otherwise the Bessel
        kernel on ``(a_safe, b_safe)`` as in ``_grad_log_partition``.
        Off :math:`\Theta` returns :math:`+\infty`. Clamps on the Gamma /
        InverseGamma branches are unselected-branch guards.
        """
        p = theta[0] + 1.0
        b = jnp.maximum(-2.0 * theta[1], 0.0)
        a = jnp.maximum(-2.0 * theta[2], 0.0)
        use_gamma, use_invg, off_theta, _ = _gig_degeneracy_flags(p, a, b, jnp)

        _, _, _, z_safe, log_sqrt_ba = (
            GeneralizedInverseGaussian._unpack_safe(theta, jnp, LOG_EPS)
        )
        psi_bessel = jnp.log(2.0) + log_kv(p, z_safe) + p * log_sqrt_ba

        alpha_g = jnp.maximum(p, LOG_EPS)
        beta_g = jnp.maximum(a / 2.0, LOG_EPS)
        psi_gamma = (jax.scipy.special.gammaln(alpha_g)
                     - alpha_g * jnp.log(beta_g))

        alpha_ig = jnp.maximum(-p, LOG_EPS)
        beta_ig = jnp.maximum(b / 2.0, LOG_EPS)
        psi_invgamma = (jax.scipy.special.gammaln(alpha_ig)
                        - alpha_ig * jnp.log(beta_ig))

        psi = jnp.where(
            use_gamma, psi_gamma,
            jnp.where(use_invg, psi_invgamma, psi_bessel),
        )
        return jnp.where(off_theta, jnp.inf, psi)

    def natural_params(self) -> jax.Array:
        return jnp.array([self.p - 1.0, -self.b / 2.0, -self.a / 2.0])

    def log_partition(self) -> jax.Array:
        r""":math:`\psi(\theta)` at current parameters.

        A module-level :func:`jax.jit` of ``_log_partition_from_theta``
        (see ``_gig_log_partition_jit``). Without it, a scalar call runs
        the eager 192-point :func:`~normix.utils.bessel.log_kv` quadrature
        — about a second per E-step when conjugacy asks for prior
        :math:`\psi` via ``subordinator().to_gig().log_partition()``.
        """
        return _gig_log_partition_jit(self.natural_params())

    @staticmethod
    def sufficient_statistics(x: jax.Array) -> jax.Array:
        x = jnp.asarray(x, dtype=jnp.float64)
        return jnp.array([jnp.log(x), 1.0 / x, x])

    @staticmethod
    def log_base_measure(x: jax.Array) -> jax.Array:
        return jnp.where(x > 0, jnp.zeros((), jnp.float64), -jnp.inf)

    # ------------------------------------------------------------------
    # Tier 2: η and Fisher as an affine image of one Bessel moment bundle
    # ------------------------------------------------------------------

    @staticmethod
    def _unpack_safe(theta, xp, floor: float):
        r"""``p, a_safe, b_safe, z=\sqrt{ab}, \tfrac12\log(b/a)``."""
        theta = xp.asarray(theta, dtype=xp.float64)
        p = theta[0] + 1.0
        b_safe = xp.maximum(-2.0 * theta[1], floor)
        a_safe = xp.maximum(-2.0 * theta[2], floor)
        tiny = xp.asarray(np.finfo(np.float64).tiny, dtype=xp.float64)
        z = xp.sqrt(xp.maximum(a_safe * b_safe, tiny))
        log_sqrt_ba = 0.5 * (xp.log(b_safe) - xp.log(a_safe))
        return p, a_safe, b_safe, z, log_sqrt_ba

    @staticmethod
    def _eta_H_from_moments(m, a_safe, b_safe, log_sqrt_ba, xp):
        r"""GIG :math:`\eta` and :math:`H=\mathrm{Cov}[t(X)]` from one bundle.

        With :math:`u = \log X - \tfrac12\log(b/a)` identified with the
        Bessel coordinate and :math:`s=(x,\mathrm{expm1}(-x),\mathrm{expm1}(x))`,

        .. math::

            \eta = \bigl(u_0+\tfrac12\log(b/a)+E[x],\;
            s_{-}(1+E[s_1]),\; s_{+}(1+E[s_2])\bigr),
            \qquad H = D\,\mathrm{cov}(s)\,D,

        where :math:`s_{-}=\sqrt{a/b}\exp(-u_0)`, :math:`s_{+}=\sqrt{b/a}\exp(u_0)` and
        :math:`D=\mathrm{diag}(1,s_{-},s_{+})`. No Bessel ratios, no
        :math:`p\pm 1` evaluations.
        """
        u0 = m.u0
        scale_minus = xp.exp(0.5 * (xp.log(a_safe) - xp.log(b_safe)) - u0)
        scale_plus = xp.exp(log_sqrt_ba + u0)
        eta0 = u0 + log_sqrt_ba + m.mean[..., 0]
        eta1 = scale_minus * (1.0 + m.mean[..., 1])
        eta2 = scale_plus * (1.0 + m.mean[..., 2])
        eta = xp.stack([eta0, eta1, eta2], axis=-1)
        scales = xp.stack(
            [xp.ones_like(scale_minus), scale_minus, scale_plus], axis=-1,
        )
        H = m.cov * scales[..., :, None] * scales[..., None, :]
        return eta, H

    @classmethod
    def _grad_log_partition(cls, theta: jax.Array) -> jax.Array:
        r"""
        :math:`\nabla\psi(\theta) = [E[\log X],\; E[1/X],\; E[X]]` from
        one :func:`~normix.utils.bessel.log_kv_moments` call.

        Exact gamma and inverse-gamma boundaries use their analytical
        moments. Safe inputs keep the unused Bessel branch differentiable
        at zero rates, where :math:`\partial\sqrt{ab}/\partial a` can diverge.
        """
        eta, _ = cls._eta_psi_from_pab_jax(theta[0] + 1.0, -2.0 * theta[2], -2.0 * theta[1])
        return eta

    @classmethod
    def _hessian_log_partition(cls, theta: jax.Array) -> jax.Array:
        r"""
        :math:`\nabla^2\psi(\theta)=\mathrm{Cov}[t(X)]`.

        One :func:`~normix.utils.bessel.log_kv_moments` call; the GIG
        sufficient statistic is an affine image of
        :math:`(x, e^{-x}-1, e^{x}-1)`. The dense matrix is PSD to
        rounding; its smallest eigenvalue has relative error
        :math:`O(\varepsilon z)` from residual cancellation in ``cov``.
        Valid in the non-degenerate regime
        (:math:`\sqrt{ab} \gg` ``GIG_DEGEN_THRESHOLD``). Newton applies
        relative Tikhonov ``HESSIAN_DAMPING * tr(H_θ)/n`` in θ-space
        before the bound sandwich.
        """
        p, a_safe, b_safe, z, log_sqrt_ba = cls._unpack_safe(
            theta, jnp, LOG_EPS,
        )
        m = log_kv_moments(p, z, backend='jax')
        _, H = cls._eta_H_from_moments(m, a_safe, b_safe, log_sqrt_ba, jnp)
        return H

    # ------------------------------------------------------------------
    # Tier 3: CPU overrides (numpy, same kernel)
    # ------------------------------------------------------------------

    @classmethod
    def _log_partition_cpu(cls, theta) -> float:
        r""":math:`\psi(\theta)` via numpy + ``log_kv(backend='cpu')``. Accepts numpy or JAX arrays."""
        theta = np.asarray(theta, dtype=np.float64)
        p = theta[0] + 1.0
        b = max(-2.0 * theta[1], 0.0)
        a = max(-2.0 * theta[2], 0.0)
        use_gamma, use_invg, off_theta, _ = _gig_degeneracy_flags(p, a, b, np)

        if bool(np.asarray(off_theta)):
            return float(np.inf)
        if bool(np.asarray(use_gamma)):
            from scipy.special import gammaln
            alpha = max(p, TINY)
            beta = max(a / 2.0, TINY)
            return float(gammaln(alpha) - alpha * np.log(beta))
        if bool(np.asarray(use_invg)):
            from scipy.special import gammaln
            alpha = max(-p, TINY)
            beta = max(b / 2.0, TINY)
            return float(gammaln(alpha) - alpha * np.log(beta))

        _, _, _, z_safe, log_sqrt_ba = cls._unpack_safe(theta, np, TINY)
        return float(
            np.log(2.0) + log_kv(p, z_safe, backend='cpu') + p * log_sqrt_ba
        )

    @classmethod
    def _grad_log_partition_cpu(cls, theta) -> np.ndarray:
        r""":math:`\nabla\psi(\theta)` via ``log_kv_moments(backend='cpu')``."""
        eta, _ = cls._eta_psi_from_pab(theta[0] + 1.0, -2.0 * theta[2], -2.0 * theta[1], np)
        return np.asarray(eta, dtype=np.float64)

    @classmethod
    def _hessian_log_partition_cpu(cls, theta) -> np.ndarray:
        r""":math:`\nabla^2\psi(\theta)` via the same CPU moment bundle."""
        p, a_safe, b_safe, z, log_sqrt_ba = cls._unpack_safe(
            theta, np, TINY,
        )
        m = log_kv_moments(p, z, backend='cpu')
        _, H = cls._eta_H_from_moments(m, a_safe, b_safe, log_sqrt_ba, np)
        return np.asarray(H, dtype=np.float64)

    # ------------------------------------------------------------------
    # Batch CPU expectation parameters (used by JointNormalMixture E-step)
    # ------------------------------------------------------------------

    @staticmethod
    def expectation_params_batch(
        p, a, b, backend: str = 'jax'
    ) -> jax.Array:
        """
        Vectorized η for arrays of (p, a, b), each shape (N,).
        Returns (N, 3) array where columns are [E_log_X, E_inv_X, E_X].

        Both backends use closed forms on the boundaries and one batched
        ``log_kv_moments`` call in the interior (JAX or NumPy kernel).
        """
        if backend == 'cpu':
            eta, _ = GeneralizedInverseGaussian._expectation_params_batch_cpu(p, a, b)
        else:
            eta, _ = GeneralizedInverseGaussian._eta_psi_from_pab_jax(p, a, b)
        return eta

    @staticmethod
    def _eta_psi_from_pab_jax(p, a, b) -> Tuple[jax.Array, jax.Array]:
        r"""Scalar or batched GIG :math:`(\eta, \psi)` from one moment bundle.

        Keeps ``m.log_k`` from :func:`~normix.utils.bessel.log_kv_moments`
        to form :math:`\psi = \log 2 + \log K_p(\sqrt{ab}) +
        \tfrac{p}{2}\log(b/a)` with no extra Bessel call in the interior.
        On either boundary, both quantities come from the limiting law.
        """
        return GeneralizedInverseGaussian._eta_psi_from_pab(p, a, b, jnp)

    @staticmethod
    def _expectation_params_batch_cpu(
        p, a, b,
    ) -> Tuple[jax.Array, jax.Array]:
        r"""Vectorized CPU path with one interior ``log_kv_moments`` call.

        Returns ``(eta, psi)`` with shapes ``(N, 3)`` and ``(N,)``.
        The log-partition includes the gamma and inverse-gamma limits.
        """
        eta, psi = GeneralizedInverseGaussian._eta_psi_from_pab(p, a, b, np)
        return jnp.asarray(eta), jnp.asarray(psi)

    @staticmethod
    def _eta_psi_from_pab(p, a, b, xp):
        r"""GIG moments and log-partition for scalar or broadcast inputs.

        The interior uses :math:`\psi = \log 2 + \log K_p(\sqrt{ab}) +
        \tfrac{p}{2}\log(b/a)` from the same moment bundle. On the
        inverse-gamma boundary, :math:`1/Y` has the gamma law.
        """
        if xp is np:
            from scipy import special
        else:
            special = jax.scipy.special

        p, a, b = (xp.asarray(x, dtype=xp.float64) for x in (p, a, b))
        gamma, invg = _gig_boundaries(p, a, b)
        boundary = gamma | invg
        interior = (a > 0) & (b > 0)
        shape = xp.where(boundary, xp.abs(p), 2.0)
        rate = xp.where(gamma, a / 2, xp.where(invg, b / 2, 1.0))
        log_rate = xp.log(rate)
        mean_log = special.digamma(shape) - log_rate
        mean = shape / rate
        exists = shape > 1
        reciprocal = xp.where(exists, rate / xp.where(exists, shape - 1, 1.0), xp.inf)
        eta_boundary = xp.stack((
            xp.where(gamma, mean_log, -mean_log),
            xp.where(gamma, reciprocal, mean),
            xp.where(gamma, mean, reciprocal),
        ), axis=-1)
        eta_boundary = xp.where(boundary[..., None], eta_boundary, xp.inf)
        psi_boundary = xp.where(boundary, special.gammaln(shape) - shape * log_rate, xp.inf)
        if xp is np and not np.any(interior):
            return eta_boundary, psi_boundary

        a_safe = xp.where(interior, a, 1.0)
        b_safe = xp.where(interior, b, 1.0)
        z = xp.sqrt(a_safe) * xp.sqrt(b_safe)
        log_sqrt_ba = 0.5 * (xp.log(b_safe) - xp.log(a_safe))
        p_safe = xp.where(interior, p, 0.0)
        wide = xp.any(z < GIG_DEGEN_THRESHOLD)

        if xp is np:
            m = (_wide_bessel_moments(p_safe, z, np) if wide
                 else log_kv_moments(p_safe, z, backend='cpu'))
        else:
            m = jax.lax.cond(wide, _wide_bessel_moments, log_kv_moments, p_safe, z)
        eta, _ = GeneralizedInverseGaussian._eta_H_from_moments(
            m, a_safe, b_safe, log_sqrt_ba, xp)
        psi = xp.log(2.0) + m.log_k + p * log_sqrt_ba
        return (xp.where(interior[..., None], eta, eta_boundary),
                xp.where(interior, psi, psi_boundary))

    # ------------------------------------------------------------------
    # Moments and sampling
    # ------------------------------------------------------------------

    def mean(self) -> jax.Array:
        r"""Return :math:`E[X] = \eta_3`, or :math:`+\infty` if the mean diverges."""
        return self._moments(1.0, mean=True)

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

    def raw_moment(self, k: jax.Array) -> jax.Array:
        r"""Return :math:`E[X^k]`, or :math:`+\infty` if the moment diverges.

        For :math:`a,b>0`, :math:`E[X^k] = (b/a)^{k/2}\,K_{p+k}(\sqrt{ab})/K_p(\sqrt{ab})`.
        At :math:`a=0` the inverse-gamma law requires :math:`k<-p`.
        At :math:`b=0` the gamma law requires :math:`k>-p`.
        """
        return self.raw_moments(k)

    def raw_moments(self, ks: jax.Array) -> jax.Array:
        r"""Vectorised :meth:`raw_moment` over orders ``ks`` (shared :math:`K_p`)."""
        return self._moments(jnp.asarray(ks, dtype=jnp.float64))

    def _interior_moments(self, ks):
        interior = (self.a > 0) & (self.b > 0)
        a = jnp.where(interior, self.a, 1.0)
        b = jnp.where(interior, self.b, 1.0)
        p = jnp.where(interior, self.p, 0.0)
        k = jnp.where(interior, ks, 0.0)
        z = jnp.sqrt(a) * jnp.sqrt(b)
        log_ratio = _log_kve(p + k, z) - _log_kve(p, z)
        return jnp.exp(0.5 * k * (jnp.log(b) - jnp.log(a)) + log_ratio)

    def _boundary_laws(self):
        from normix.distributions.gamma import Gamma
        from normix.distributions.inverse_gamma import InverseGamma

        gamma, invg = _gig_boundaries(self.p, self.a, self.b)
        g = Gamma(jnp.where(gamma, self.p, 1.0), jnp.where(gamma, self.a / 2, 1.0))
        ig = InverseGamma(jnp.where(invg, -self.p, 1.0), jnp.where(invg, self.b / 2, 1.0))
        return gamma, invg, g, ig

    def _moments(self, ks, *, mean=False):
        gamma, invg, g, ig = self._boundary_laws()
        gm = g.mean() if mean else g.raw_moments(jnp.where(gamma, ks, 0.0))
        im = ig.mean() if mean else ig.raw_moments(jnp.where(invg, ks, 0.0))
        value = jnp.where(gamma, gm, jnp.where(invg, im, jnp.inf))
        zero_rate = jnp.where(gamma, self.b, jnp.where(invg, self.a, 0.0))
        boundary = _boundary_moment(
            value, jnp.broadcast_to(zero_rate, value.shape), jnp.abs(self.p),
            jnp.where(gamma, g.beta, ig.beta), jnp.where(gamma, ks, -ks))
        return jnp.where((self.a > 0) & (self.b > 0), self._interior_moments(ks), boundary)

    def var(self) -> jax.Array:
        r"""Return :math:`\mathrm{Var}[X] = E[X^2] - E[X]^2` for finite :math:`E[X^2]`.

        The interior calculation shares :math:`K_p` across both orders.
        The boundaries use the gamma and inverse-gamma variances directly.
        At :math:`a=0` the variance is :math:`+\infty` for :math:`p\ge -2`.
        """
        gamma, invg, g, ig = self._boundary_laws()
        boundary = jnp.where(gamma, g.var(), jnp.where(invg, ig.var(), jnp.inf))
        m1, m2 = self._interior_moments(jnp.array([1.0, 2.0]))
        variance = m2 - jnp.where(jnp.isfinite(m2), m1, 0.0) ** 2
        return jnp.where((self.a > 0) & (self.b > 0), variance, boundary)

    def mode(self) -> jax.Array:
        r"""Mode :math:`x^\star = \exp(w_0)` with :math:`w_0` from ``_gig_log_mode(p-1, a, b)``.

        Unique positive critical point of the log-density for every
        :math:`p` with :math:`a, b > 0`. The density vanishes
        super-exponentially at 0 when :math:`b > 0`; it does not diverge
        there for :math:`p < 1`. At :math:`b=0,\,p>1` this is the Gamma
        mode :math:`2(p-1)/a`; at :math:`a=0,\,p<0` the InverseGamma mode
        :math:`b/(2(1-p))`.
        """
        return jnp.exp(_gig_log_mode(self.p - 1.0, self.a, self.b))

    def cdf(self, x: jax.Array) -> jax.Array:
        r"""CDF :math:`F(x) = P(X \le x)`.

        Trapezoidal CDF on a :math:`w = \log x` grid built from
        :meth:`log_prob`; seeded at :math:`\log` :meth:`mode`.  In the
        small-:math:`z` Gamma / InverseGamma regimes (see
        ``_gig_degeneracy_flags``) delegates to the limiting CDF.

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
            log_kernel, _gig_log_mode(self.p - 1.0, self.a, self.b),
            x_of_w=jnp.exp,
        )
        return QuantileTable(u_grid=u_grid, x_grid=x_grid)

    def _cdf_or_ppf(self, z: jax.Array, *, inverse: bool) -> jax.Array:
        """Shared JIT-safe CDF / PPF with degenerate Gamma / InvGamma limits."""
        p, a, b = self.p, self.a, self.b
        use_gamma, use_invg, _, _ = _gig_degeneracy_flags(p, a, b, jnp)
        use_degen = use_gamma | use_invg

        def _degen(z_):
            from normix.distributions.gamma import Gamma
            from normix.distributions.inverse_gamma import InverseGamma
            g = Gamma(
                alpha=jnp.maximum(p, LOG_EPS),
                beta=jnp.maximum(a / 2.0, LOG_EPS),
            )
            ig = InverseGamma(
                alpha=jnp.maximum(-p, LOG_EPS),
                beta=jnp.maximum(b / 2.0, LOG_EPS),
            )
            if inverse:
                return jnp.where(use_gamma, g.ppf(z_), ig.ppf(z_))
            return jnp.where(use_gamma, g.cdf(z_), ig.cdf(z_))

        def _pinv(z_):
            table = self.quantile_table()
            if inverse:
                return table.ppf(z_)
            return table.cdf(z_)

        return jax.lax.cond(use_degen, _degen, _pinv, z)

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
            return _gig_rvs_devroye(key, self.p, self.a, self.b, operator.index(n))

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


_gig_log_partition_jit = jax.jit(
    GeneralizedInverseGaussian._log_partition_from_theta
)

_gig_jax_newton_jit = make_jit_newton_solver(
    f=GeneralizedInverseGaussian._log_partition_from_theta,
    grad_fn=GeneralizedInverseGaussian._grad_log_partition,
    hess_fn=GeneralizedInverseGaussian._hessian_log_partition,
    bounds=GeneralizedInverseGaussian._theta_bounds(),
)


# Convenience alias
GIG = GeneralizedInverseGaussian
