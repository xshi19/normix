"""Conditional-normal quadrature for scalar mixture CDFs and quantiles."""
from __future__ import annotations

import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import special, stats

import normix as nx
from normix.mixtures._cdf_quadrature import _MixtureQuadrature
from normix.utils.constants import MIXTURE_CDF_NARROW

pytestmark = pytest.mark.contract

_DATA = json.loads((Path(__file__).parent / "data" / "mixture_cdf_reference.json").read_text())
_RTOL = 1e-10


def _law(p, a, b, g=0., mu=0., sigma=1.):
    return np.array([mu, g, sigma, p, a, b], dtype=float)


def _build(theta):
    return _MixtureQuadrature.build(*theta)


_CHUNK = 32


def _shared(fn):
    """Compile ``fn`` once for fixed-size batches of ``(theta, arg)`` rows."""
    compiled = jax.jit(jax.vmap(fn))

    def run(theta, arg):
        arg = np.atleast_1d(np.asarray(arg, dtype=float))
        rows = np.column_stack([np.broadcast_to(np.asarray(theta, dtype=float), (len(arg), 6)), arg])
        rows = np.concatenate([rows, np.repeat(rows[:1], -len(rows) % _CHUNK, axis=0)])
        parts = [compiled(jnp.asarray(rows[i:i + _CHUNK])) for i in range(0, len(rows), _CHUNK)]
        return jax.tree.map(lambda *xs: np.concatenate(xs)[:len(arg)], *parts)
    return run


def _method(name):
    return lambda t: getattr(_build(t[:6]), name)(t[6])


_cdf = _shared(jax.value_and_grad(_method("cdf")))
_logcdf = _shared(jax.value_and_grad(_method("logcdf")))
_ppf = _shared(jax.value_and_grad(_method("ppf")))
_upper = _shared(lambda t: jnp.stack([_method(n)(t) for n in ("sf", "logsf")]))
_isf = _shared(jax.value_and_grad(_method("isf")))
_MIRROR = np.array([1., -1., 1., 1., 1., 1.])


def _t_tail(alpha, beta, d):
    r"""Lower tail of the symmetric inverse-gamma mixture at :math:`d\le0`."""
    return 0.5 * special.betainc(alpha, 0.5, 2 * beta / (2 * beta + np.asarray(d) ** 2))


def _t_logpdf(alpha, beta, d):
    return (-special.betaln(alpha, 0.5) - 0.5 * math.log(2 * beta)
            - (alpha + 0.5) * np.log1p(np.asarray(d) ** 2 / (2 * beta)))


def _vg_tail(n, beta, g, d):
    r"""Lower tail for :math:`d\le0` of the difference of two integer-shape gamma laws."""
    root = math.sqrt(2 * beta + g * g)
    up, down = root - g, root + g
    w = up / (up + down)
    return sum(math.comb(n - 1 + j, j) * w**n * (1 - w) ** j * special.gammaincc(n - j, -down * np.asarray(d))
               for j in range(n))


def _frozen(key, field):
    rows = _DATA[key]
    theta = np.array([_law(*row["params"]) for row in rows for _ in row["x"]])
    return theta, np.concatenate([row["x"] for row in rows]), np.concatenate([row[field] for row in rows])


def test_frozen_reference_values():
    theta, x, ref = _frozen("values", "cdf")
    np.testing.assert_allclose(_cdf(theta, x)[0], ref, rtol=_RTOL, atol=0)
    np.testing.assert_allclose(_logcdf(theta, x)[0], np.log(ref), rtol=0, atol=_RTOL)


def test_frozen_reference_quantiles():
    theta, x, ref = _frozen("values", "cdf")
    got = _ppf(theta, ref)[0]
    np.testing.assert_allclose(_cdf(theta, got)[0], ref, rtol=_RTOL, atol=0)
    np.testing.assert_allclose(got, x, rtol=1e-8, atol=0)


def test_upper_tail_mirrors_lower_tail():
    theta, x, ref = _frozen("values", "cdf")
    theta, x, ref = theta[::4], x[::4], ref[::4]
    upper = _upper(theta * _MIRROR, -x)
    np.testing.assert_allclose(upper[:, 0], ref, rtol=_RTOL, atol=0)
    np.testing.assert_allclose(upper[:, 1], np.log(ref), rtol=0, atol=_RTOL)
    np.testing.assert_allclose(_isf(theta * _MIRROR, ref)[0], -x, rtol=1e-8, atol=0)


def test_student_t_closed_form():
    beta = 1.3
    q = np.array([0.4, 0.05, 1e-2, 1e-4, 1e-9, 1e-12])
    theta, d, ref = [], [], []
    for alpha in (0.02, 0.05, 0.5, 1.5, 4.0, 60.0):
        x = stats.t.ppf(q, 2 * alpha) * math.sqrt(beta / alpha)
        theta += [_law(-alpha, 0, 2 * beta)] * len(q)
        d.append(x)
        ref.append(_t_tail(alpha, beta, x))
    theta, d, ref = np.array(theta), np.concatenate(d), np.concatenate(ref)
    np.testing.assert_allclose(_cdf(theta, d)[0], ref, rtol=_RTOL, atol=0)
    np.testing.assert_allclose(_cdf(theta, -d)[0], 1 - ref, rtol=0, atol=1e-9)


def test_integer_variance_gamma_closed_form():
    beta = 1.3
    theta, d, ref = [], [], []
    for n, g in ((1, -0.7), (1, 0.0), (3, 0.7), (8, -2.0)):
        x = -np.array([0.1, 1.0, 5.0, 15.0, 25.0]) / (math.sqrt(2 * beta + g * g) + g)
        theta += [_law(n, 2 * beta, 0, g)] * len(x)
        d.append(x)
        ref.append(_vg_tail(n, beta, g, x))
    np.testing.assert_allclose(_cdf(np.array(theta), np.concatenate(d))[0], np.concatenate(ref),
                               rtol=_RTOL, atol=0)


def test_variance_gamma_at_location():
    cases = [(0.05, 20.0), (0.3, -1.0), (0.5, 0.4), (1.7, 0.7), (12.0, -3.0)]
    beta = 1.3
    theta = np.array([_law(al, 2 * beta, 0, g) for al, g in cases])
    ref = [special.betainc(al, al, (1 - g / math.sqrt(2 * beta + g * g)) / 2) for al, g in cases]
    np.testing.assert_allclose(_cdf(theta, np.zeros(len(cases)))[0], ref, rtol=_RTOL, atol=0)


def test_laplace_quantile_closed_form():
    beta, g, mu, sigma = 1.3, -0.7, 0.4, 1.5
    root = math.sqrt(2 * beta + g * g)
    f0 = (root - g) / (2 * root)
    q = np.array([1e-12, 1e-4, 0.3, 0.9, 0.999])
    d = np.where(q <= f0, np.log(q / f0) / (root + g), -np.log((1 - q) / (1 - f0)) / (root - g))
    got = _ppf(_law(1, 2 * beta, 0, g * sigma, mu, sigma), q)[0]
    np.testing.assert_allclose(got, mu + sigma * d, rtol=1e-11, atol=1e-12)


def test_log_tails_below_float_range():
    beta, g = 1.3, -0.7
    root = math.sqrt(2 * beta + g * g)
    f0 = (root - g) / (2 * root)
    d = -np.array([300.0, 1000.0, 5000.0]) / (root + g)
    law = _law(1, 2 * beta, 0, g)
    np.testing.assert_array_equal(_cdf(law, d[1:])[0], 0)
    value, grad = _logcdf(law, d)
    np.testing.assert_allclose(value, math.log(f0) + (root + g) * d, rtol=1e-12)
    np.testing.assert_allclose(grad[:, 6], root + g, rtol=1e-8)
    far = np.array([-1e60, -1e200])
    law = _law(-3, 0, 3)
    np.testing.assert_array_equal(_cdf(law, far)[0], 0)
    exact = math.log(5 / 32) + 3 * math.log(3) - 6 * np.log(-far)
    np.testing.assert_allclose(_logcdf(law, far)[0], exact, rtol=1e-12)


def test_frozen_reference_gradients():
    theta, x, ref = _frozen("gradients", "dlogcdf")
    columns = [6, 1, 3, 4, 5]
    scale = np.ones_like(ref)
    scale[:, 3:] = np.where(theta[:, 4:] > 0, theta[:, 4:], 1.)
    value, grad = _cdf(theta, x)
    np.testing.assert_allclose(grad[:, columns] / value[:, None] * scale, ref * scale, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(_logcdf(theta, x)[1][:, columns] * scale, ref * scale, rtol=1e-8, atol=1e-10)


def _t_skew_slope(alpha, beta, d):
    return -np.exp(alpha * math.log(beta) - special.gammaln(alpha) - 0.5 * math.log(2 * math.pi)
                   + special.gammaln(alpha - 0.5) - (alpha - 0.5) * np.log(beta + np.asarray(d) ** 2 / 2))


def _t_inward_slope(alpha, beta, d):
    if alpha <= 1:
        return np.full(np.shape(d), -np.inf)
    return -0.5 * beta / (alpha - 1) * (_t_tail(alpha - 1, beta, d) - _t_tail(alpha, beta, d))


def test_inverse_gamma_face_gradients():
    beta, mu, sigma = 1.3, 0.4, 1.5
    d = np.array([-0.5, -2.5, -8.0])
    shapes = (0.6, 1.2, 1.8, 5.0)
    theta = np.array([_law(-al, 0, 2 * beta, 0, mu, sigma) for al in shapes for _ in d])
    x = np.tile(mu + sigma * d, len(shapes))
    F = np.concatenate([_t_tail(al, beta, d) for al in shapes])
    density = np.concatenate([np.exp(_t_logpdf(al, beta, d)) for al in shapes]) / sigma
    dd = np.tile(d, len(shapes))
    grad = _cdf(theta, x)[1]
    expected = {6: density, 0: -density, 2: -dd * density, 5: -dd * density * sigma / (4 * beta),
                1: np.concatenate([_t_skew_slope(al, beta, d) for al in shapes]) / sigma,
                4: np.concatenate([_t_inward_slope(al, beta, d) for al in shapes])}
    for i, ref in expected.items():
        np.testing.assert_allclose(grad[:, i], ref, rtol=1e-9, atol=0)

    quantile = _ppf(theta, F)[1]
    np.testing.assert_allclose(quantile[:, 0], 1, rtol=1e-15)
    np.testing.assert_allclose(quantile[:, 6], 1 / density, rtol=1e-9)
    for i in (1, 2, 4, 5):
        np.testing.assert_allclose(quantile[:, i], -expected[i] / density, rtol=1e-9)


def test_gamma_face_inward_gradient():
    n, beta, g = 3, 1.3, 0.7
    d = np.array([-0.5, -2.0, -6.0])
    ref = -0.5 * beta / (n - 1) * (_vg_tail(n - 1, beta, g, d) - _vg_tail(n, beta, g, d))
    np.testing.assert_allclose(_cdf(_law(n, 2 * beta, 0, g), d)[1][:, 5], ref, rtol=1e-9)
    centre = _cdf(np.array([_law(1.01, 2 * beta, 0, v) for v in (-0.7, 0.7)]), [0., 0.])[1][:, 5]
    np.testing.assert_array_equal(np.sign(centre), [1, -1])


def test_narrow_transition_density():
    r"""Both sides of the Hermite switch match :math:`f_X\approx f_Y(d/g)/|g|`."""
    alpha, beta = 1.5, 1.0
    g = -MIXTURE_CDF_NARROW * np.array([0.99, 1.01, 1e5]) / 2
    ref = math.exp(alpha * math.log(beta) - special.gammaln(alpha) - beta) / -g
    got = _cdf(np.array([_law(-alpha, 0, 2 * beta, v) for v in g]), g)[1]
    np.testing.assert_allclose(got[:, 6], ref, rtol=1e-5)
    np.testing.assert_allclose(got[:, 1], -ref, rtol=1e-5)


def test_quantile_gradients_both_tails():
    law = _law(-0.8, 1.2, 2.5, -0.6, 0.4, 1.3)
    q = np.array([0.05, 0.9])
    for fn, sign in ((_ppf, 1.), (_isf, -1.)):
        x, grad = fn(law, q)
        cdf_grad = _cdf(law, x)[1]
        np.testing.assert_allclose(grad[:, 6], sign / cdf_grad[:, 6], rtol=1e-11)
        np.testing.assert_allclose(grad[:, :6], -cdf_grad[:, :6] / cdf_grad[:, 6:], rtol=1e-11)


_cdf_jvp = jax.jit(lambda t, v: jax.jvp(_method("cdf"), (t,), (v,))[1])


def test_forward_and_reverse_modes_agree():
    law = _law(-1.5, 0, 2.5, -0.6, 0.4, 1.3)
    row = jnp.asarray(np.append(law, -1.3))
    forward = np.array([_cdf_jvp(row, jnp.asarray(v)) for v in np.eye(7)])
    assert np.all(np.isfinite(forward)) and np.all(forward != 0)
    np.testing.assert_allclose(forward, _cdf(law, -1.3)[1][0], rtol=1e-13, atol=0)
    forward = np.asarray(jax.jit(jax.jacfwd(_method("ppf")))(jnp.asarray(np.append(law, 0.05))))
    assert np.all(np.isfinite(forward)) and np.all(forward != 0)
    np.testing.assert_allclose(forward, _ppf(law, 0.05)[1][0], rtol=1e-13, atol=0)


@pytest.mark.boundary
def test_divergent_derivatives():
    cases = [
        ((-0.5, 0, 2, 0), -1.0, 1, -1),
        ((-0.4, 0, 2, 0), 2.0, 1, -1),
        ((0.5, 2, 0, 0.3), 0.0, 6, 1),
        ((-1.0, 0, 2, 0), -1.0, 4, -1),
        ((-0.7, 0, 2, 0), 1.0, 4, 1),
        ((-0.7, 0, 2, -1), 1.0, 4, -1),
        ((-0.7, 0, 2, 1), -1.0, 4, 1),
        ((1.0, 2, 0, 0), -1.0, 5, 1),
        ((0.8, 2, 0, 0), 1.0, 5, -1),
        ((0.8, 2, 0, -0.7), 0.0, 5, 1),
        ((0.8, 2, 0, 0.7), 0.0, 5, -1),
    ]
    grad = _cdf(np.array([_law(*c[0]) for c in cases]), [c[1] for c in cases])[1]
    for row, (_, _, index, sign) in zip(grad, cases, strict=True):
        assert row[index] == sign * np.inf
        assert np.isfinite(row[3])


@pytest.mark.boundary
def test_finite_projection_at_pole():
    alpha, beta, d = 0.4, 1.0, -1.0
    law = _law(-alpha, 0, 2 * beta)
    grad, centre = _cdf(law, [d, 0.0])[1]
    density = math.exp(_t_logpdf(alpha, beta, d))
    np.testing.assert_allclose(grad[6], density, rtol=1e-10)
    np.testing.assert_allclose(grad[5], -d * density / (4 * beta), rtol=1e-10)
    np.testing.assert_allclose(grad[2], -d * density, rtol=1e-10)
    assert centre[4] == 0
    slope = _cdf_jvp(jnp.asarray(np.append(law, d)), jnp.asarray([0., 0., 0., 0., 0., 1., 0.]))
    np.testing.assert_allclose(slope, grad[5], rtol=1e-13)


@pytest.mark.boundary
def test_just_above_poles():
    beta, d = 1.0, -1.0
    shapes = (0.5000001, 1.0000001)
    grad = _cdf(np.array([_law(-al, 0, 2 * beta) for al in shapes]), [d, d])[1]
    np.testing.assert_allclose(grad[:, 1], [_t_skew_slope(al, beta, d) for al in shapes], rtol=1e-6)
    np.testing.assert_allclose(grad[1, 4], _t_inward_slope(shapes[1], beta, d), rtol=1e-6)


@pytest.mark.boundary
def test_approach_to_faces():
    rates = (1e-20, 1e-30, 1e-100, 1e-300, 0.)
    value, grad = _cdf(np.array([_law(-1.5, r, 3.0) for r in rates]), np.full(5, -6.0))
    np.testing.assert_allclose(value, _t_tail(1.5, 1.5, -6.0), rtol=_RTOL)
    np.testing.assert_allclose(grad[:, 4], _t_inward_slope(1.5, 1.5, -6.0), rtol=1e-8)
    value, grad = _cdf(np.array([_law(3, 2.6, r, 0.7) for r in rates]), np.full(5, -2.0))
    np.testing.assert_allclose(value, _vg_tail(3, 1.3, 0.7, -2.0), rtol=_RTOL)
    ref = -0.5 * 1.3 / 2 * (_vg_tail(2, 1.3, 0.7, -2.0) - _vg_tail(3, 1.3, 0.7, -2.0))
    np.testing.assert_allclose(grad[:, 5], ref, rtol=1e-8)


@pytest.mark.boundary
def test_endpoints_and_invalid_inputs():
    law = _law(-0.5, 1, 1, 0.3)
    x = [-np.inf, np.inf, np.nan]
    np.testing.assert_array_equal(_cdf(law, x)[0], [0, 1, np.nan])
    np.testing.assert_array_equal(_logcdf(law, x)[0], [-np.inf, 0, np.nan])
    np.testing.assert_array_equal(_upper(law, x), [[1, 0], [0, -np.inf], [np.nan, np.nan]])
    q = [0., 1., -0.1, 1.1, np.nan]
    np.testing.assert_array_equal(_ppf(law, q)[0], [-np.inf, np.inf, np.nan, np.nan, np.nan])
    np.testing.assert_array_equal(_isf(law, q)[0], [np.inf, -np.inf, np.nan, np.nan, np.nan])
    bad = np.array([_law(1, 0, 1), _law(-1, 1, 0), _law(0, 0, 0), _law(1, -1, 1), _law(np.nan, 1, 1),
                    _law(-1, 1e-310, 1), _law(1, 1, 1, sigma=0.), _law(1, 1, 1, g=np.inf)])
    assert np.all(np.isnan(_cdf(bad, np.zeros(len(bad)))[0]))
    assert np.all(np.isnan(_ppf(bad, np.full(len(bad), 0.3))[0]))


def test_transition_beyond_node_cap():
    r"""$t_{0.012}$ tail at $-10^{300}$, from 30-digit incomplete beta."""
    np.testing.assert_allclose(_cdf(_law(-0.006, 0, 0.012), -1e300)[0], 0.0001212992809276315, rtol=_RTOL)


def test_unrepresentable_quantile_is_nan():
    assert np.isnan(_ppf(_law(-0.006, 0, 0.012), 1e-6)[0][0])


def test_symmetric_median():
    theta = np.array([_law(0, 1, 1, mu=0.7), _law(-2, 0, 2, mu=0.7), _law(0.3, 2, 0, mu=0.7)])
    np.testing.assert_array_equal(_ppf(theta, np.full(3, 0.5))[0], 0.7)


def test_from_model_reads_mixture_parameters():
    common = dict(mu=0.1, gamma=-0.3, sigma=4.0)
    pairs = [
        (nx.UnivariateGeneralizedHyperbolic.from_classical(**common, p=-0.7, a=1.5, b=2.0), (-0.7, 1.5, 2.0)),
        (nx.UnivariateNormalInverseGaussian.from_classical(**common, mu_ig=2.0, lam=0.8), (-0.5, 0.2, 0.8)),
        (nx.UnivariateVarianceGamma.from_classical(**common, alpha=2.0, beta=1.5), (2.0, 3.0, 0.0)),
        (nx.UnivariateNormalInverseGamma.from_classical(**common, alpha=2.0, beta=1.5), (-2.0, 0.0, 3.0)),
    ]
    for model, gig in pairs:
        k = _MixtureQuadrature.from_model(model)
        np.testing.assert_allclose([k.mu, k.gamma, k.sigma, k.p, k.a, k.b], _law(*gig, -0.3, 0.1, 2.0),
                                   rtol=1e-14)
