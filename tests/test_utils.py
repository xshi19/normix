"""
Unit tests for previously untested utilities (roadmap T4).

Covers ``gammaincinv``, ``build_pinv_table`` / ``rvs_pinv``, and a basic
``quantile_cmc`` consistency check.  The Rényi-gradient edge case (B2) and
the CMC bracket regression (B7) live with their fixes in
``test_varentropy.py`` and ``finance/test_cvar.py``.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import special, stats

from normix import Gamma, UnivariateVarianceGamma
from normix.finance._mc import cdf_cmc_raw, quantile_cmc
from normix.utils.gammainc import gammaincinv
from normix.utils.rvs import build_pinv_table, rvs_pinv


# ---------------------------------------------------------------------------
# gammaincinv
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("a", [0.5, 1.0, 2.0, 5.0, 20.0])
@pytest.mark.parametrize("q", [0.01, 0.1, 0.5, 0.9, 0.99])
def test_gammaincinv_matches_scipy(a, q):
    ours = float(gammaincinv(jnp.asarray(a), jnp.asarray(q)))
    ref = float(special.gammaincinv(a, q))
    np.testing.assert_allclose(ours, ref, rtol=1e-8, atol=1e-10)


def test_gammaincinv_vmap_and_jit():
    a = jnp.array([1.0, 2.0, 5.0])
    q = jnp.array([0.1, 0.5, 0.9])
    fn = jax.jit(jax.vmap(gammaincinv))
    ours = np.asarray(fn(a, q))
    ref = special.gammaincinv(np.asarray(a), np.asarray(q))
    np.testing.assert_allclose(ours, ref, rtol=1e-8, atol=1e-10)


@pytest.mark.contract
def test_gammaincinv_tails():
    a = np.array([.01, .1, .5, 1., 2., 10., 100., 1000.])[:, None]
    q = np.array([np.finfo(float).tiny, 1e-300, 1e-50, 1e-12, .1, .5, .9, 1 - 1e-12, np.nextafter(1., 0.)])
    ref = special.gammaincinv(a, q)
    np.testing.assert_allclose(gammaincinv(a, q), ref, rtol=1e-12, atol=0.)
    np.testing.assert_allclose(gammaincinv(a, q, upper=True), special.gammainccinv(a, q),
                               rtol=1e-12, atol=0.)


@pytest.mark.contract
@pytest.mark.parametrize("upper", [False, True])
def test_gammaincinv_tiny_shape(upper):
    a = 1e-16
    q = 1e-16 if upper else np.nextafter(1., 0.)
    expected = special.gammainccinv(a, q) if upper else special.gammaincinv(a, q)
    np.testing.assert_allclose(gammaincinv(a, q, upper=upper), expected, rtol=1e-12)


@pytest.mark.contract
def test_gammaincinv_series_limits():
    a = np.array([1e-16, .125, 1.])
    a = np.concatenate([np.nextafter(a, 0.), a, np.nextafter(a, np.inf)])
    q = special.gammaincc(a, 1.)
    q = np.stack([np.nextafter(q, 0.), q, np.nextafter(q, 1.)])
    np.testing.assert_allclose(gammaincinv(a, q, upper=True), special.gammainccinv(a, q), rtol=1e-12)
    tiny = np.finfo(float).tiny
    a = np.array([tiny, tiny, 1e-305])
    q = np.array([tiny, 5 * tiny, tiny])
    np.testing.assert_allclose(gammaincinv(a, q, upper=True), special.gammainccinv(a, q), rtol=1e-12)
    assert gammaincinv(tiny, tiny) == 0.


@pytest.mark.contract
def test_gammaincinv_exhausted_iterations():
    assert np.isnan(gammaincinv(.25, .8, max_iter=0))


@pytest.mark.contract
def test_gammaincinv_tail_derivatives():
    a = np.array([.1, .5, 1., 10., 1000.])
    q = np.array([1e-20, 1e-90, 1e-300, np.nextafter(1., 0.), 1e-100])
    x = special.gammaincinv(a, q)
    dq = np.exp(special.gammaln(a) + x - (a - 1) * np.log(x))
    h = a * 1e-5

    def slope(step):
        return (special.gammaincinv(a + step, q) - special.gammaincinv(a - step, q)) / (2 * step)

    da = (4 * slope(h / 2) - slope(h)) / 3
    for derivative in (jax.jacfwd, jax.jacrev):
        actual = jax.jit(jax.vmap(derivative(gammaincinv, (0, 1))))(a, q)
        np.testing.assert_allclose(actual[0], da, rtol=1e-8, atol=0.)
        np.testing.assert_allclose(actual[1], dq, rtol=1e-11, atol=0.)


@pytest.mark.contract
def test_gammaincinv_median_derivatives():
    """The exponential quantile has the same derivatives on either side of the tail switch."""
    q = np.array([np.nextafter(.5, 0.), .5, np.nextafter(.5, 1.)])
    quantile = lambda p: gammaincinv(1., p)
    for order, fn in enumerate((jax.grad(quantile), jax.hessian(quantile)), 1):
        np.testing.assert_allclose(jax.jit(jax.vmap(fn))(q), (1. - q) ** -order, rtol=1e-13)


# ---------------------------------------------------------------------------
# build_pinv_table / rvs_pinv
# ---------------------------------------------------------------------------


def test_build_pinv_table_gamma_ppf_matches_scipy():
    """PINV table for Gamma(2,1) recovers scipy ppf on common quantiles."""
    g = Gamma(alpha=2.0, beta=1.0)

    def log_kernel(w):
        x = jnp.exp(w)
        return g.log_prob(x) + w

    mode_w = jnp.log(jnp.asarray(1.0))  # mode of Gamma(2,1) is 1
    u_grid, x_grid = build_pinv_table(log_kernel, mode_w, x_of_w=jnp.exp)
    qs = jnp.array([0.05, 0.25, 0.5, 0.75, 0.95])
    ours = jnp.interp(qs, u_grid, x_grid)
    ref = stats.gamma.ppf(np.asarray(qs), a=2.0, scale=1.0)
    np.testing.assert_allclose(np.asarray(ours), ref, rtol=1e-3, atol=1e-4)


def test_rvs_pinv_sample_moments():
    """Samples from a PINV table of N(0,1) have plausible mean/var."""
    def log_kernel(w):
        return -0.5 * w * w - 0.5 * jnp.log(2.0 * jnp.pi)

    u_grid, x_grid = build_pinv_table(log_kernel, jnp.asarray(0.0), n_grid=2000)
    key = jax.random.PRNGKey(0)
    samples = np.asarray(rvs_pinv(key, u_grid, x_grid, 50_000))
    np.testing.assert_allclose(samples.mean(), 0.0, atol=0.02)
    np.testing.assert_allclose(samples.var(), 1.0, atol=0.05)


# ---------------------------------------------------------------------------
# quantile_cmc (basic consistency; bracket edge case is B7)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("q", [0.05, 0.5, 0.95])
def test_quantile_cmc_inverts_cmc_cdf(q):
    uv = UnivariateVarianceGamma.from_classical(
        mu=0.0, gamma=0.2, sigma=1.0, alpha=2.0, beta=1.0,
    )
    Y = uv.subordinator().rvs(2000, seed=1)
    x = float(quantile_cmc(uv, q, Y))
    F = float(cdf_cmc_raw(
        x, uv._mu_scalar, uv._gamma_scalar, uv._sigma_scalar, Y))
    np.testing.assert_allclose(F, q, atol=1e-6)
