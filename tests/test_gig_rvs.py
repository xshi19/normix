"""S1: GIG Devroye TDR in (p, z, s) coordinates.

Stable log-mode, e^{-1} envelope, while_loop that never emits a reject.
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import stats

from normix.distributions.gamma import Gamma
from normix.distributions.generalized_inverse_gaussian import (
    GIG,
    _gig_log_mode,
    _gig_tdr_propose,
    _gig_tdr_setup,
)
from normix.distributions.inverse_gamma import InverseGamma

pytestmark = pytest.mark.contract

_ACCEPT_GRID = [
    (p, z, z)
    for p in (0.0, 2.0, -2.0)
    for z in (1e-12, 1e-8, 1e-4, 1.0, 1e2)
]


class TestGIGReviewSampling:
    """Verification-script pass bar."""

    @pytest.mark.parametrize("p,a,b", [
        (-2.0, 1e-8, 1e-8),
        (0.0, 1e-8, 1e-8),
    ])
    def test_rvs_finite_positive(self, p, a, b):
        draws = np.asarray(GIG(p, a, b).rvs(1000, seed=0), dtype=np.float64)
        assert draws.shape == (1000,)
        assert np.all(np.isfinite(draws))
        assert np.all(draws > 0.0)

    def test_devroye_warm_eager_call_does_not_retrace(self):
        """Second eager call, new seed and new parameters, must reuse the compiled sampler."""
        jax.block_until_ready(
            GIG(p=0.7, a=2.0, b=0.8).rvs(16, seed=0, method="devroye")
        )
        with jax.no_tracing():
            draws = GIG(p=1.1, a=0.5, b=1.4).rvs(16, seed=1, method="devroye")
            jax.block_until_ready(draws)
        draws = np.asarray(draws, dtype=np.float64)
        assert draws.shape == (16,)
        assert np.all(np.isfinite(draws) & (draws > 0.0))

    def test_devroye_scalar_array_n_matches_python_int(self):
        """0-d integer arrays share the Python-int sample and its compiled cache entry."""
        gig = GIG(0.5, 0.2, 0.1)
        expected = gig.rvs(8, seed=0, method="devroye")
        jax.block_until_ready(expected)
        expected = np.asarray(expected)
        for n in (np.array(8), jnp.array(8)):
            with jax.no_tracing():
                got = gig.rvs(n, seed=0, method="devroye")
                jax.block_until_ready(got)
            assert np.array_equal(expected, np.asarray(got))

    def test_no_impossible_tail(self):
        draws = np.asarray(
            GIG(0.0, 1e-4, 1e-4).rvs(10000, seed=42), dtype=np.float64,
        )
        assert np.all(np.isfinite(draws) & (draws > 0.0))
        assert float(np.mean(np.abs(np.log(draws)) > 20.0)) == 0.0


class TestGIGLogMode:
    def test_mode_no_cancellation(self):
        gig = GIG(0.0, 1e-8, 1e-8)
        q = -1.0
        r = math.sqrt(q * q + 1e-16)
        exact = 1e-8 / (abs(q) + r)
        assert_allclose(float(gig.mode()), exact, rtol=1e-12)
        assert float(gig.mode()) > 0.0

    def test_neg_p_mode(self):
        gig = GIG(-2.0, 1e-8, 1e-8)
        q = -3.0
        r = math.sqrt(q * q + 1e-16)
        exact = 1e-8 / (abs(q) + r)
        assert_allclose(float(gig.mode()), exact, rtol=1e-12)

    def test_log_mode_matches_asinh(self):
        p, a, b = -2.0, 1e-8, 1e-8
        z = math.sqrt(a * b)
        s = 0.5 * (math.log(b) - math.log(a))
        w0 = s + math.asinh(p / z)
        assert_allclose(float(_gig_log_mode(p, a, b)), w0, rtol=1e-12)

    def test_pinv_finite(self):
        draws = np.asarray(
            GIG(-2.0, 1e-8, 1e-8).rvs(200, seed=0, method="pinv"),
            dtype=np.float64,
        )
        assert np.all(np.isfinite(draws) & (draws > 0.0))

    def test_cdf_at_mode_interior(self):
        gig = GIG(0.0, 1e-8, 1e-8)
        c = float(gig.cdf(gig.mode()))
        assert 0.0 < c < 1.0

    def test_mode_gamma_boundary(self):
        gig = GIG(2.0, 3.0, 0.0)
        gamma = Gamma(alpha=2.0, beta=1.5)
        assert_allclose(float(gig.mode()), float(gamma.mode()), rtol=1e-12)
        assert_allclose(float(gig.mode()), 2.0 / 3.0, rtol=1e-12)

    @pytest.mark.parametrize("p,a", [(1.5, 3.0), (1.2, 2.0)])
    def test_mode_gamma_boundary_shape_below_two(self, p, a):
        gig = GIG(p, a, 0.0)
        assert_allclose(float(gig.mode()), 2.0 * (p - 1.0) / a, rtol=1e-12)

    def test_mode_invgamma_boundary(self):
        gig = GIG(-2.0, 0.0, 3.0)
        ig = InverseGamma(alpha=2.0, beta=1.5)
        assert_allclose(float(gig.mode()), float(ig.mode()), rtol=1e-12)
        assert_allclose(float(gig.mode()), 0.5, rtol=1e-12)

    def test_rvs_gamma_boundary_finite(self):
        draws = np.asarray(GIG(2.0, 3.0, 0.0).rvs(500, seed=0), dtype=np.float64)
        assert np.all(np.isfinite(draws) & (draws > 0.0))
        # Gamma(2, 1.5) mean = 4/3
        assert_allclose(float(np.mean(draws)), 4.0 / 3.0, rtol=0.15)

    def test_rvs_invgamma_boundary_finite(self):
        draws = np.asarray(GIG(-2.0, 0.0, 3.0).rvs(500, seed=0), dtype=np.float64)
        assert np.all(np.isfinite(draws) & (draws > 0.0))

    @pytest.mark.parametrize("p,a,b,mean,mean_inv", [
        (-3.0, 0.0, 4.0, 1.0, 1.5),
        (-3.0, 0.0, 0.5, 0.125, 12.0),
        (2.0, 0.5, 0.0, 8.0, None),
        (0.5, 2.0, 0.0, 0.5, None),
    ])
    def test_rvs_boundary_moments(self, p, a, b, mean, mean_inv):
        draws = np.asarray(GIG(p, a, b).rvs(8000, seed=0), dtype=np.float64)
        assert np.all(np.isfinite(draws) & (draws > 0.0))
        assert float(np.var(draws)) > 0.0
        assert_allclose(float(np.mean(draws)), mean, rtol=0.05)
        if mean_inv is not None:
            assert_allclose(float(np.mean(1.0 / draws)), mean_inv, rtol=0.05)

    @pytest.mark.parametrize("p,a,b", [
        (1.0, 0.0, 0.0),
        (0.0, 2.0, 0.0),
        (0.0, 0.0, 2.0),
        (-1.0, 1.0, 0.0),
        (-1.0, 0.0, 0.0),
        (1.0, 0.0, 1.0),
    ])
    def test_rvs_off_support_is_nan(self, p, a, b):
        draws = np.asarray(GIG(p, a, b).rvs(16, seed=0), dtype=np.float64)
        assert np.all(np.isnan(draws))

    def test_rvs_scipy_matches_mean(self):
        gig = GIG(1.0, 2.0, 3.0)
        draws = np.asarray(gig.rvs(4000, seed=0, method="scipy"), dtype=np.float64)
        assert np.all(np.isfinite(draws) & (draws > 0.0))
        assert_allclose(float(np.mean(draws)), float(gig.mean()), rtol=0.05)

    def test_rvs_scipy_seed_is_reproducible(self):
        gig = GIG(1.0, 2.0, 3.0)
        first = np.asarray(gig.rvs(32, seed=0, method="scipy"))
        again = np.asarray(gig.rvs(32, seed=0, method="scipy"))
        other = np.asarray(gig.rvs(32, seed=1, method="scipy"))
        assert np.array_equal(first, again)
        assert not np.array_equal(first, other)

    def test_rvs_pinv_seed_is_reproducible(self):
        gig = GIG(1.0, 2.0, 3.0)
        first = np.asarray(gig.rvs(32, seed=0, method="pinv"))
        again = np.asarray(gig.rvs(32, seed=0, method="pinv"))
        other = np.asarray(gig.rvs(32, seed=1, method="pinv"))
        assert np.array_equal(first, again)
        assert not np.array_equal(first, other)

    def test_exhausted_tdr_rounds_are_nan(self, monkeypatch):
        import normix.distributions.generalized_inverse_gaussian as gig_mod
        monkeypatch.setattr(gig_mod, "_GIG_TDR_MAX_ROUNDS", 0)
        draws = np.asarray(
            gig_mod._gig_rvs_tdr(
                jax.random.PRNGKey(0),
                jnp.float64(0.0), jnp.float64(1.0), jnp.float64(1.0),
                8,
            ),
            dtype=np.float64,
        )
        assert np.all(np.isnan(draws))


class TestGIGTDRAcceptance:
    @pytest.mark.parametrize("p,a,b", _ACCEPT_GRID)
    def test_acceptance_at_least_one_over_e(self, p, a, b):
        env = _gig_tdr_setup(
            jnp.float64(p), jnp.float64(a), jnp.float64(b),
        )
        _, accept = _gig_tdr_propose(jax.random.PRNGKey(0), env, 4000)
        rate = float(np.mean(np.asarray(accept)))
        assert rate >= math.exp(-1.0) - 0.03, (
            f"acceptance {rate:.3f} < 1/e at GIG({p},{a},{b})"
        )


class TestGIGTDRVsScipy:
    @pytest.mark.parametrize("p,a,b", _ACCEPT_GRID)
    def test_ks_against_scipy(self, p, a, b):
        n = 2000
        x = np.asarray(GIG(p, a, b).rvs(n, seed=0), dtype=np.float64)
        b_sp = math.sqrt(a * b)
        scale = math.sqrt(b / a)
        y = stats.geninvgauss.rvs(
            p=p, b=b_sp, scale=scale, size=n, random_state=1,
        )
        ks = stats.ks_2samp(np.log(x), np.log(y))
        assert ks.statistic < 0.08, (
            f"KS={ks.statistic:.3f} at GIG({p},{a},{b})"
        )
