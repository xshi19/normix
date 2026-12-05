"""Regression tests for inverse Gaussian and NIG sampling."""

from decimal import Decimal, localcontext

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats

from normix import InverseGaussian, NormalInverseGaussian


@pytest.mark.parametrize("lam", [
    pytest.param(1.0, id="unit-shape"),
    pytest.param(1e-10, id="tiny-shape"),
])
def test_nb04_inverse_gaussian_sample(lam):
    """NB-04. Inverse Gaussian draws have positive support and the expected median.

    At n=4096 the relative standard error of the sample median is about
    0.036 for the tiny shape and about 0.017 for unit shape. The tolerance
    0.10 is about 2.8 tiny-shape standard errors.
    """
    draws = np.asarray(InverseGaussian(mu=1.0, lam=lam).rvs(4096, seed=917))
    invalid = np.count_nonzero(~np.isfinite(draws) | (draws <= 0))
    assert invalid == 0, f"{invalid} invalid inverse Gaussian draws"
    median = stats.invgauss.ppf(0.5, mu=1 / lam, scale=lam)
    np.testing.assert_allclose(np.median(draws), median, rtol=0.10, atol=0)


@pytest.mark.parametrize("lam", [1e-10, 1e-5])
def test_nb04_finite_nig_sample(lam):
    """NB-04. Every sampled NIG observation has finite coordinates."""
    model = NormalInverseGaussian.from_classical(
        mu=np.zeros(2), gamma=np.zeros(2), sigma=np.eye(2), mu_ig=1.0, lam=lam)
    draws = np.asarray(model.rvs(2048, seed=917))
    invalid = np.count_nonzero(~np.isfinite(draws).all(axis=1))
    assert invalid == 0, f"{invalid} nonfinite NIG rows"


@pytest.mark.parametrize("mu", [0.1, 1.0, 10.0])
@pytest.mark.parametrize("lam", [0.1, 1.0, 10.0, 1e3])
def test_seeded_inverse_gaussian_sample(mu, lam):
    """New draws match the master formula, with the same root chosen for every draw.

    The largest relative difference over this grid is 1.03e-10 (mu=10, lam=0.1).
    It is master's own cancellation error: against an exact decimal evaluation
    the master formula is off by 1.03e-10 there and the new one by 6.6e-16.
    """
    model = InverseGaussian(mu, lam)
    mu, lam = model.mu, model.lam
    normal_key, uniform_key = jax.random.split(jax.random.PRNGKey(917))
    nu = jax.random.normal(normal_key, (4096,), dtype=jnp.float64)
    y = nu * nu
    x = (mu + (mu * mu * y) / (2.0 * lam)
         - (mu / (2.0 * lam)) * jnp.sqrt(4.0 * mu * lam * y + mu * mu * y * y))
    z = jax.random.uniform(uniform_key, (4096,), dtype=jnp.float64)
    expected = jnp.where(z <= mu / (mu + x), x, mu * mu / x)
    np.testing.assert_allclose(model.rvs(4096, seed=917), expected, rtol=1.2e-10, atol=0)


@pytest.mark.parametrize("mu,lam", [
    (1.0, 1e-8), (1.0, 1e-12), (1.0, 1e-16),
    (1.0, 1e-300), (1e300, 1e-100),
])
def test_inverse_gaussian_small_shape_support(mu, lam):
    draws = np.asarray(InverseGaussian(mu, lam).rvs(4096, seed=917))
    assert np.all(np.isfinite(draws) & (draws > 0))


def test_tiny_shape_inverse_gaussian_cdf():
    """The two-sided KS limit has null exceedance probability below 0.00001."""
    lam = 1e-10
    draws = np.asarray(InverseGaussian(1.0, lam).rvs(4096, seed=917))
    reference = stats.invgauss(mu=1.0 / lam, scale=lam)
    assert stats.kstest(draws, reference.cdf).statistic < 0.04


@pytest.mark.parametrize("mu,lam", [(10.0, 0.1), (1.0, 1.0), (0.1, 1e3), (1.0, 1e-10)])
def test_inverse_gaussian_sample_matches_exact_roots(mu, lam):
    """Draws agree with 60-digit evaluation of the roots to 2e-15 (measured 8.4e-16)."""
    n = 256
    normal_key, uniform_key = jax.random.split(jax.random.PRNGKey(917))
    nu = np.asarray(jax.random.normal(normal_key, (n,), dtype=jnp.float64))
    z = np.asarray(jax.random.uniform(uniform_key, (n,), dtype=jnp.float64))
    with localcontext() as ctx:
        ctx.prec = 60
        m, l = Decimal(mu), Decimal(lam)
        expected = []
        for nu_i, z_i in zip(nu, z, strict=True):
            t = m * Decimal(float(nu_i)) ** 2 / (2 * l)
            x1 = m / (1 + t + (t * (t + 2)).sqrt())
            expected.append(x1 if Decimal(float(z_i)) <= m / (m + x1) else m * m / x1)
        draws = np.asarray(InverseGaussian(mu, lam).rvs(n, seed=917))
        worst = max(abs((Decimal(float(d)) - e) / e) for d, e in zip(draws, expected, strict=True))
    assert worst < Decimal("2e-15")
