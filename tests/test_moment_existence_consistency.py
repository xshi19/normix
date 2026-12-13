"""Moment domains and values for equivalent normal mixture laws."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import special

from normix import (
    GIG,
    FactorGeneralizedHyperbolic,
    FactorNormalInverseGamma,
    Gamma,
    GeneralizedHyperbolic,
    InverseGamma,
    InverseGaussian,
    NormalInverseGamma,
    StudentT,
    UnivariateGeneralizedHyperbolic,
    UnivariateNormalInverseGamma,
    UnivariateStudentT,
)

pytestmark = pytest.mark.contract


@jax.jit
def _moments(model):
    return model.mean(), model.cov(), model.skewness(), model.kurtosis()


def _expected_moments(mu, sigma, gamma, nu):
    """Compute the mixture cumulants from the inverse-gamma cumulants."""
    symmetric = gamma == 0
    mean_y = nu / (nu - 2) if nu > 2 else 0.0
    var_y = 2 * mean_y**2 / (nu - 4) if nu > 4 else 0.0
    mean = np.where(nu > np.where(symmetric, 1, 2), mu + gamma * mean_y, np.inf)
    gg = np.outer(gamma, gamma)
    cov = np.where(nu > np.where(gg == 0, 2, 4), mean_y * sigma + var_y * gg, np.inf)

    skew = np.where(symmetric & (nu > 3), 0.0, np.inf)
    kurt = np.full_like(mu, np.inf)
    if nu > 4:
        kurt[symmetric] = 6 / (nu - 4)
    if nu > 6:
        s = np.diag(sigma)
        var = np.diag(cov)
        k3 = 8 * mean_y * var_y / (nu - 6)
        skew = (gamma**3 * k3 + 3 * gamma * s * var_y) / var**1.5
        if nu > 8:
            k4 = 12 * (5 * nu - 22) * var_y**2 / ((nu - 6) * (nu - 8))
            kurt = (gamma**4 * k4 + 6 * gamma**2 * s * k3 + 3 * s**2 * var_y) / var**2
    return mean, cov, skew, kurt


@pytest.mark.parametrize("nu", [1., 1.5, 2., 2.5, 3., 3.5, 4., 5., 6., 7., 8., 9.])
@pytest.mark.parametrize("gamma", [(0.,), (0.5,), (0., 0.), (0.5, 0.5), (0.5, 0.)])
def test_inverse_gamma_mixture_embeddings(nu, gamma):
    d = len(gamma)
    mu = np.array([0.75, -0.5])[:d]
    gamma = np.asarray(gamma)
    F = np.array([[0.5], [0.75]])[:d]
    D = np.array([1.25, 0.5])[:d]
    sigma = F @ F.T + np.diag(D)
    expected = _expected_moments(mu, sigma, gamma, nu)
    invg = dict(alpha=nu / 2, beta=nu / 2)
    gig = dict(p=-nu / 2, a=0.0, b=nu)
    full = dict(mu=mu, gamma=gamma, sigma=sigma)
    models = [
        NormalInverseGamma.from_classical(**full, **invg),
        GeneralizedHyperbolic.from_classical(**full, **gig),
    ]
    if not gamma.any():
        models.append(StudentT.from_classical(mu=mu, sigma=sigma, nu=nu))
    if d == 1:
        scalar = dict(mu=mu[0], gamma=gamma[0], sigma=sigma[0, 0])
        models.append(UnivariateNormalInverseGamma.from_classical(**scalar, **invg))
        models.append(UnivariateGeneralizedHyperbolic.from_classical(**scalar, **gig))
        if not gamma.any():
            models.append(UnivariateStudentT.from_classical(mu=mu[0], sigma=sigma[0, 0], nu=nu))
    else:
        factor = dict(mu=mu, gamma=gamma, F=F, D=D)
        models.append(FactorNormalInverseGamma.from_classical(**factor, **invg))
        models.append(FactorGeneralizedHyperbolic.from_classical(**factor, **gig))

    for model in models:
        for got, want in zip(_moments(model), expected, strict=True):
            assert not np.isnan(got).any()
            np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12,
                                       err_msg=type(model).__name__)


@jax.jit
def _raw_moments(law, ks):
    return law.raw_moments(ks), jax.vmap(law.raw_moment)(ks)


@pytest.mark.parametrize("law", [Gamma, InverseGamma])
@pytest.mark.parametrize("alpha", [1.0, 1.5, 2.0, 2.5])
def test_gig_boundary_moments(law, alpha):
    beta = 1.75
    ks = np.arange(-3., 3.5, 0.5)
    orders = ks if law is Gamma else -ks
    finite = orders > -alpha
    expected = np.full_like(ks, np.inf)
    k = orders[finite]
    expected[finite] = special.gamma(alpha + k) / (special.gamma(alpha) * beta**k)
    sub = law(alpha, beta)
    gig = sub.to_gig()
    for dist in (sub, gig):
        for got in _raw_moments(dist, ks):
            np.testing.assert_allclose(got, expected, rtol=1e-12)
    np.testing.assert_allclose(gig.mean(), sub.mean(), rtol=1e-12)
    np.testing.assert_allclose(gig.var(), sub.var(), rtol=1e-12)


@jax.jit
@jax.grad
def _moment_gradient(params):
    gig = GIG(*params)
    moments = gig.raw_moments(jnp.array([-2.5, 0.5, 1.5, 2.5]))
    return gig.raw_moment(1.0) + jnp.sum(jnp.where(jnp.isfinite(moments), moments, 0.0))


@pytest.mark.parametrize("params", [(0.0, 1.2, 0.8), (-2.5, 0., 3.), (2.5, 3., 0.)])
def test_gig_moment_gradients(params):
    _, a, b = params
    grad = _moment_gradient(jnp.array(params))
    assert np.isfinite(grad)[[True, a > 0, b > 0]].all()


def test_inverse_gaussian_moments_at_small_positive_rate():
    ig = InverseGaussian(mu=2e16, lam=2.0)
    np.testing.assert_allclose(ig.raw_moment(1.), ig.mean(), rtol=1e-12)
    np.testing.assert_allclose(ig.raw_moments(jnp.array([1., 2.])),
                               [ig.mean(), ig.var() + ig.mean()**2], rtol=1e-12)


@pytest.mark.parametrize("alpha", [2.5, 5.0])
def test_skewness_derivative_at_zero_drift(alpha):
    def skew(gamma):
        return UnivariateNormalInverseGamma.from_classical(
            mu=0., gamma=gamma, sigma=1.5, alpha=alpha, beta=2.).skewness()

    y = InverseGamma(alpha, 2.)
    expected = 3 * 1.5 * y.var() / (1.5 * y.mean())**1.5
    np.testing.assert_allclose(jax.grad(skew)(0.), expected, rtol=1e-12)
