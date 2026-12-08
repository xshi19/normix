"""Log-density checks for the gallery's classical-to-SciPy conversions."""

import warnings
from math import sqrt

import jax
import numpy as np
import pytest
from scipy import stats
from scipy.integrate import IntegrationWarning, quad

from normix import (
    GIG,
    Gamma,
    InverseGamma,
    InverseGaussian,
    MultivariateNormal,
    UnivariateGeneralizedHyperbolic,
    UnivariateNormalInverseGamma,
    UnivariateNormalInverseGaussian,
)


@pytest.fixture(params=[17, 42])
def rng(request):
    return np.random.default_rng(request.param)


def _assert_logpdf(model, reference, x, *, observations=None):
    actual = jax.vmap(model.log_prob)(x if observations is None else observations)
    np.testing.assert_allclose(
        actual, reference.logpdf(x), rtol=1e-10, atol=1e-10, equal_nan=False,
    )


def _scipy_gig(p, a, b):
    return stats.geninvgauss(p=p, b=sqrt(a*b), scale=sqrt(b/a))


def _scipy_gh_params(mu, gamma, sigma, a, b):
    A = a + gamma**2 / sigma
    return dict(a=sqrt(A*b), b=gamma*sqrt(b/sigma), loc=mu, scale=sqrt(sigma*b))


def test_gig(rng):
    p = rng.normal()
    a, b = rng.uniform(0.3, 4.0, size=2)
    _assert_logpdf(GIG(p=p, a=a, b=b), _scipy_gig(p, a, b), np.geomspace(0.1, 8, 9))


@pytest.mark.parametrize(("model_class", "reference"), [
    (Gamma, lambda alpha, beta: stats.gamma(a=alpha, scale=1/beta)),
    (InverseGamma, lambda alpha, beta: stats.invgamma(a=alpha, scale=beta)),
    (InverseGaussian, lambda mu, lam: stats.invgauss(mu=mu/lam, scale=lam)),
])
def test_positive_distributions(rng, model_class, reference):
    params = rng.uniform(0.3, 4.0, size=2)
    _assert_logpdf(model_class(*params), reference(*params), np.geomspace(0.1, 8, 9))


def test_normal(rng):
    m = rng.normal()
    s2 = rng.uniform(0.3, 4.0)
    model = MultivariateNormal.from_classical(mu=[m], sigma=[[s2]])
    x = np.linspace(-3, 3, 9)
    _assert_logpdf(model, stats.norm(loc=m, scale=sqrt(s2)), x, observations=x[:, None])


def test_generalized_hyperbolic(rng):
    mu, gamma, p = rng.normal(size=3)
    sigma, a, b = rng.uniform(0.3, 4.0, size=3)
    model = UnivariateGeneralizedHyperbolic.from_classical(
        mu=mu, gamma=gamma, sigma=sigma, p=p, a=a, b=b,
    )
    ref = stats.genhyperbolic(p=p, **_scipy_gh_params(mu, gamma, sigma, a, b))
    _assert_logpdf(model, ref, np.linspace(-3, 3, 9))


def test_normal_inverse_gaussian(rng):
    mu, gamma = rng.normal(size=2)
    sigma, mu_ig, lam = rng.uniform(0.3, 4.0, size=3)
    model = UnivariateNormalInverseGaussian.from_classical(
        mu=mu, gamma=gamma, sigma=sigma, mu_ig=mu_ig, lam=lam,
    )
    params = _scipy_gh_params(mu, gamma, sigma, a=lam/mu_ig**2, b=lam)
    x = np.linspace(-3, 3, 9)
    _assert_logpdf(model, stats.norminvgauss(**params), x)
    _assert_logpdf(model, stats.genhyperbolic(p=-0.5, **params), x)


def test_normal_inverse_gamma_student_t(rng):
    mu = rng.normal()
    sigma, alpha, beta = rng.uniform(0.3, 4.0, size=3)
    model = UnivariateNormalInverseGamma.from_classical(
        mu=mu, gamma=0.0, sigma=sigma, alpha=alpha, beta=beta,
    )
    ref = stats.t(df=2*alpha, loc=mu, scale=sqrt(beta * sigma / alpha))
    _assert_logpdf(model, ref, np.linspace(-3, 3, 9))


def test_normal_inverse_gamma_scipy_boundary(rng):
    mu, gamma = rng.normal(size=2)
    sigma, alpha, beta = rng.uniform(0.3, 4.0, size=3)
    model = UnivariateNormalInverseGamma.from_classical(
        mu=mu, gamma=gamma, sigma=sigma, alpha=alpha, beta=beta,
    )
    mixing = stats.invgamma(a=alpha, scale=beta)

    def integrand(w, value):
        return stats.norm.pdf(value, loc=mu + gamma*w, scale=sqrt(sigma*w)) * mixing.pdf(w)

    x = np.linspace(-3, 3, 9)
    density = [
        quad(integrand, 0, np.inf, args=(value,), epsabs=1e-12, epsrel=1e-12)[0]
        for value in x
    ]
    np.testing.assert_allclose(
        jax.vmap(model.log_prob)(x), np.log(density), rtol=1e-10, atol=1e-10, equal_nan=False,
    )

    params = _scipy_gh_params(mu, gamma, sigma, a=0.0, b=2*beta)
    params["a"] = abs(params["b"])
    boundary = stats.genhyperbolic(p=-alpha, **params)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IntegrationWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        assert np.isnan(boundary.logpdf(x)).all()
        assert np.isnan(boundary.pdf(x)).all()
        assert np.isnan(boundary.mean())
        np.testing.assert_array_equal(boundary.cdf(x), 1)
        np.testing.assert_array_equal(boundary.sf(x), 1)
        with pytest.raises(ValueError):
            boundary.ppf(0.5)
        with pytest.raises((ValueError, RuntimeError)):
            boundary.ppf(0.75)
        assert np.isneginf(boundary.ppf(0)) and np.isposinf(boundary.ppf(1))
        with pytest.raises(ValueError):
            boundary.rvs(size=3, random_state=np.random.default_rng(0))
