"""Log-density checks for the gallery's classical-to-SciPy conversions."""

from math import sqrt

import jax
import numpy as np
import pytest
from scipy import stats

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
    ref = stats.t(df=2*alpha, loc=mu, scale=sqrt(beta/alpha*sigma))
    _assert_logpdf(model, ref, np.linspace(-3, 3, 9))


def test_normal_inverse_gamma_scipy_boundary(rng):
    mu, gamma = rng.normal(size=2)
    sigma, alpha, beta = rng.uniform(0.3, 4.0, size=3)
    b = 2*beta
    b_scipy = gamma*sqrt(b/sigma)
    ref = stats.genhyperbolic(
        p=-alpha, a=abs(b_scipy), b=b_scipy, loc=mu, scale=sqrt(sigma*b),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        assert np.isnan(ref.logpdf(np.linspace(-3, 3, 9))).all()
