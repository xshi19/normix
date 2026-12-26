"""Skewness / excess kurtosis of normal variance-mean mixtures (review F1)."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats

from normix.distributions.gamma import Gamma
from normix.distributions.generalized_hyperbolic import (
    GeneralizedHyperbolic,
    UnivariateGeneralizedHyperbolic,
)
from normix.distributions.generalized_inverse_gaussian import GIG
from normix.distributions.inverse_gamma import InverseGamma
from normix.distributions.inverse_gaussian import InverseGaussian
from normix.distributions.normal_inverse_gamma import (
    FactorNormalInverseGamma,
    NormalInverseGamma,
    UnivariateNormalInverseGamma,
)
from normix.distributions.normal_inverse_gaussian import (
    NormalInverseGaussian,
    UnivariateNormalInverseGaussian,
)
from normix.distributions.variance_gamma import (
    UnivariateVarianceGamma,
    VarianceGamma,
)


# ---------------------------------------------------------------------------
# Subordinator raw moments
# ---------------------------------------------------------------------------

def test_gamma_raw_moments_match_closed_form():
    g = Gamma(alpha=2.5, beta=1.3)
    ks = jnp.array([1.0, 2.0, 3.0, 4.0])
    got = np.asarray(g.raw_moments(ks))
    alpha, beta = 2.5, 1.3
    want = np.array([
        alpha / beta,
        alpha * (alpha + 1) / beta ** 2,
        alpha * (alpha + 1) * (alpha + 2) / beta ** 3,
        alpha * (alpha + 1) * (alpha + 2) * (alpha + 3) / beta ** 4,
    ])
    np.testing.assert_allclose(got, want, rtol=1e-12)


def test_invgamma_raw_moments_match_closed_form():
    ig = InverseGamma(alpha=6.0, beta=2.0)
    ks = jnp.array([1.0, 2.0, 3.0, 4.0])
    got = np.asarray(ig.raw_moments(ks))
    alpha, beta = 6.0, 2.0
    want = np.array([
        beta / (alpha - 1),
        beta ** 2 / ((alpha - 1) * (alpha - 2)),
        beta ** 3 / ((alpha - 1) * (alpha - 2) * (alpha - 3)),
        beta ** 4 / ((alpha - 1) * (alpha - 2) * (alpha - 3) * (alpha - 4)),
    ])
    np.testing.assert_allclose(got, want, rtol=1e-12)


@pytest.mark.contract
def test_invgamma_mean_var_inf_outside_existence():
    """Review §6: meromorphic Γ continuation is not a moment."""
    ig = InverseGamma(0.5, 1.0)
    assert np.isposinf(float(ig.mean()))
    assert np.isposinf(float(ig.var()))
    assert np.isposinf(float(ig.raw_moment(1.0)))
    assert np.all(np.isposinf(np.asarray(
        ig.raw_moments(jnp.array([1.0, 2.0, 3.0, 4.0])))))

    ig15 = InverseGamma(1.5, 1.0)
    np.testing.assert_allclose(float(ig15.mean()), 2.0, rtol=1e-12)
    assert np.isposinf(float(ig15.var()))
    assert np.isposinf(float(ig15.raw_moment(2.0)))
    assert np.isposinf(float(ig15.raw_moment(1.5)))

    ig25 = InverseGamma(2.5, 1.0)
    np.testing.assert_allclose(float(ig25.mean()), 1.0 / 1.5, rtol=1e-12)
    np.testing.assert_allclose(
        float(ig25.var()), 1.0 / (1.5 ** 2 * 0.5), rtol=1e-12)
    mixed = np.asarray(ig25.raw_moments(jnp.array([1.0, 2.0, 3.0])))
    assert np.isfinite(mixed[0]) and np.isfinite(mixed[1])
    assert np.isposinf(mixed[2])

    m_jit = jax.jit(lambda d: d.mean())(ig)
    assert np.isposinf(float(m_jit))

    def _mean_of_alpha(a):
        return InverseGamma(a, 1.0).mean()
    assert not np.isnan(float(jax.grad(_mean_of_alpha)(jnp.asarray(1.0))))


def test_gig_raw_moment_matches_mean_var():
    gig = GIG(p=0.7, a=1.4, b=0.9)
    m1, m2 = np.asarray(gig.raw_moments(jnp.array([1.0, 2.0])))
    np.testing.assert_allclose(m1, float(gig.mean()), rtol=1e-10)
    np.testing.assert_allclose(m2 - m1 ** 2, float(gig.var()), rtol=1e-10)


def test_ig_raw_moments_match_gig_embedding():
    ig = InverseGaussian(mu=1.2, lam=0.8)
    ks = jnp.array([1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(
        np.asarray(ig.raw_moments(ks)),
        np.asarray(ig.to_gig().raw_moments(ks)),
        rtol=1e-12,
    )


# ---------------------------------------------------------------------------
# Closed-form special cases
# ---------------------------------------------------------------------------

def test_symmetric_vg_excess_kurtosis_is_3_over_alpha():
    """γ = 0 ⇒ excess kurtosis = 3/α for VarianceGamma."""
    alpha = 2.0
    vg = UnivariateVarianceGamma.from_classical(
        mu=0.0, gamma=0.0, sigma=1.0, alpha=alpha, beta=1.0)
    np.testing.assert_allclose(float(vg.skewness()), 0.0, atol=1e-12)
    np.testing.assert_allclose(float(vg.kurtosis()), 3.0 / alpha, rtol=1e-12)


def test_symmetric_ninvg_excess_kurtosis_is_3_over_alpha_minus_2():
    """γ = 0 ⇒ excess kurtosis = 3/(α−2) for NormalInverseGamma (α > 2)."""
    alpha = 5.0
    ninvg = UnivariateNormalInverseGamma.from_classical(
        mu=0.0, gamma=0.0, sigma=1.0, alpha=alpha, beta=2.0)
    np.testing.assert_allclose(float(ninvg.skewness()), 0.0, atol=1e-12)
    np.testing.assert_allclose(
        float(ninvg.kurtosis()), 3.0 / (alpha - 2.0), rtol=1e-12)


def _ninvg_uni(mu, gamma, alpha, beta=1.0, sigma=1.0):
    return UnivariateNormalInverseGamma.from_classical(
        mu=mu, gamma=gamma, sigma=sigma, alpha=alpha, beta=beta)


@pytest.mark.contract
def test_symmetric_ninvg_mean_student_t_existence():
    """γ=0 is Student-t with ν=2α. Cauchy (ν=1) mean is +∞, not μ."""
    mu = 1.7
    cauchy = _ninvg_uni(mu, 0.0, 0.5)
    m = float(cauchy.mean())
    assert np.isposinf(m)
    assert not np.isnan(m)

    t15 = _ninvg_uni(mu, 0.0, 0.75)
    np.testing.assert_allclose(float(t15.mean()), mu, rtol=1e-12)

    skewed = _ninvg_uni(0.0, 0.3, 0.5)
    assert np.isposinf(float(skewed.mean()))
    assert not np.isnan(float(skewed.mean()))


@pytest.mark.contract
def test_symmetric_ninvg_cov_inf_when_mean_of_y_diverges():
    """γ=0, α=1/2: Cov(X)=E[Y]Σ is +∞, not the meromorphic −2Σ."""
    sigma = jnp.array([[1.0, 0.3], [0.3, 2.0]])
    ninvg = NormalInverseGamma.from_classical(
        mu=jnp.array([0.0, 0.0]),
        gamma=jnp.array([0.0, 0.0]),
        sigma=sigma, alpha=0.5, beta=1.0,
    )
    cov = np.asarray(ninvg.cov())
    assert np.all(np.isposinf(cov))
    assert not np.any(np.isnan(cov))

    t3 = NormalInverseGamma.from_classical(
        mu=jnp.array([0.0, 0.0]),
        gamma=jnp.array([0.0, 0.0]),
        sigma=sigma, alpha=1.5, beta=1.0,
    )
    cov_t3 = np.asarray(t3.cov())
    assert np.all(np.isfinite(cov_t3))
    np.testing.assert_allclose(cov_t3, 2.0 * np.asarray(sigma), rtol=1e-12)


@pytest.mark.contract
def test_symmetric_ninvg_t3_skewness_and_kurtosis_are_inf():
    r"""The :math:`t_3` law has neither a third nor a fourth moment."""
    t3 = _ninvg_uni(0.0, 0.0, 1.5)
    assert np.isposinf(float(t3.skewness()))
    assert np.isposinf(float(t3.kurtosis()))


@pytest.mark.contract
def test_structural_zero_moment_slopes():
    """A vanishing drift removes the singular inward slope of the next mixing moment."""
    def moments(a):
        def model(p):
            return GeneralizedHyperbolic.from_classical(
                mu=jnp.zeros(2), gamma=jnp.array([0., 1.]), sigma=jnp.eye(2), p=p, a=a, b=2.)

        return jnp.array([model(-1.5).mean()[0], model(-2.5).cov()[0, 0],
                          model(-3.5).skewness()[0], model(-4.5).kurtosis()[0]])

    for derivative in (jax.jacfwd, jax.jacrev):
        slopes = jax.jit(derivative(moments))(0.)
        np.testing.assert_allclose(slopes, [0., -4 / 9, 0., -3 / (2.5**2 * 1.5)], atol=1e-13)


@pytest.mark.contract
def test_only_exact_drift_zeros_remove_divergent_variance():
    model = NormalInverseGamma.from_classical(
        mu=jnp.zeros(2), gamma=jnp.array([0., 1e-200]), sigma=jnp.eye(2), alpha=1.5, beta=1.)
    np.testing.assert_array_equal(model.cov(), [[2., np.inf], [np.inf, np.inf]])


@pytest.mark.contract
def test_mixed_drift_covariance_threshold():
    def covariance(alpha):
        model = NormalInverseGamma.from_classical(
            mu=jnp.zeros(2), gamma=jnp.array([1., 0.]), sigma=jnp.eye(2), alpha=alpha, beta=1.)
        return model.cov()[0, 1]

    alpha = jnp.array([1.25, np.nextafter(1.5, 0.), 1.5, np.nextafter(1.5, 2.), 1.75])
    np.testing.assert_array_equal(jax.jit(jax.vmap(covariance))(alpha), [np.inf, np.inf, np.inf, 0., 0.])


@pytest.mark.contract
def test_mixed_drift_covariance_scale_derivative():
    def covariance(beta):
        model = NormalInverseGamma.from_classical(
            mu=jnp.zeros(2), gamma=jnp.array([1., 0.]), sigma=jnp.array([[1., .5], [.5, 1.]]),
            alpha=1.75, beta=beta)
        return model.cov()[0, 1]

    for derivative in (jax.jacfwd, jax.grad):
        np.testing.assert_allclose(jax.jit(derivative(covariance))(1.), 2 / 3, rtol=1e-12)


@pytest.mark.contract
def test_nig_mixed_drift_covariance_overflowing_variance():
    model = NormalInverseGaussian.from_classical(
        mu=jnp.zeros(2), gamma=jnp.array([1., 0.]), sigma=jnp.array([[1., .5], [.5, 1.]]),
        mu_ig=1e200, lam=1.)
    np.testing.assert_allclose(model.cov(), [[np.inf, 5e199], [5e199, 1e200]], rtol=1e-12)


@pytest.mark.contract
def test_gh_zero_drift_mixed_derivative():
    def mean(params):
        gamma, b = params
        return GeneralizedHyperbolic.from_classical(
            mu=jnp.zeros(1), gamma=jnp.array([gamma]), sigma=jnp.eye(1),
            p=-1.5, a=0., b=b).mean()[0]

    for hessian in (jax.hessian(mean), jax.jacrev(jax.jacfwd(mean))):
        np.testing.assert_allclose(jax.jit(hessian)(jnp.array([0., 2.])),
                                   [[0., 1.], [1., 0.]], rtol=1e-12, atol=0.)


@pytest.mark.contract
def test_gh_zero_drift_overflowing_variance():
    t = np.finfo(float).tiny
    model = GeneralizedHyperbolic.from_classical(
        mu=jnp.zeros(1), gamma=jnp.zeros(1), sigma=jnp.eye(1), p=.5, a=t, b=0.)
    np.testing.assert_allclose(model.cov(), [[1. / t]], rtol=1e-12)


@pytest.mark.contract
@pytest.mark.parametrize("p,a,b,expected", [(-2.5, 0., 2., 8 / 9), (1., 2., 0., .5)])
def test_gh_zero_drift_covariance_mixed_derivative(p, a, b, expected):
    def covariance(gamma, b):
        return GeneralizedHyperbolic.from_classical(
            mu=jnp.zeros(2), gamma=jnp.array([gamma, 1.]), sigma=jnp.eye(2),
            p=p, a=a, b=b).cov()[0, 1]

    mixed = jax.jit(jax.jacfwd(jax.grad(covariance), argnums=1))
    np.testing.assert_allclose(mixed(0., b), expected, rtol=1e-12)


@pytest.mark.contract
def test_symmetric_mean_mixed_derivative():
    """A finite drift derivative still depends on the inverse-gamma scale."""
    def mean(params):
        return _ninvg_uni(0., params[0], 1.5, beta=params[1]).mean()

    np.testing.assert_allclose(jax.hessian(mean)(jnp.array([0., 1.])), [[0., 2.], [2., 0.]])


@pytest.mark.contract
def test_partially_symmetric_ninvg_mean_gamma_zero_split():
    """A zero γ_i must not form 0·∞; that coordinate uses E[√Y]."""
    ninvg = NormalInverseGamma.from_classical(
        mu=jnp.array([1.0, 2.0]),
        gamma=jnp.array([0.0, 0.4]),
        sigma=jnp.array([[1.0, 0.0], [0.0, 1.0]]),
        alpha=0.75, beta=1.0,
    )
    m = np.asarray(ninvg.mean())
    np.testing.assert_allclose(m[0], 1.0, rtol=1e-12)
    assert np.isposinf(m[1])
    assert not np.isnan(m[1])


@pytest.mark.contract
def test_symmetric_vg_moments_exist_for_small_alpha():
    """Gamma subordinators have every positive moment; do not copy InvGamma."""
    vg = UnivariateVarianceGamma.from_classical(
        mu=1.0, gamma=0.0, sigma=1.0, alpha=0.2, beta=1.0)
    np.testing.assert_allclose(float(vg.mean()), 1.0, rtol=1e-12)
    assert np.isfinite(float(vg.var()))
    assert np.isfinite(float(vg.kurtosis()))
    np.testing.assert_allclose(float(vg.kurtosis()), 3.0 / 0.2, rtol=1e-12)


@pytest.mark.contract
def test_factor_ninvg_inherits_gamma_zero_split():
    fa = FactorNormalInverseGamma.from_classical(
        mu=jnp.array([1.0, 2.0]),
        gamma=jnp.array([0.0, 0.0]),
        F=jnp.array([[1.0], [0.5]]),
        D=jnp.array([0.4, 0.6]),
        alpha=0.5, beta=1.0,
    )
    assert np.all(np.isposinf(np.asarray(fa.mean())))
    assert np.all(np.isposinf(np.asarray(fa.cov())))

    t3 = FactorNormalInverseGamma.from_classical(
        mu=jnp.array([0.0, 0.0]),
        gamma=jnp.array([0.0, 0.0]),
        F=jnp.array([[1.0], [0.5]]),
        D=jnp.array([0.4, 0.6]),
        alpha=1.5, beta=1.0,
    )
    assert np.all(np.isposinf(np.asarray(t3.kurtosis())))
    assert np.all(np.isfinite(np.asarray(t3.cov())))


@pytest.mark.contract
def test_mixture_mean_autodiff_at_gamma_zero_when_e_y_finite():
    """γ=0 split must not fire when E[Y] is finite: d(mean)/dγ = E[Y]."""
    from normix.mixtures.marginal import _normal_mixture_mean
    sub = Gamma(alpha=2.0, beta=1.0)
    mu = jnp.array([0.0])

    def m(g):
        return _normal_mixture_mean(mu, jnp.array([g]), sub)[0]

    np.testing.assert_allclose(float(m(0.0)), 0.0, atol=1e-12)
    np.testing.assert_allclose(float(jax.grad(m)(0.0)), 2.0, rtol=1e-10)


@pytest.mark.contract
def test_cauchy_ninvg_cdf_stays_finite():
    """PINV is centred at μ when E[X] does not exist."""
    cauchy = _ninvg_uni(1.7, 0.0, 0.5)
    F = float(cauchy.cdf(1.7))
    assert np.isfinite(F)
    assert 0.0 < F < 1.0


# ---------------------------------------------------------------------------
# Multivariate consistency with univariate projection
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("factory", [
    lambda: VarianceGamma.from_classical(
        mu=jnp.array([0.1, -0.2]),
        gamma=jnp.array([0.4, -0.3]),
        sigma=jnp.array([[1.2, 0.2], [0.2, 0.9]]),
        alpha=2.5, beta=1.0),
    lambda: NormalInverseGaussian.from_classical(
        mu=jnp.array([0.0, 0.1]),
        gamma=jnp.array([0.5, -0.2]),
        sigma=jnp.array([[1.0, 0.3], [0.3, 1.1]]),
        mu_ig=1.0, lam=1.5),
    lambda: NormalInverseGamma.from_classical(
        mu=jnp.array([0.0, 0.0]),
        gamma=jnp.array([0.2, 0.3]),
        sigma=jnp.array([[1.0, 0.1], [0.1, 1.0]]),
        alpha=6.0, beta=2.0),
    lambda: GeneralizedHyperbolic.from_classical(
        mu=jnp.array([0.0, 0.2]),
        gamma=jnp.array([-0.3, 0.4]),
        sigma=jnp.array([[1.0, 0.25], [0.25, 1.2]]),
        p=-0.5, a=1.5, b=1.0),
])
def test_component_skew_kurt_match_projection(factory):
    model = factory()
    skew = np.asarray(model.skewness())
    kurt = np.asarray(model.kurtosis())
    for i in range(model.d):
        e_i = jnp.zeros(model.d).at[i].set(1.0)
        uni = model.project(e_i)
        np.testing.assert_allclose(
            skew[i], float(uni.skewness()), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(
            kurt[i], float(uni.kurtosis()), rtol=1e-10, atol=1e-12)


# ---------------------------------------------------------------------------
# Sample-moment agreement (contract)
# ---------------------------------------------------------------------------

@pytest.mark.contract
@pytest.mark.parametrize("name,model", [
    ("VG", UnivariateVarianceGamma.from_classical(
        mu=0.0, gamma=0.5, sigma=1.0, alpha=3.0, beta=1.5)),
    ("NIG", UnivariateNormalInverseGaussian.from_classical(
        mu=0.0, gamma=0.4, sigma=1.0, mu_ig=1.0, lam=2.0)),
    ("NInvG", UnivariateNormalInverseGamma.from_classical(
        mu=0.0, gamma=0.3, sigma=1.0, alpha=6.0, beta=2.0)),
    ("GH", UnivariateGeneralizedHyperbolic.from_classical(
        mu=0.0, gamma=0.35, sigma=1.0, p=0.5, a=1.2, b=1.0)),
])
def test_univariate_skew_kurt_vs_sample(name, model):
    del name
    x = np.asarray(model.rvs(80_000, seed=11), dtype=np.float64)
    np.testing.assert_allclose(
        float(model.skewness()), stats.skew(x), rtol=0.08, atol=0.05)
    np.testing.assert_allclose(
        float(model.kurtosis()), stats.kurtosis(x, fisher=True),
        rtol=0.12, atol=0.08,
    )
