"""Public GH-family regression cases NB-01 through NB-12."""

import re
import warnings
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import integrate, special, stats

from normix import (
    GIG,
    FactorGeneralizedHyperbolic,
    AffineUpdate,
    FactorNormalInverseGaussian,
    GeneralizedHyperbolic,
    IdentityUpdate,
    IncrementalEMFitter,
    InverseGaussian,
    NormalInverseGamma,
    NormalInverseGaussian,
    Shrinkage,
    UnivariateGeneralizedHyperbolic,
    UnivariateNormalInverseGamma,
    UnivariateVarianceGamma,
    VarianceGamma,
)
from normix.distributions.generalized_inverse_gaussian import _log_gig_partition
from normix.utils.bessel import _log_kve
from normix.utils.rvs import build_pinv_table


@pytest.mark.parametrize("d,p,a,b,x,g", [
    pytest.param(2, 0.7, 2.0, 0.8, 0.8, 0.3, id="interior"),
    pytest.param(2, 0.7, 1e45, 1e-45, 1e-23, 0.0, id="imbalanced"),
    pytest.param(1, 0.7, 1e45, 1e-45, 1e-23, 0.0, id="imbalanced-1d"),
    pytest.param(2, -0.7, 2.0, 1e-45, 0.1, 0.0, id="tiny-b"),
    pytest.param(2, 0.7, 1e-45, 2.0, 0.1, 0.0, id="tiny-a"),
])
def test_nb01_gh_log_density(d, p, a, b, x, g):
    """NB-01. GH log density agrees with the normal–GIG mixture integral."""
    if d == 1:
        model = UnivariateGeneralizedHyperbolic.from_classical(
            mu=0.0, gamma=g, sigma=1.0, p=p, a=a, b=b)
        point = x
    else:
        model = GeneralizedHyperbolic.from_classical(
            mu=np.zeros(d), gamma=[g, 0.0], sigma=np.eye(d), p=p, a=a, b=b)
        point = jnp.array([x, 0.0])

    rate, scale = a + g**2, b + x**2
    order = p - d / 2
    expected = (
        -d / 2 * np.log(2 * np.pi) + g * x
        + p / 2 * np.log(a / b) - np.log(special.kv(p, np.sqrt(a * b)))
        + order / 2 * np.log(scale / rate) + np.log(special.kv(order, np.sqrt(rate * scale)))
    )
    np.testing.assert_allclose(model.log_prob(point), expected, atol=1e-6, rtol=0)


def test_nb01_concentrated_gh_log_density():
    """NB-01. As the mixing variance vanishes, the GH density approaches a Gaussian."""
    gamma = np.array([0.3, 0.0])
    x = np.array([1.0, 0.0])
    model = GeneralizedHyperbolic.from_classical(
        mu=np.zeros(2), gamma=gamma, sigma=np.eye(2), p=-0.5, a=1e15, b=1e15)
    # The IG mixing variable has mean 1 and variance 1e-15 here.
    expected = stats.multivariate_normal.logpdf(x, mean=gamma, cov=np.eye(2))
    np.testing.assert_allclose(model.log_prob(x), expected, atol=1e-6, rtol=0)


def test_scaled_bessel_half_order_at_large_arguments():
    z = jnp.array([1e6, 1e15, 1e30])
    values, slopes = jax.jit(jax.vmap(jax.value_and_grad(lambda z: _log_kve(0.5, z))))(z)
    np.testing.assert_allclose(values, 0.5 * np.log(np.pi / (2 * z)), atol=1e-12, rtol=0)
    np.testing.assert_allclose(slopes, -0.5 / z, atol=0, rtol=1e-12)


@pytest.mark.parametrize("family,alpha,mixing", [
    pytest.param(VarianceGamma, 2.0, stats.gamma, id="variance-gamma"),
    pytest.param(NormalInverseGamma, 3.0, stats.invgamma, id="inverse-gamma"),
    pytest.param(NormalInverseGamma, 1.5, stats.invgamma, id="inverse-gamma-fractional"),
])
def test_nb02_exact_embedding(family, alpha, mixing):
    """NB-02. An exact boundary embedding preserves the marginal density."""
    x = np.ones(2)
    gamma = np.array([0.3, 0.0])
    model = family.from_classical(
        mu=np.zeros(2), gamma=gamma, sigma=np.eye(2), alpha=alpha, beta=1.0)
    prior = mixing(a=alpha, scale=1.0)

    def integrand(w):
        residual = x - w * gamma
        return prior.pdf(w) * np.exp(-(residual @ residual) / (2 * w)) / (2 * np.pi * w)

    density, _ = integrate.quad(integrand, 0.0, np.inf, epsabs=1e-12, epsrel=1e-12)
    gh = model.to_generalized_hyperbolic(boundary_eps=0.0)
    np.testing.assert_allclose(gh.log_prob(x), np.log(density), atol=1e-7, rtol=0)


@pytest.mark.parametrize("family", [VarianceGamma, NormalInverseGamma, NormalInverseGaussian])
def test_random_subfamily_embeddings(family):
    rng = np.random.default_rng(732)
    for _ in range(4):
        mu, gamma, x = rng.normal(size=(3, 3))
        F = rng.normal(size=(3, 1))
        D = rng.uniform(0.4, 2.0, size=3)
        params = dict(mu=mu, gamma=gamma, sigma=F @ F.T + np.diag(D))
        shape, rate = np.exp(rng.uniform(-1.5, 1.5, size=2))
        if family is NormalInverseGaussian:
            model = family.from_classical(**params, mu_ig=shape, lam=rate)
            gh = model.to_generalized_hyperbolic()
        else:
            model = family.from_classical(**params, alpha=shape, beta=rate)
            gh = model.to_generalized_hyperbolic(boundary_eps=0.0)
        factor = FactorGeneralizedHyperbolic.from_classical(
            mu=mu, gamma=gamma, F=F, D=D, p=gh.p, a=gh.a, b=gh.b)
        np.testing.assert_allclose(
            [gh.log_prob(x), factor.log_prob(x)], model.log_prob(x), rtol=0, atol=1e-11)


def test_gh_continuity_and_gradients_at_faces():
    def density(p, a, b, x):
        model = GeneralizedHyperbolic.from_classical(
            mu=jnp.zeros(2), gamma=jnp.array([0.3, 0.0]), sigma=jnp.eye(2), p=p, a=a, b=b)
        return model.log_prob(x)

    evaluate = jax.jit(jax.vmap(jax.value_and_grad(density, argnums=(0, 1, 2, 3)),
                                in_axes=(None, 0, 0, None)))
    # Face values from the GIG integral using mpmath loggamma and besselk at 70 digits.
    for p, a, b, expected in [(2.0, 2.0, 0.0, -2.8921274908690498),
                              (-3.0, 0.0, 2.0, -3.2416363301979556)]:
        eps = jnp.array([1e-12, 1e-24, 1e-100, 0.0])
        rates_a = jnp.where(a == 0.0, eps, a)
        rates_b = jnp.where(b == 0.0, eps, b)
        values, gradients = evaluate(p, rates_a, rates_b, jnp.ones(2))
        np.testing.assert_allclose(values, expected, rtol=0, atol=2e-12)
        for grad in gradients:
            assert np.isfinite(grad).all()


def test_divergent_gig_partitions():
    p = jnp.array([-1., 0., 1., 2., -1.])
    a = jnp.array([1., 1., 0., 1., -0.1])
    b = jnp.array([0., 0., 1., -0.1, 2.])
    assert np.isposinf(jax.jit(jax.vmap(_log_gig_partition))(p, a, b)).all()


@pytest.mark.contract
def test_nb12_nig_prior_log_moment():
    model = NormalInverseGaussian.from_classical(
        mu=jnp.zeros(1), gamma=jnp.zeros(1), sigma=jnp.eye(1), mu_ig=1., lam=1e-200,
    )
    np.testing.assert_allclose(model.compute_eta_from_model().E_log_Y, -459.2466557533477,
                               rtol=1e-10)


@jax.jit
def _quantiles_and_cdfs(model, q, reference):
    x = model.ppf(q)
    return x, model.cdf(jnp.stack([reference, x]))


@pytest.mark.parametrize("scale", [1e20, 1e305, 1e308])
def test_nb03_normal_with_wide_search_scale(scale):
    """The 4000 knots span 16 standard deviations, with second-order interpolation error."""
    u, x = jax.jit(lambda s: build_pinv_table(lambda w: -w**2 / 2, 0.0, scale=s))(
        jnp.asarray(scale))
    q = np.array([0.001, 0.5, 0.999])
    np.testing.assert_allclose(jnp.interp(q, u, x), stats.norm.ppf(q), rtol=5e-6, atol=1e-12)


@pytest.mark.parametrize("family,alpha,beta", [
    pytest.param(UnivariateNormalInverseGamma, 0.006, 0.006, id="t-df-0.012"),
    pytest.param(UnivariateNormalInverseGamma, 0.001, 0.001, id="t-df-0.002"),
    pytest.param(UnivariateVarianceGamma, 0.001, 1., id="vg-0.001"),
])
def test_nb03_extreme_shape_quantiles(family, alpha, beta):
    model = family.from_classical(mu=0., gamma=0., sigma=1., alpha=alpha, beta=beta)
    x = np.asarray(model.ppf(jnp.array([0.01, 0.5, 0.99])))
    assert np.isfinite(x).all()
    assert np.all(np.diff(x) > 0)


@pytest.mark.parametrize("df,scale", [
    pytest.param(3, 1.0, id="unit-t3"),
    pytest.param(1, 1.0, id="cauchy"),
    pytest.param(3, 100.0, id="wide-t3"),
])
def test_nb03_student_t_tails(df, scale):
    """NB-03. Symmetric normal–inverse-gamma tails have Student quantiles."""
    model = UnivariateNormalInverseGamma.from_classical(
        mu=0.0, gamma=0.0, sigma=scale**2, alpha=df / 2, beta=df / 2)
    q = np.array([0.001, 0.99, 0.999, 0.9999])
    x = stats.t.ppf(q, df=df, scale=scale)
    actual, (cdf, round_trip) = _quantiles_and_cdfs(model, q, x)
    np.testing.assert_allclose(actual, x, rtol=1e-3, atol=1e-8)
    np.testing.assert_allclose(np.where(q < 0.5, cdf, 1 - cdf), np.minimum(q, 1 - q),
                               rtol=3e-3, atol=1e-8)
    np.testing.assert_allclose(round_trip, q, rtol=0, atol=1e-14)


@pytest.mark.parametrize("sigma", [1., 1e4], ids=["unit", "wide"])
def test_nb03_wide_gh_quantiles(sigma):
    """NB-03. The interior GH quantiles scale with the Gaussian dispersion."""
    model = UnivariateGeneralizedHyperbolic.from_classical(
        mu=0.0, gamma=0.0, sigma=sigma, p=-0.5, a=2.0, b=2.0)
    q = np.array([0.75, 0.99, 0.999])
    # SciPy fixes the reciprocal GIG rate at 1, so its scale absorbs sqrt(b).
    expected = stats.genhyperbolic.ppf(q, p=-0.5, a=2.0, b=0.0, scale=np.sqrt(2 * sigma))
    actual, (cdf, _) = _quantiles_and_cdfs(model, q, expected)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(1 - cdf, 1 - q, rtol=5e-5, atol=1e-10)


def test_nb03_cauchy_sample_tails():
    """Both samplers' exceedance counts lie within five binomial standard deviations."""
    model = UnivariateNormalInverseGamma.from_classical(
        mu=0., gamma=0., sigma=1., alpha=0.5, beta=0.5)
    q = np.array([0.99, 0.999])
    cutoffs = stats.cauchy.ppf(q)
    n = 100_000
    for sampler in (model, model.quantile_table()):
        draws = np.asarray(sampler.rvs(n, seed=817))
        counts = np.count_nonzero(draws[:, None] > cutoffs, axis=0)
        assert np.all(np.abs(counts - n * (1 - q)) <= 5 * np.sqrt(n * q * (1 - q)))


def test_nb03_skewed_inverse_gamma_tail():
    """Integrate the conditional normal survival probability over the mixing precision."""
    gamma = 0.8
    model = UnivariateNormalInverseGamma.from_classical(
        mu=0., gamma=gamma, sigma=1., alpha=1.5, beta=1.5)
    precision = stats.gamma(a=1.5, scale=1 / 1.5)
    q = np.array([0.9, 0.99, 0.999])

    def integrand(v, x):
        return special.ndtr((gamma - x * v) / np.sqrt(v)) * precision.pdf(v)

    for x, tail in zip(np.asarray(model.ppf(q)), 1 - q, strict=True):
        prob, _ = integrate.quad(integrand, 0., np.inf, args=(x,), epsabs=1e-12)
        np.testing.assert_allclose(prob, tail, rtol=1e-3, atol=0)


def test_nb03_student_quantiles_scale_linearly():
    q = jnp.array([0.001, 0.25, 0.75, 0.999])
    ppf = jax.jit(lambda model: jax.vmap(model.ppf)(q))
    expected = stats.t.ppf(q, df=3)
    for scale in (1e-6, 1e-3, 1e3, 1e6):
        model = UnivariateNormalInverseGamma.from_classical(
            mu=0., gamma=0., sigma=scale**2, alpha=1.5, beta=1.5)
        np.testing.assert_allclose(ppf(model) / scale, expected, rtol=1e-3, atol=0)


@pytest.mark.parametrize("alpha", [0.25, 0.5])
def test_nb03_vg_pole_quantiles(alpha):
    model = UnivariateVarianceGamma.from_classical(
        mu=0., gamma=0., sigma=1., alpha=alpha, beta=1.)
    lower, median, upper = np.asarray(model.ppf(np.array([0.01, 0.5, 0.99])))
    np.testing.assert_allclose([lower, median], [-upper, 0.], rtol=0, atol=1e-11)
    mixing = stats.gamma(a=alpha)
    tail, _ = integrate.quad(lambda y: special.ndtr(-upper / np.sqrt(y)) * mixing.pdf(y),
                             0., np.inf, epsabs=1e-12)
    np.testing.assert_allclose(tail, 0.01, rtol=0.02, atol=0)


@pytest.mark.parametrize("lam", [
    pytest.param(1.0, id="unit-shape"),
    pytest.param(1e-10, id="tiny-shape"),
])
def test_nb04_inverse_gaussian_sample(lam):
    """NB-04. Inverse Gaussian draws have positive support and the expected median."""
    draws = np.asarray(InverseGaussian(mu=1.0, lam=lam).rvs(4096, seed=917))
    invalid = np.count_nonzero(~np.isfinite(draws) | (draws <= 0))
    assert invalid == 0, f"{invalid} invalid inverse Gaussian draws"
    median = stats.invgauss.ppf(0.5, mu=1 / lam, scale=lam)
    np.testing.assert_allclose(np.median(draws), median, rtol=0.15, atol=0)


def test_nb04_finite_nig_sample():
    """NB-04. Every sampled NIG observation has finite coordinates."""
    model = NormalInverseGaussian.from_classical(
        mu=np.zeros(2), gamma=np.zeros(2), sigma=np.eye(2), mu_ig=1.0, lam=1e-10)
    draws = np.asarray(model.rvs(2048, seed=917))
    invalid = np.count_nonzero(~np.isfinite(draws).all(axis=1))
    assert invalid == 0, f"{invalid} nonfinite NIG rows"


def _simulate_gh(size, seed, mu, gamma, sigma):
    rng = np.random.default_rng(seed)
    p, a, b = -1.2, 0.65, 1.4
    w = stats.geninvgauss.rvs(p, np.sqrt(a * b), scale=np.sqrt(b / a),
                              size=size, random_state=rng)[:, None]
    z = rng.normal(size=(size, len(mu))) @ np.linalg.cholesky(sigma).T
    return mu + w * gamma + np.sqrt(w) * z


def _assert_starved_gig_fit(model, x):
    """A one-step GIG solve stops EM and keeps the model passed to ``fit``."""
    result = model.fit(
        x, regularization="none", max_iter=40, m_step_backend="cpu",
        m_step_kwargs={"maxiter": 1},
    )
    assert result.solver_failed is True
    assert result.converged is False
    assert result.diverged is False
    assert result.n_iter == 1
    assert result.param_changes.shape == (1,)
    assert bool(jnp.isnan(result.param_changes[0]))
    for got, ref in zip(jax.tree.leaves(result.model), jax.tree.leaves(model), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))


def test_nb05_starved_inner_solve():
    """NB-05. A failed CPU M-step is ``solver_failed`` and keeps the initial model."""
    x = _simulate_gh(1200, 57238, [0.2, -0.3], [0.7, -0.35], [[1.0, 0.4], [0.4, 1.16]])[:176]
    model = GeneralizedHyperbolic.from_classical(
        mu=np.zeros(2), gamma=[0.1, 0.1], sigma=np.eye(2), p=0.65, a=2.0, b=1.0)
    _assert_starved_gig_fit(model, x)


def test_nb05_univariate_starved_inner_solve():
    """NB-05. The univariate GH uses the same CPU M-step failure report."""
    true = UnivariateGeneralizedHyperbolic.from_classical(
        mu=0.0, gamma=0.2, sigma=1.0, p=-0.5, a=1.5, b=1.0)
    model = UnivariateGeneralizedHyperbolic.from_classical(
        mu=0.0, gamma=0.0, sigma=1.0, p=0.65, a=2.0, b=1.0)
    _assert_starved_gig_fit(model, true.rvs(32, seed=0)[:, None])


def test_nb05_factor_starved_inner_solve():
    """NB-05. Factor GH reports the same CPU M-step failure."""
    model = FactorGeneralizedHyperbolic.from_classical(
        mu=np.zeros(2), gamma=np.zeros(2), F=np.array([[0.4], [0.3]]), D=np.ones(2),
        p=0.65, a=2.0, b=1.0)
    true = FactorGeneralizedHyperbolic.from_classical(
        mu=np.zeros(2), gamma=np.array([0.1, -0.2]), F=np.array([[0.4], [0.3]]),
        D=np.ones(2), p=-0.5, a=1.5, b=1.0)
    _assert_starved_gig_fit(model, true.rvs(32, seed=0))

@pytest.mark.slow
@pytest.mark.filterwarnings("error::UserWarning")
def test_nb06_rank_deficient_dense_fit():
    """NB-06. Warn before fitting even when the CPU GIG M-step later fails."""
    n, d = 12, 20
    mu = np.linspace(0.2, -0.2, d)
    gamma = 0.35 * (-1.0)**np.arange(d) / np.sqrt(d)
    sigma = 0.35**np.abs(np.arange(d)[:, None] - np.arange(d))
    sigma /= np.exp(np.linalg.slogdet(sigma)[1] / d)
    train = _simulate_gh(n + 512, 9340, mu, gamma, sigma)[:n]
    with pytest.warns(UserWarning, match=r"n=12\b.*d=20\b.*shrinkage.*factor.*more data"):
        model = GeneralizedHyperbolic.default_init(train)
    with pytest.warns(UserWarning, match=r"n=12\b.*d=20\b.*shrinkage.*factor.*more data"):
        result = model.fit(train, max_iter=40)
    assert result.solver_failed is True
    assert result.converged is False
    assert result.diverged is False
    assert result.n_iter == 1
    assert bool(jnp.isnan(result.param_changes[0]))
    for got, ref in zip(jax.tree.leaves(result.model), jax.tree.leaves(model), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))


@pytest.mark.parametrize("weights,n", [(None, 3), ([1, 0, 2, 0, 3], 5)])
def test_nb06_counts_positive_weight_observations(weights, n):
    x = np.random.default_rng(9).normal(size=(n, 3))
    model = NormalInverseGaussian.default_init(x, sample_weight=weights)
    with pytest.warns(UserWarning, match=r"n=3\b.*d=3\b"):
        model.fit(x, sample_weight=weights, max_iter=1)


@pytest.mark.filterwarnings("error::UserWarning")
def test_nb06_weight_concentration_does_not_reduce_the_count():
    x = np.random.default_rng(9).normal(size=(4, 3))
    weights = [10, 1, 1, 1]
    result = NormalInverseGaussian.default_init(x).fit(x, sample_weight=weights, max_iter=1)
    assert not result.solver_failed and not result.diverged


@pytest.mark.filterwarnings("error::UserWarning")
def test_nb06_incremental_uses_whole_sample_size():
    x = np.random.default_rng(9).normal(size=(5, 3))
    model = NormalInverseGaussian.default_init(x)
    key = jax.random.key(0)
    fitter = IncrementalEMFitter(batch_size=2, max_steps=1)
    with pytest.warns(UserWarning, match=r"n=3\b.*d=3\b"):
        fitter.fit(model, x[:3], key=key)
    assert fitter.fit(model, x, key=key).n_iter == 1


@pytest.mark.filterwarnings("error::UserWarning")
def test_nb06_factor_and_shrinkage_fit_small_samples():
    x = np.random.default_rng(9).normal(size=(2, 3))
    dense = NormalInverseGaussian.default_init(x)
    factor = FactorNormalInverseGaussian.default_init(x, r=1)
    for result in (
        factor.fit(x, max_iter=1),
        dense.fit(x, eta_update=Shrinkage(IdentityUpdate(), tau=1.0), max_iter=1),
    ):
        assert result.n_iter == 1
        assert not result.solver_failed and not result.diverged
        assert np.linalg.eigvalsh(result.model.sigma()).min() > 1e-6


@pytest.mark.filterwarnings("error::UserWarning")
def test_nb06_per_field_shrinkage_needs_a_scatter_weight():
    x = np.random.default_rng(9).normal(size=(3, 3))
    model = NormalInverseGaussian.default_init(x)
    tau = jax.tree.map(jnp.ones_like, model.compute_eta_from_model())
    no_scatter = eqx.tree_at(lambda t: t.E_XXT_inv_Y, tau, jnp.zeros((3, 3)))
    with pytest.warns(UserWarning, match=r"n=3\b.*d=3\b"):
        model.fit(x, eta_update=Shrinkage(IdentityUpdate(), tau=no_scatter), max_iter=1)
    result = model.fit(x, eta_update=Shrinkage(IdentityUpdate(), tau=tau), max_iter=1)
    assert not result.solver_failed and not result.diverged


def test_nb06_shrinkage_with_one_positive_scatter_weight_warns():
    x = np.random.default_rng(9).normal(size=(3, 3))
    model = NormalInverseGaussian.default_init(x)
    tau = jax.tree.map(jnp.ones_like, model.compute_eta_from_model())
    one_entry = jnp.diag(jnp.array([1.0, 0.0, 0.0]))
    partial = eqx.tree_at(lambda t: t.E_XXT_inv_Y, tau, one_entry)
    with pytest.warns(UserWarning, match=r"n=3\b.*d=3\b"):
        model.fit(x, eta_update=Shrinkage(IdentityUpdate(), tau=partial), max_iter=1)


def test_nb06_affine_update_needs_a_positive_definite_scatter_prior():
    x = np.random.default_rng(9).normal(size=(3, 3))
    model = NormalInverseGaussian.default_init(x)
    prior = model.compute_eta_from_model()
    rank_one = eqx.tree_at(lambda t: t.E_XXT_inv_Y, prior, jnp.ones((3, 3)))
    full_rank = eqx.tree_at(lambda t: t.E_XXT_inv_Y, prior, jnp.eye(3))
    with pytest.warns(UserWarning, match=r"n=3\b.*d=3\b"):
        model.fit(x, eta_update=AffineUpdate(a=rank_one), max_iter=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        model.fit(x, eta_update=AffineUpdate(a=full_rank), max_iter=1)


def test_nb06_gh_default_init_warns_once():
    x = np.random.default_rng(9).normal(size=(3, 4))
    with pytest.warns(UserWarning, match=r"n=3\b.*d=4\b") as record:
        GeneralizedHyperbolic.default_init(x)
    assert len(record) == 1


def test_nb06_vector_scatter_weight_does_not_abort():
    x = np.random.default_rng(9).normal(size=(3, 3))
    model = NormalInverseGaussian.default_init(x)
    tau = jax.tree.map(jnp.zeros_like, model.compute_eta_from_model())
    positive = eqx.tree_at(lambda t: t.E_XXT_inv_Y, tau, jnp.ones(3))
    partial = eqx.tree_at(lambda t: t.E_XXT_inv_Y, tau, jnp.array([1.0, 0.0, 1.0]))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        result = model.fit(
            x, eta_update=Shrinkage(IdentityUpdate(), tau=positive), max_iter=1)
    assert result.n_iter == 1
    assert not result.solver_failed and not result.diverged
    with pytest.warns(UserWarning, match=r"n=3\b.*d=3\b"):
        warned = model.fit(
            x, eta_update=Shrinkage(IdentityUpdate(), tau=partial), max_iter=1)
    assert warned.n_iter == 1


def test_nb06_nonsquare_affine_scatter_warns():
    x = np.random.default_rng(9).normal(size=(3, 3))
    model = NormalInverseGaussian.default_init(x)
    prior = eqx.tree_at(
        lambda t: t.E_XXT_inv_Y, model.compute_eta_from_model(), jnp.ones((3, 2)))
    with pytest.warns(UserWarning, match=r"n=3\b.*d=3\b"):
        result = model.fit(x, eta_update=AffineUpdate(a=prior), max_iter=0)
    assert result.n_iter == 0


def test_nb06_nonexistent_scatter_moment_still_warns():
    x = np.random.default_rng(9).normal(size=(3, 3))
    model = NormalInverseGaussian.default_init(x)
    source = NormalInverseGamma.from_classical(
        mu=np.ones(3), gamma=np.array([0.2, -0.1, 0.05]),
        sigma=np.eye(3), alpha=0.4, beta=1.0)
    prior = source.compute_eta_from_model()
    assert not np.all(np.isfinite(prior.E_XXT_inv_Y))
    with pytest.warns(UserWarning, match=r"n=3\b.*d=3\b"):
        result = model.fit(x, eta_update=AffineUpdate(a=prior), max_iter=0)
    assert result.n_iter == 0


@pytest.mark.parametrize("bad", [
    np.array([]),
    np.array(0.0),
    np.zeros((0, 2)),
    np.array([[np.nan, 1.0], [0.0, -0.2]]),
])
def test_nb06_gh_default_init_rejects_bad_samples(bad):
    model = NormalInverseGaussian.from_classical(
        mu=np.zeros(2), gamma=np.zeros(2), sigma=np.eye(2), mu_ig=1.0, lam=1.0)
    with pytest.raises(ValueError) as fit_error:
        model.fit(bad, max_iter=0)
    with pytest.raises(ValueError) as init_error:
        GeneralizedHyperbolic.default_init(bad)
    assert str(init_error.value) == str(fit_error.value)


@pytest.mark.xfail(strict=True, reason="NB-07: GH constructor accepts invalid parameters")
@pytest.mark.parametrize("sigma,a,b", [
    pytest.param([[1.0, 2.0], [2.0, 1.0]], 2.0, 1.0, id="indefinite-scatter"),
    pytest.param(np.eye(2), -2.0, 1.0, id="negative-a"),
    pytest.param(np.eye(2), 2.0, -1.5, id="negative-b"),
])
def test_nb07_invalid_gh_parameters(sigma, a, b):
    """NB-07. The constructor rejects inputs outside the GH parameter domain."""
    with pytest.raises((ValueError, TypeError, np.linalg.LinAlgError, eqx.EquinoxRuntimeError)):
        GeneralizedHyperbolic.from_classical(
            mu=np.zeros(2), gamma=np.zeros(2), sigma=sigma, p=0.3, a=a, b=b)


def test_nb08_warm_devroye_draw():
    """NB-08. A second eager draw of the same shape reuses its trace across seeds."""
    model = GIG(p=0.7, a=2.0, b=0.8)
    jax.block_until_ready(model.rvs(64, seed=0, method="devroye"))
    with jax.no_tracing():
        jax.block_until_ready(model.rvs(64, seed=1, method="devroye"))


@pytest.mark.xfail(strict=True, reason="NB-09: batched log_prob exposes a triangular solve error")
def test_nb09_batched_log_prob_message():
    """NB-09. A batched observation elicits guidance on the single-point API."""
    model = GeneralizedHyperbolic.from_classical(
        mu=np.zeros(2), gamma=[0.1, 0.0], sigma=np.eye(2), p=0.3, a=2.0, b=1.0)
    with pytest.raises((ValueError, TypeError), match=r"(?i)vmap|batch"):
        model.log_prob(jnp.ones((5, 2)))


@pytest.mark.xfail(strict=True, reason="NB-10: guide recommends inverse gamma for light tails")
def test_nb10_light_tail_recommendation():
    """NB-10. The guide excludes the power-law NInvG from its light-tail recommendation."""
    guide = (Path(__file__).resolve().parents[1] / "docs/user_guide/distributions.md").read_text()
    for paragraph in re.split(r"\n\s*\n|\n(?=[*-] )", guide):
        advice = " ".join(paragraph.split())
        if re.match(r"^(?:[-*] )?\**light[- ]to[- ]moderate tails\b", advice, re.I):
            assert "NormalInverseGamma" not in advice.split(".", 1)[0], advice


@pytest.mark.parametrize("alpha", [0.5, 1.0], ids=["power", "logarithmic"])
def test_nb11_vg_near_center(alpha):
    """NB-11. The finite log density near the VG singularity follows the Bessel formula."""
    model = VarianceGamma.from_classical(
        mu=np.zeros(2), gamma=np.zeros(2), sigma=np.eye(2), alpha=alpha, beta=1.0)
    h = 1e-18
    order = alpha - 1
    expected = (-np.log(np.pi) - special.gammaln(alpha)
                + order / 2 * np.log(h**2 / 2) + np.log(special.kv(order, np.sqrt(2) * h)))
    np.testing.assert_allclose(model.log_prob(jnp.array([h, 0.0])), expected, atol=1e-6, rtol=0)


@pytest.mark.parametrize("alpha", [
    pytest.param(0.5, id="power"),
    pytest.param(1.0, id="logarithmic"),
    pytest.param(1.5, id="finite"),
])
def test_nb11_vg_at_center(alpha):
    """NB-11. The central VG density is proportional to the inverse moment of its mixing law."""
    model = VarianceGamma.from_classical(
        mu=np.zeros(2), gamma=np.zeros(2), sigma=np.eye(2), alpha=alpha, beta=1.0)
    actual = float(model.log_prob(jnp.zeros(2)))
    if alpha <= 1:
        assert np.isposinf(actual), f"expected a VG pole, got log density {actual:g}"
    else:
        np.testing.assert_allclose(actual, -np.log(2 * np.pi * (alpha - 1)), atol=1e-6, rtol=0)


def test_vg_curvature_at_finite_center():
    model = VarianceGamma.from_classical(
        mu=np.zeros(2), gamma=np.zeros(2), sigma=np.eye(2), alpha=4.0, beta=1.0)
    np.testing.assert_allclose(jax.hessian(model.log_prob)(jnp.zeros(2)), -np.eye(2) / 2,
                               rtol=0, atol=1e-12)
