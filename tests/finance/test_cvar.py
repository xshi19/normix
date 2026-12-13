"""
Tests for `NormalMixture.project` and `normix.finance.risk`.

Cover the Phase D contract:

- ``NormalMixture.project`` matches the analytic
  projection of a normal mixture onto a weight vector.
- CMC VaR inversion satisfies :math:`\\hat F(-\\mathrm{VaR}; Y) = \\alpha`.
- Analytic ``CVaR.value`` matches a large-N direct-sample Monte Carlo
  estimate within Monte Carlo error.
- Analytic gradients and Hessian in :math:`(\\tilde\\mu, \\tilde\\gamma,
  \\tilde\\sigma)` match finite differences of the analytic value under
  common random numbers.
- The portfolio chain rule reproduces directional derivatives of the
  analytic value along an arbitrary direction.
- :class:`~normix.finance.functional.WeightFunctional` matches ``CVaR`` ``*_w`` methods.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import norm, t

from normix.distributions.normal_inverse_gaussian import NormalInverseGaussian
from normix import StudentT, UnivariateStudentT, UnivariateVarianceGamma
from normix.finance import CVaR, MeanRiskProblem, TransactionCostProblem, WeightFunctional
from normix.finance._mc import (
    bracket_cmc_raw, cdf_cmc, cdf_cmc_raw, quantile_cmc, quantile_cmc_raw,
)

@pytest.mark.contract
def test_student_t_portfolio_risk():
    model = StudentT.from_classical(mu=jnp.zeros(2), sigma=[[1., .4], [.4, 2.]], nu=5.)
    w = jnp.array([.75, .25])
    risk = CVaR(.05)
    projected = model.project(w)
    assert isinstance(projected, UnivariateStudentT)
    np.testing.assert_allclose(projected.sigma(), [[.8375]], rtol=1e-14)
    np.testing.assert_allclose(risk.var(projected), 1.844072045, rtol=0., atol=5e-10)
    value = risk.value(projected)
    np.testing.assert_allclose(value, 2.644902259, rtol=0., atol=5e-10)
    np.testing.assert_allclose(risk.gradient_scalar(projected), [-1., value / np.sqrt(.8375)],
                               rtol=1e-12)
    np.testing.assert_array_equal(risk.hessian_scalar(projected), np.zeros((2, 2)))
    reference = risk.value_grad_hess_w(model.to_normal_inverse_gamma(), w)
    for actual, expected in zip(risk.value_grad_hess_w(model, w), reference, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-11)
    assert np.isposinf(risk.step_resolution(projected))


def test_student_t_jit_with_dynamic_model():
    model = StudentT.from_classical(mu=[.1, .2], sigma=jnp.eye(2), nu=4.)
    risk, w = CVaR(.05), jnp.array([.6, .8])

    def loss(model, w):
        return risk.value(model.project(w))

    value, gradient = jax.jit(jax.value_and_grad(loss, argnums=1))(model, w)
    np.testing.assert_allclose(value, loss(model, w), rtol=1e-12)
    np.testing.assert_allclose(gradient, risk.gradient_w(model, w), rtol=1e-12)


@pytest.mark.contract
@pytest.mark.parametrize("nu,alpha", [(1.1, .05), (5., .05), (12., .8)])
def test_student_t_weight_derivatives(nu, alpha):
    mu = np.array([.3, -.2])
    sigma = np.array([[1., .4], [.4, 2.]])
    model = StudentT.from_classical(mu=mu, sigma=sigma, nu=nu)
    w = jnp.array([.75, .25])
    risk = CVaR(alpha)
    q = t.ppf(alpha, nu)
    c = (nu + q**2) * t.pdf(q, nu) / ((nu - 1) * alpha)
    scale = np.sqrt(w @ sigma @ w)
    direction = sigma @ w / scale
    expected = (-mu @ w + c * scale, -mu + c * direction,
                c / scale * (sigma - np.outer(direction, direction)))

    def loss(weights):
        return risk.value(model.project(weights))

    actual = risk.value_grad_hess_w(model, w)
    separate = risk.value_w(model, w), risk.gradient_w(model, w), risk.hessian_w(model, w)
    autodiff = (*jax.jit(jax.value_and_grad(loss))(w), jax.jit(jax.hessian(loss))(w))
    for outputs in (actual, separate, autodiff):
        for a, b in zip(outputs, expected, strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12)
    for step in (1e-4, 1e-5):
        shifts = step * jnp.eye(2)
        fd = (jax.vmap(loss)(w + shifts) - jax.vmap(loss)(w - shifts)) / (2 * step)
        np.testing.assert_allclose(actual[1], fd, rtol=2e-8)


@pytest.mark.parametrize("nu", [.5, 1.])
def test_student_t_divergent_shortfall(nu):
    model = StudentT.from_classical(mu=jnp.zeros(2), sigma=jnp.eye(2), nu=nu)
    risk, w = CVaR(.05), jnp.array([-1., 0.])
    assert np.isposinf(risk.value(model.project(w)))
    value, grad, hess = risk.value_grad_hess_w(model, w)
    assert np.isposinf(value)
    np.testing.assert_array_equal(grad, [-np.inf, 0.])
    np.testing.assert_array_equal(hess, [[0., 0.], [0., np.inf]])


def test_student_t_explicit_scenarios():
    model = StudentT.from_classical(mu=[.1, .2], sigma=jnp.eye(2), nu=1.)
    w, scenarios = jnp.array([.6, .8]), jnp.array([4.])
    risk, projected = CVaR(.05), model.project(w)
    q = norm.ppf(.05)
    expected = -w @ model.mu + 2 * norm.pdf(q) / .05
    np.testing.assert_allclose(risk.value(projected, scenarios), expected, rtol=1e-12)
    np.testing.assert_allclose(risk.value_reduced(w @ model.mu, 0., 1., scenarios), expected, rtol=1e-12)
    np.testing.assert_allclose(cdf_cmc(projected, w @ model.mu + 2 * q, scenarios), .05, rtol=1e-12)
    reference = risk.value_grad_hess_w(model.to_normal_inverse_gamma(), w, scenarios)
    actual = risk.value_grad_hess_w(model, w, scenarios)
    for a, b in zip(actual, reference, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-12)


def test_student_t_optimization_without_mixing_mean():
    model = StudentT.from_classical(mu=[.1, .3], sigma=jnp.eye(2), nu=1.5)
    risk = CVaR(.05)
    w = jnp.array([.75, .25])
    value, grad, hess = risk.value_grad_hess_w(model, w)
    functional = WeightFunctional(risk, model)
    np.testing.assert_allclose(functional(w), value, rtol=1e-12)
    np.testing.assert_allclose(functional.grad(w), grad, rtol=1e-12)
    np.testing.assert_allclose(functional.hess(w), hess, rtol=1e-12)
    problem = MeanRiskProblem(model, risk)
    np.testing.assert_allclose(problem.risk_at(.15, 0.), value, rtol=1e-12)
    surface = problem.efficient_surface(jnp.array([.15]), jnp.array([0.]))
    np.testing.assert_allclose(surface.risk, [[value]], rtol=1e-12)
    np.testing.assert_allclose(surface.expected_return, [[.15]], rtol=1e-12)
    frontier = problem.efficient_frontier(jnp.array([.15]), gamma_bounds=(-1., 1.))
    np.testing.assert_allclose(frontier.weights, [w], atol=1e-12)
    np.testing.assert_allclose(frontier.risk, [value], rtol=1e-12)
    tc = TransactionCostProblem(model, risk, c1=1., c2=.05)
    np.testing.assert_allclose(tc.approximate(w).value, value, rtol=1e-12)
    with pytest.raises(ValueError, match="nu"):
        MeanRiskProblem(model.replace(nu=1.), risk).efficient_frontier(
            jnp.array([.15]), gamma_bounds=(-1., 1.))


def _model():
    mu = jnp.array([0.001, 0.0005, 0.0002])
    gamma = jnp.array([0.0008, 0.0003, 0.0001])
    sigma = jnp.array(
        [[4e-4, 5e-5, 2e-5],
         [5e-5, 3e-4, 3e-5],
         [2e-5, 3e-5, 2e-4]]
    )
    return NormalInverseGaussian.from_classical(
        mu=mu, gamma=gamma, sigma=sigma, mu_ig=1.0, lam=1.5,
    )

def _perturb(proj, idx, eps):
    mu = proj._mu_scalar
    gamma = proj._gamma_scalar
    sigma = proj._sigma_scalar
    if idx == 0:
        return proj.replace(mu=jnp.array([mu + eps]))
    if idx == 1:
        return proj.replace(gamma=jnp.array([gamma + eps]))
    return proj.replace(L_Sigma=jnp.array([[sigma + eps]]))

def test_projection_matches_analytic():
    model = _model()
    w = jnp.array([0.4, 0.3, 0.3])
    proj = model.project(w)

    j = model._joint
    np.testing.assert_allclose(proj._mu_scalar, jnp.dot(w, j.mu), rtol=1e-12)
    np.testing.assert_allclose(proj._gamma_scalar, jnp.dot(w, j.gamma), rtol=1e-12)
    np.testing.assert_allclose(
        proj._sigma_scalar, jnp.sqrt(w @ j.sigma() @ w), rtol=1e-12,
    )

    np.testing.assert_allclose(
        proj.mean(),
        proj._mu_scalar + proj._gamma_scalar * proj.subordinator().mean(),
        rtol=1e-12,
    )

def test_var_inversion():
    model = _model()
    proj = model.project(jnp.array([0.4, 0.3, 0.3]))
    cvar = CVaR(0.05)
    Y = proj.subordinator().rvs(20_000, seed=0)

    v = cvar._var_cmc(proj, Y)
    F_at_neg_v = cdf_cmc(proj, -v, Y)
    np.testing.assert_allclose(float(F_at_neg_v), 0.05, atol=1e-8)

@pytest.mark.contract
@pytest.mark.parametrize("q", [1e-6, 0.999])
def test_quantile_cmc_brackets_extreme_Y(q):
    """B7: CMC root must be bracketed even when Y is atypical vs PINV."""
    uv = UnivariateVarianceGamma.from_classical(
        mu=0.0, gamma=0.0, sigma=1.0, alpha=2.0, beta=1.0,
    )
    # Extreme draws make ±5σ around the PINV seed miss the CMC root.
    Y = jnp.array([1e-6, 1e-6, 100.0])
    x = float(quantile_cmc(uv, q, Y))
    F = float(cdf_cmc_raw(
        x, uv._mu_scalar, uv._gamma_scalar, uv._sigma_scalar, Y))
    np.testing.assert_allclose(F, q, atol=1e-8)
    # Not stuck at a ±5σ endpoint of the old fixed bracket
    x_seed = float(uv.ppf(q))
    old_half = 5.0 * float(uv.std())
    assert abs(x - (x_seed - old_half)) > 1e-6
    assert abs(x - (x_seed + old_half)) > 1e-6

_REVIEW_Y = jnp.concatenate([jnp.ones(999), jnp.array([1.0e6])])


@pytest.mark.contract
def test_value_reduced_root_far_in_the_tail():
    r"""The CMC root can lie far outside :math:`E[X] \pm k\,\mathrm{std}[X]`.

    One draw :math:`Y=10^6` among 999 draws :math:`Y=1`, with
    :math:`\alpha=10^{-4} < 1/1000`. The root is about 32 mixture standard
    deviations below the mean. A ±20 bracket returned ``1e7``.
    """
    alpha, mu, gamma, sigma = 1e-4, 0.0, -1.0, 0.01
    value = float(CVaR(alpha).value_reduced(
        jnp.asarray(mu), jnp.asarray(gamma), jnp.asarray(sigma), _REVIEW_Y))
    np.testing.assert_allclose(value, 1000017.5498134409, rtol=1e-10)


@pytest.mark.contract
@pytest.mark.parametrize("q", [1e-6, 1e-4, 0.05, 0.5, 0.999])
def test_bracket_cmc_raw_contains_the_root(q):
    r""":math:`\hat F(\min_i q_i) \le q \le \hat F(\max_i q_i)` on heavy and light draws."""
    Y = jnp.concatenate([
        UnivariateVarianceGamma.from_classical(
            mu=0.0, gamma=0.0, sigma=1.0, alpha=0.5, beta=1.0,
        ).subordinator().rvs(2_000, seed=4),
        _REVIEW_Y,
    ])
    for mu, gamma, sigma in [(0.0, -1.0, 0.01), (1e-3, 2e-3, 1e-2), (0.0, 0.0, 1.0)]:
        lo, hi = bracket_cmc_raw(q, mu, gamma, sigma, Y)
        F_lo = float(cdf_cmc_raw(lo, mu, gamma, sigma, Y))
        F_hi = float(cdf_cmc_raw(hi, mu, gamma, sigma, Y))
        assert F_lo <= q * (1.0 + 1e-12)
        assert F_hi >= q * (1.0 - 1e-12)
        x = quantile_cmc_raw(q, mu, gamma, sigma, Y, lo, hi)
        assert float(lo) <= float(x) <= float(hi)


@pytest.mark.contract
def test_quantile_cmc_root_far_in_the_tail():
    r"""``CVaR.value`` and ``value_reduced`` share the component bracket.

    Same draws as :func:`test_value_reduced_root_far_in_the_tail`. A bracket
    seeded at the PINV quantile and doubled 8 times stopped near
    :math:`-2.6\times 10^5`; the root is near :math:`-10^6`.
    """
    alpha = 1e-4
    uv = UnivariateVarianceGamma.from_classical(
        mu=0.0, gamma=-1.0, sigma=0.01 ** 2, alpha=1.0, beta=1.0,
    )
    x = quantile_cmc(uv, alpha, _REVIEW_Y)
    F = float(cdf_cmc(uv, x, _REVIEW_Y))
    np.testing.assert_allclose(F, alpha, rtol=1e-8)
    cvar = CVaR(alpha)
    np.testing.assert_allclose(
        float(cvar.value(uv, _REVIEW_Y)), 1000017.5498134409, rtol=1e-10)
    np.testing.assert_allclose(
        float(cvar.value(uv, _REVIEW_Y)),
        float(cvar.value_reduced(
            uv._mu_scalar, uv._gamma_scalar, uv._sigma_scalar, _REVIEW_Y)),
        rtol=1e-12)


def test_value_reduced_raises_on_non_finite_result():
    with pytest.raises(Exception, match="non-finite"):
        CVaR(0.05).value_reduced(
            jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(jnp.nan), jnp.ones(10))


def test_var_ppf_deterministic():
    model = _model()
    proj = model.project(jnp.array([0.4, 0.3, 0.3]))
    cvar = CVaR(0.05)
    v = cvar.var(proj)
    np.testing.assert_allclose(v, -proj.ppf(0.05), rtol=1e-10)

@pytest.mark.slow
def test_cvar_value_vs_direct_mc():
    model = _model()
    w = jnp.array([0.4, 0.3, 0.3])
    proj = model.project(w)
    cvar = CVaR(0.05)

    Y = proj.subordinator().rvs(20_000, seed=0)
    analytic = float(cvar.value(proj, Y))

    n_sim = 400_000
    X = proj.rvs(n_sim, seed=123)
    Xs = jnp.sort(X)
    k = int(0.05 * n_sim)
    simulated = float(-jnp.mean(Xs[:k]))

    se = float(jnp.std(Xs[:k]) / jnp.sqrt(k))
    assert abs(analytic - simulated) < 5.0 * se, (
        f"analytic={analytic}, simulated={simulated}, se={se}"
    )

def test_gradient_scalar_vs_fd():
    model = _model()
    proj = model.project(jnp.array([0.4, 0.3, 0.3]))
    cvar = CVaR(0.05)
    Y = proj.subordinator().rvs(20_000, seed=0)
    g = cvar.gradient_scalar(proj, Y)

    eps = jnp.array([1e-5, 1e-5, 1e-6])
    g_fd = jnp.array([
        float((cvar.value(_perturb(proj, i, eps[i]), Y)
               - cvar.value(_perturb(proj, i, -eps[i]), Y))
              / (2 * eps[i]))
        for i in range(3)
    ])
    np.testing.assert_allclose(np.asarray(g), np.asarray(g_fd), rtol=1e-3, atol=1e-5)

def test_hessian_scalar_vs_fd():
    model = _model()
    proj = model.project(jnp.array([0.4, 0.3, 0.3]))
    cvar = CVaR(0.05)
    Y = proj.subordinator().rvs(20_000, seed=0)
    H = cvar.hessian_scalar(proj, Y)

    np.testing.assert_array_equal(np.asarray(H[0, :]), np.zeros(3))
    np.testing.assert_array_equal(np.asarray(H[:, 0]), np.zeros(3))

    for idx, eps in [(1, 1e-4), (2, 1e-5)]:
        col_fd = (cvar.gradient_scalar(_perturb(proj, idx, eps), Y)
                  - cvar.gradient_scalar(_perturb(proj, idx, -eps), Y)) / (2 * eps)
        np.testing.assert_allclose(
            np.asarray(H[:, idx]), np.asarray(col_fd),
            rtol=2e-3, atol=1e-4,
        )

def test_gradient_w_directional_vs_fd():
    model = _model()
    w0 = jnp.array([0.4, 0.3, 0.3])
    cvar = CVaR(0.05)
    proj = model.project(w0)
    Y = proj.subordinator().rvs(20_000, seed=0)

    gw = cvar.gradient_w(model, w0, Y)
    d = jnp.array([1.0, -0.5, -0.5])

    h = 1e-5
    fd = (cvar.value_w(model, w0 + h * d, Y) - cvar.value_w(model, w0 - h * d, Y)) / (2 * h)
    np.testing.assert_allclose(float(jnp.dot(gw, d)), float(fd), rtol=1e-3, atol=1e-6)

def test_hessian_w_directional_vs_fd():
    model = _model()
    w0 = jnp.array([0.4, 0.3, 0.3])
    cvar = CVaR(0.05)
    proj = model.project(w0)
    Y = proj.subordinator().rvs(20_000, seed=0)

    H = cvar.hessian_w(model, w0, Y)
    d = jnp.array([1.0, -0.5, -0.5])
    dHd = float(d @ H @ d)

    h = 1e-3
    v_plus = float(cvar.value_w(model, w0 + h * d, Y))
    v_mid = float(cvar.value_w(model, w0, Y))
    v_minus = float(cvar.value_w(model, w0 - h * d, Y))
    dHd_fd = (v_plus - 2 * v_mid + v_minus) / h ** 2

    np.testing.assert_allclose(dHd, dHd_fd, rtol=5e-3, atol=1e-5)

def test_weight_functional_matches_cvar_w():
    model = _model()
    w0 = jnp.array([0.4, 0.3, 0.3])
    cvar = CVaR(0.05)
    Y = model.project(w0).subordinator().rvs(20_000, seed=0)
    wf = WeightFunctional(cvar, model, Y)

    np.testing.assert_allclose(float(wf(w0)), float(cvar.value_w(model, w0, Y)), rtol=1e-12)
    np.testing.assert_allclose(
        np.asarray(wf.grad(w0)), np.asarray(cvar.gradient_w(model, w0, Y)), rtol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(wf.hess(w0)), np.asarray(cvar.hessian_w(model, w0, Y)), rtol=1e-12,
    )


def test_value_grad_hess_w_matches_unfused():
    """E2: fused path equals separate value_w / gradient_w / hessian_w."""
    model = _model()
    w0 = jnp.array([0.4, 0.3, 0.3])
    cvar = CVaR(0.05)
    Y = model.project(w0).subordinator().rvs(8_000, seed=1)

    value, grad, hess = cvar.value_grad_hess_w(model, w0, Y)
    np.testing.assert_allclose(
        float(value), float(cvar.value_w(model, w0, Y)), rtol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(grad), np.asarray(cvar.gradient_w(model, w0, Y)), rtol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(hess), np.asarray(cvar.hessian_w(model, w0, Y)), rtol=1e-12,
    )
