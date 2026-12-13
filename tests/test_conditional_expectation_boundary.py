"""Conditional moments and EM on the gamma and inverse-gamma GIG boundaries."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import special

from normix import GIG, FactorNormalInverseGamma, StudentT, VarianceGamma
from normix.fitting.eta import affine_combine
from normix.utils.bessel import log_kv
from normix.utils.constants import B_POST_FLOOR, SIGMA_REG

pytestmark = pytest.mark.contract


def _student(nu):
    return StudentT.from_classical(mu=jnp.zeros(1), sigma=jnp.eye(1), nu=nu)


@pytest.mark.parametrize("nu", [0.4, 1., 1.01, 5.])
def test_inverse_gamma_posterior(nu):
    student = _student(nu)
    X = jnp.array([[0.], [-1.], [2.]]) if nu > 1 else jnp.zeros((1, 1))
    shape = (nu + 1) / 2
    rate = (nu + np.square(X[:, 0])) / 2
    mean = rate / (shape - 1) if shape > 1 else np.full_like(rate, np.inf)
    expected = dict(E_inv_Y=shape / rate, E_log_Y=np.log(rate) - special.digamma(shape),
                    E_Y=mean)
    for model in (student.to_normal_inverse_gamma(), student.to_generalized_hyperbolic()):
        conditional = jax.vmap(model.joint.conditional_expectations)(X)
        for key, values in expected.items():
            np.testing.assert_allclose(conditional[key], values, rtol=1e-13, atol=1e-14)
        for backend in ("jax", "cpu"):
            result = model.e_step(X, backend=backend)
            for key, values in expected.items():
                np.testing.assert_allclose(getattr(result.eta, key), values.mean(),
                                           rtol=1e-13, atol=1e-14)
            np.testing.assert_allclose(result.log_lik, student.marginal_log_likelihood(X),
                                       rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize("backend", ["jax", "cpu"])
def test_gig_boundary_batch(backend):
    p = np.array([0.4, 1., 1.01, 3., -1., -2., 0.5])
    a = np.array([2., 4., 3., 0.5, 0., 0., 1.])
    b = np.array([0., 0., 0., 0., 1., 6., 1e-12])
    batch = GIG.expectation_params_batch(p, a, b, backend=backend)
    np.testing.assert_allclose(batch[:4, 0], special.digamma(p[:4]) - np.log(a[:4] / 2),
                               rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(batch[:4, 1], [np.inf, np.inf, 150., 0.125], rtol=1e-13)
    np.testing.assert_allclose(batch[:4, 2], 2 * p[:4] / a[:4], rtol=1e-13)
    np.testing.assert_allclose(batch[4:, 1:], [[2., np.inf], [2 / 3, 3.], [1e6, 1.000001]],
                               rtol=1e-12)
    for i in range(6):
        eta = GIG(p[i], a[i], b[i]).expectation_params(backend=backend)
        np.testing.assert_allclose(eta, batch[i], rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize("a", [1e-40, 1e-300])
def test_gig_tiny_positive_rate(a):
    gig = GIG(-0.5, a, 2.)
    z = np.sqrt(2 * a)
    mean = np.sqrt(2 / a)
    np.testing.assert_allclose(gig.mean(), mean, rtol=1e-12)
    for backend in ("jax", "cpu"):
        np.testing.assert_allclose(log_kv(-0.5, z, backend=backend),
                                   0.5 * np.log(np.pi / (2 * z)) - z, rtol=1e-12)
        eta = gig.expectation_params(backend=backend)
        assert np.isfinite(eta).all()
        np.testing.assert_allclose(eta[2], mean, rtol=1e-12)


def test_tiny_skew_inverse_gamma_posterior():
    model = _student(0.5).to_normal_inverse_gamma(gamma=jnp.array([1e-16]))
    x = jnp.zeros((1, 1))
    jax_result = model.e_step(x, backend="jax")
    cpu_result = model.e_step(x, backend="cpu")
    z = np.sqrt(0.5) * 1e-16
    expected = np.sqrt(0.5) * 1e16 * special.kv(0.25, z) / special.kv(0.75, z)
    for result in (jax_result, cpu_result):
        np.testing.assert_allclose(result.eta.E_Y, expected, rtol=1e-12)
    for lhs, rhs in zip(jax.tree.leaves(jax_result), jax.tree.leaves(cpu_result), strict=True):
        np.testing.assert_allclose(lhs, rhs, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("xp", [jnp, np])
def test_gig_off_domain(xp):
    p = np.array([0., 1., -1., 1., -1.])
    a = np.array([1., 0., 1., -1., 1.])
    b = np.array([0., 1., 0., 1., -1.])
    eta, psi = GIG._eta_psi_from_pab(p, a, b, xp)
    assert np.isposinf(eta).all()
    assert np.isposinf(psi).all()


@pytest.mark.parametrize("backend", ["jax", "cpu"])
def test_vg_at_mode_uses_positive_posterior_scale(backend):
    model = VarianceGamma.from_classical(mu=jnp.zeros(1), gamma=jnp.zeros(1),
                                         sigma=jnp.eye(1), alpha=1., beta=0.5)
    eta = model.e_step(jnp.zeros((1, 1)), backend=backend).eta
    np.testing.assert_allclose(eta.E_inv_Y, 1 / np.sqrt(B_POST_FLOOR), rtol=1e-12)


@pytest.mark.parametrize("backend", ["jax", "cpu"])
def test_symmetric_m_step_at_infinite_posterior_mean(backend):
    X = jnp.array([[-1.], [0.], [2.], [7.]])
    weights = jnp.array([1., 2., 1., 0.])
    factor = FactorNormalInverseGamma.from_classical(
        mu=jnp.zeros(1), gamma=jnp.zeros(1), F=jnp.array([[0.5]]),
        D=jnp.array([0.75]), alpha=0.5, beta=0.5)
    for model in (_student(1.).to_normal_inverse_gamma(), factor):
        result = model.e_step(X, backend=backend, sample_weight=weights)
        eta = result.eta
        assert np.isposinf(eta.E_Y)
        assert all(not np.isnan(x).any() for x in jax.tree.leaves(result))
        fitted = model.m_step(eta, backend=backend)
        assert all(np.isfinite(x).all() for x in jax.tree.leaves(fitted))
        np.testing.assert_array_equal(fitted.gamma, 0.)
        if model is factor:
            np.testing.assert_allclose(eta.E_Z_sqrtY, 0.5 * eta.E_X, rtol=1e-13)
            np.testing.assert_allclose(eta.E_ZZT, 0.75 + 0.25 * eta.E_XXT_inv_Y, rtol=1e-13)
        else:
            mu = eta.E_X_inv_Y / eta.E_inv_Y
            sigma = eta.E_XXT_inv_Y - jnp.outer(mu, eta.E_X_inv_Y)
            np.testing.assert_allclose(fitted.mu, mu, rtol=1e-13)
            np.testing.assert_allclose(fitted.sigma(), sigma + SIGMA_REG, rtol=1e-13)


def test_infinite_moment_in_affine_update_and_gh_fit():
    gh = _student(1.).to_generalized_hyperbolic()
    X = jnp.array([[0.], [-1.], [2.]])
    eta = gh.e_step(X, backend="cpu").eta
    with pytest.raises(ValueError, match="Infeasible normal M-step"):
        gh.m_step(eta)
    finite = gh.replace(gamma=jnp.ones(1)).e_step(X, backend="cpu").eta
    assert np.isfinite(finite.E_Y)
    assert affine_combine(eta, finite, 0., 1.).E_Y == finite.E_Y


@pytest.mark.parametrize("backend", ["jax", "cpu"])
def test_cauchy_fit(backend):
    X = jnp.asarray(np.random.default_rng(42).standard_cauchy((320, 1)))
    student = _student(1.)
    for model in (student, student.to_normal_inverse_gamma()):
        result = model.fit(X, e_step_backend=backend, m_step_backend=backend,
                           max_iter=3, tol=0., track_ll=True)
        assert result.n_iter == 3 and not result.diverged and not result.solver_failed
        assert np.isfinite(result.log_likelihoods).all()
        assert all(np.isfinite(x).all() for x in jax.tree.leaves(result.model))
        assert np.isfinite(result.model.marginal_log_likelihood(X))


def test_jit_posterior_gradients():
    def objective(model, x):
        moments = model.joint.conditional_expectations(x)
        mean = jnp.where(jnp.isfinite(moments["E_Y"]), moments["E_Y"], 0.)
        return moments["E_inv_Y"] + moments["E_log_Y"] + mean + moments["psi_post"]

    grad = jax.jit(jax.grad(objective, argnums=(0, 1)))
    for skew in (0., 0.7):
        model = _student(1.).to_normal_inverse_gamma(gamma=jnp.array([skew]))
        grads = grad(model, jnp.array([0.25]))
        assert all(np.isfinite(x).all() for x in jax.tree.leaves(grads))


def test_jit_gamma_boundary_gradients():
    def objective(p, a):
        eta = GIG(p, a, 0.).expectation_params()
        return eta[0] + eta[2]

    grad = jax.jit(jax.grad(objective, argnums=(0, 1)))
    np.testing.assert_allclose(grad(1., 2.), [special.polygamma(1, 1.) + 1, -1.], rtol=1e-13)
