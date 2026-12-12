"""Dense Student-t distribution and its four-block joint exponential family."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import special, stats

from normix import (
    InverseGamma, JointStudentT, StudentT, StudentTEta, affine_combine,
    kl_divergence, squared_hellinger,
)
from normix.fitting.em import _em_reference_eta
from normix.fitting.eta_rules import IdentityUpdate, Shrinkage


def _model(nu=3.0, d=2):
    mu = jnp.linspace(-0.3, 0.5, d)
    sigma = jnp.diag(jnp.linspace(0.7, 1.4, d)) + 0.3
    return StudentT.from_classical(mu=mu, sigma=sigma, nu=nu)


@pytest.mark.parametrize("d", [1, 3, 5])
@pytest.mark.parametrize("nu", [0.5, 1., 3., 30.])
def test_density_vs_scipy(d, nu):
    model = _model(nu, d)
    xs = jnp.stack([model.mu, jnp.linspace(0.7, -1.3, d), jnp.full(d, 8.)])
    ref = stats.multivariate_t(model.mu, model.sigma(), df=nu)
    log_p = jax.vmap(model.log_prob)(xs)
    assert jnp.all(jnp.isfinite(log_p))
    np.testing.assert_allclose(log_p, ref.logpdf(xs), rtol=1e-11)
    np.testing.assert_allclose(jax.vmap(model.pdf)(xs), ref.pdf(xs), rtol=1e-11)
    if d == 1:
        scalar = stats.t(nu, loc=model.mu[0], scale=model.L_Sigma[0, 0])
        np.testing.assert_allclose(log_p, scalar.logpdf(xs[:, 0]), rtol=1e-11)


def test_gaussian_limit():
    model = _model(nu=1e12)
    x = jnp.array([0.5, -0.2])
    np.testing.assert_allclose(model.log_prob(x),
                               stats.multivariate_normal.logpdf(x, model.mu, model.sigma()),
                               atol=1e-10, rtol=0)


@pytest.mark.contract
def test_pytree_jit_and_grad():
    model = _model(nu=1.)
    for obj in (model, model.joint):
        assert not hasattr(obj, "gamma")
        mu, L, nu = jax.tree.leaves(obj)
        np.testing.assert_array_equal(mu, model.mu)
        np.testing.assert_array_equal(L, model.L_Sigma)
        np.testing.assert_array_equal(nu, model.nu)

    x = jnp.array([0.4, -0.7])
    value, grad = jax.jit(jax.value_and_grad(lambda m: m.log_prob(x)))(model)
    np.testing.assert_allclose(value, model.log_prob(x), rtol=1e-12)
    z = np.linalg.solve(L, x - mu)
    q = z @ z
    a, b = nu / 2, (nu + model.d) / 2
    score = np.linalg.solve(L.T, z) * (2 * b / (nu + q))
    grad_L = np.outer(score, z) - np.diag(1 / np.diag(L))
    grad_nu = (special.digamma(b) - special.digamma(a) - model.d / nu
               - np.log1p(q / nu) + 2 * b * q / (nu * (nu + q))) / 2
    np.testing.assert_allclose(grad.mu, score, rtol=1e-11)
    np.testing.assert_allclose(grad.L_Sigma, np.tril(grad_L), rtol=1e-11)
    np.testing.assert_allclose(grad.nu, grad_nu, rtol=1e-11)


@pytest.mark.contract
@pytest.mark.parametrize("nu", [0.5, 1., 3., 30.])
def test_joint_exponential_family(nu):
    joint = _model(nu).joint
    theta = joint.natural_params()
    eta = joint.expectation_params()
    assert theta.shape == eta.shape == (2 + joint.d + joint.d**2,)
    assert jnp.all(jnp.isfinite(eta))
    np.testing.assert_allclose(eta[:2], [np.log(nu / 2) - special.digamma(nu / 2), 1.],
                               rtol=1e-11)
    np.testing.assert_allclose(jax.grad(joint._log_partition_from_theta)(theta), eta,
                               rtol=1e-10, atol=1e-12)
    for recovered in (JointStudentT.from_natural(theta), JointStudentT.from_expectation(eta)):
        np.testing.assert_allclose(recovered.mu, joint.mu, atol=1e-12)
        np.testing.assert_allclose(recovered.sigma(), joint.sigma(), atol=1e-12)
        np.testing.assert_allclose(recovered.nu, nu, rtol=1e-10)

    xy = jnp.array([0.7, -1.2, 1.3])
    expected = theta @ joint.sufficient_statistics(xy) + joint.log_base_measure(xy)
    np.testing.assert_allclose(joint.log_prob_joint(xy[:-1], xy[-1]),
                               expected - joint.log_partition(), rtol=1e-11)
    assert jnp.isneginf(joint.log_prob(xy.at[-1].set(0.)))


def test_cauchy_fisher_and_eta_backends():
    joint = _model(nu=1.).joint
    hessian = jax.hessian(joint._log_partition_from_theta)(joint.natural_params())
    for backend in ("cpu", "jax"):
        eta = joint.expectation_params(backend)
        info = joint.fisher_information(backend)
        assert jnp.all(jnp.isfinite(info))
        np.testing.assert_allclose(info, hessian, rtol=1e-10, atol=1e-12)
        recovered = JointStudentT.from_expectation(eta, backend=backend)
        np.testing.assert_allclose(recovered.nu, joint.nu, rtol=1e-11)


def test_eta_coordinates_and_centered_inversion():
    model = _model(nu=0.5)
    eta = model.compute_eta_from_model()
    assert isinstance(eta, StudentTEta)
    assert not hasattr(eta, "E_Y") and not hasattr(eta, "E_X")
    shifted = eta.rebase(jnp.array([0.25, -1.2]))
    combined = affine_combine(eta, shifted, 0.5, 0.5)
    np.testing.assert_allclose(combined.origin, shifted.origin, atol=1e-12)
    np.testing.assert_allclose(JointStudentT.from_expectation(combined).natural_params(),
                               model.joint.natural_params(), atol=1e-12)

    far = model.replace(mu=model.mu + 1e10)
    recovered = jax.jit(JointStudentT.from_expectation)(far.compute_eta_from_model())
    np.testing.assert_array_equal(recovered.mu, far.mu)
    np.testing.assert_allclose(recovered.sigma(), far.sigma(), atol=1e-12)


def test_expectation_inversion_uses_tied_mixer_score():
    eta = StudentTEta(E_log_Y=0.25, E_inv_Y=1.5, E_X_inv_Y=jnp.array([3.]),
                      E_XXT_inv_Y=jnp.array([[7.]]))
    joint = JointStudentT.from_expectation(eta)
    np.testing.assert_allclose(joint.mu, [2.], atol=1e-12)
    np.testing.assert_allclose(joint.sigma(), [[1.]], atol=1e-12)
    a = float(joint.nu / 2)
    np.testing.assert_allclose(np.log(a) - special.digamma(a), 0.75, atol=1e-12)


@pytest.mark.parametrize("nu", [1., 10.])
def test_conversions(nu):
    model = _model(nu)
    assert isinstance(model.subordinator(), InverseGamma)
    ninvg = model.to_normal_inverse_gamma()
    gh = model.to_generalized_hyperbolic()
    assert ninvg.alpha == ninvg.beta == nu / 2
    assert gh.p == -nu / 2 and gh.a == 0 and gh.b == nu
    assert model.to_generalized_hyperbolic(boundary_eps=0.01).a == 0.01
    x = jnp.array([0.1, 0.7])
    for other in (ninvg, gh):
        np.testing.assert_array_equal(other.gamma, jnp.zeros_like(x))
        np.testing.assert_allclose(other.log_prob(x), model.log_prob(x), atol=1e-10)
    np.testing.assert_array_equal(model.to_normal_inverse_gamma(gamma=x).gamma, x)


def test_shared_scale_sampling():
    model = _model(nu=10.)
    n = 12_000
    x, y = model.joint.rvs(n, seed=7)
    np.testing.assert_array_equal(x, model.rvs(n, seed=7))
    np.testing.assert_allclose(x.mean(axis=0), model.mean(), atol=0.04)
    np.testing.assert_allclose(np.cov(x.T), model.cov(), rtol=0.05, atol=0.025)
    centered = (x - model.mu) / jnp.sqrt(y[:, None])
    np.testing.assert_allclose(np.cov(centered.T), model.sigma(), atol=0.04)
    observed = jax.vmap(model.joint.sufficient_statistics)(jnp.column_stack((x, y)))
    np.testing.assert_allclose(observed.mean(axis=0), model.joint.expectation_params(), atol=0.05)
    key = jax.random.key(7)
    assert model.sample(key).shape == (model.d,)
    assert model.sample(key, (2, 3)).shape == (2, 3, model.d)


@pytest.mark.parametrize("nu", [0.5, 1., 2., 3., 4., 10.])
def test_moment_existence(nu):
    model = _model(nu)
    np.testing.assert_allclose(model.mean(), model.mu if nu > 1 else np.inf)
    np.testing.assert_allclose(model.cov(), model.sigma() * nu / (nu - 2) if nu > 2 else np.inf)
    np.testing.assert_allclose(model.skewness(), 0. if nu > 3 else np.inf)
    np.testing.assert_allclose(model.kurtosis(), 6 / (nu - 4) if nu > 4 else np.inf)


def test_joint_information_is_translation_invariant():
    model = _model(nu=1.)
    far = model.replace(mu=model.mu + 1e10)
    np.testing.assert_allclose(far.joint_entropy(), model.joint_entropy(), rtol=1e-11)
    np.testing.assert_allclose(far.joint_renyi(2.), model.joint_renyi(2.), rtol=1e-11)


def test_cauchy_information_measures():
    model = _model(nu=1., d=1)
    scale = float(model.L_Sigma[0, 0])
    h_y = stats.invgamma.entropy(a=0.5, scale=0.5)
    h_x_given_y = stats.norm.entropy(scale=scale) + 0.5 * (np.log(0.5) - special.digamma(0.5))
    np.testing.assert_allclose(model.joint_entropy(), h_y + h_x_given_y, rtol=1e-12)
    assert jnp.isposinf(model.joint.log_density_power(0.75))
    np.testing.assert_allclose(model.joint_renyi(1.), model.joint_entropy(), rtol=1e-12)
    theta = model.joint.natural_params()
    np.testing.assert_allclose(model.joint_varentropy(), theta @ model.joint.fisher_information() @ theta,
                               rtol=1e-11)


def test_replace_and_project():
    model = _model()
    updated = model.replace(nu=7., sigma=jnp.array([[1., -0.3], [-0.3, 2.]]))
    assert updated.nu == 7 and model.nu == 3
    with pytest.raises(ValueError, match="unknown parameter"):
        model.replace(gamma=jnp.ones(2))
    w = jnp.array([0.2, -0.8])
    projected = updated.project(w)
    assert type(projected) is StudentT and projected.d == 1
    ref = stats.t(df=7, loc=w @ updated.mu, scale=np.sqrt(w @ updated.sigma() @ w))
    np.testing.assert_allclose(projected.pdf(jnp.array([0.9])), ref.pdf(0.9), rtol=1e-11)


@pytest.mark.parametrize("nu", [1., 6.])
def test_joint_divergences(nu):
    model = _model(nu)
    shift = jnp.array([0.3, -0.1])
    other = model.replace(mu=model.mu + shift)
    np.testing.assert_allclose(kl_divergence(model, model), 0., atol=1e-12)
    np.testing.assert_allclose(model.kl_divergence(other),
                               0.5 * shift @ np.linalg.solve(model.sigma(), shift), rtol=1e-10)
    assert 0 < kl_divergence(model, other.replace(nu=4.)) < jnp.inf
    assert 0 < squared_hellinger(model, other) < 1
    if nu == 1:
        assert jnp.isposinf(model.kl_divergence(model.to_generalized_hyperbolic(boundary_eps=1.)))


def test_fitting_is_unavailable():
    model = _model()
    X = jnp.ones((4, model.d))
    eta = model.compute_eta_from_model()
    shrinkage = Shrinkage(IdentityUpdate(), None, tau=0.1)
    for call in [lambda: model.e_step(X), lambda: model.m_step(eta),
                 lambda: model.m_step_normal(eta), lambda: model.m_step_subordinator(eta),
                 lambda: model.fit(X), lambda: model.fit(X, eta_update=shrinkage),
                 lambda: model.joint.conditional_expectations(X[0]),
                 lambda: _em_reference_eta(model)]:
        with pytest.raises(NotImplementedError, match="StudentT"):
            call()


@pytest.mark.parametrize("y", [0.0, -1.5])
@pytest.mark.parametrize("flat", [False, True])
def test_joint_density_off_support_has_zero_gradients(y, flat):
    joint = _model().joint
    x = jnp.array([0.5, 1.0])
    y = jnp.asarray(y)

    def log_density(joint, x, y):
        if flat:
            return joint.log_prob(jnp.append(x, y))
        return joint.log_prob_joint(x, y)

    assert jnp.isneginf(log_density(joint, x, y))
    d_joint, d_x, d_y = jax.grad(log_density, argnums=(0, 1, 2))(joint, x, y)
    for g in (d_joint.mu, d_joint.L_Sigma, d_joint.nu, d_x, d_y):
        assert jnp.all(jnp.isfinite(g))
        assert jnp.all(g == 0.0)
