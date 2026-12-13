"""Dense Student-t distribution and its four-block joint exponential family."""
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import special, stats

from normix import (
    BatchEMFitter, IncrementalEMFitter, InverseGamma, JointStudentT, RobbinsMonroUpdate,
    StudentT, StudentTEta, UnivariateStudentT, affine_combine, eta0_diagonal,
    kl_divergence, squared_hellinger,
)
from normix.fitting.em import _em_reference_eta
from normix.utils.constants import SIGMA_REG
from normix.fitting.eta_rules import IdentityUpdate, Shrinkage


def _model(nu=3.0, d=2):
    mu = jnp.linspace(-0.3, 0.5, d)
    sigma = jnp.diag(jnp.linspace(0.7, 1.4, d)) + 0.3
    return StudentT.from_classical(mu=mu, sigma=sigma, nu=nu)


@pytest.mark.contract
@pytest.mark.parametrize("d", [1, 2])
def test_extreme_density_and_score(d):
    model = (UnivariateStudentT.from_classical(mu=0., sigma=1., nu=5.) if d == 1 else
             StudentT.from_classical(mu=jnp.zeros(d), sigma=jnp.eye(d), nu=5.))
    radii = np.r_[0., np.sqrt(5.), np.logspace(-3, 300, 51), 1e160]
    xs = radii if d == 1 else np.column_stack([radii, np.zeros_like(radii)])
    values, scores = jax.jit(jax.vmap(jax.value_and_grad(model.log_prob)))(xs)
    h = (5 + d) / 2
    log_norm = special.gammaln(h) - special.gammaln(2.5) - d / 2 * np.log(5 * np.pi)
    expected = log_norm - 2 * h * np.log(np.hypot(1., radii / np.sqrt(5.)))
    np.testing.assert_allclose(values, expected, rtol=1e-13, atol=1e-13)
    radius = np.hypot(np.sqrt(5.), radii)
    score = -2 * h * (radii / radius) / radius
    np.testing.assert_allclose(scores if d == 1 else scores[:, 0], score, rtol=1e-12, atol=0.)
    if d == 2:
        np.testing.assert_allclose(values[-1], -2575.100149, atol=5e-7, rtol=0.)
        np.testing.assert_array_equal(scores[:, 1], 0.)
    step = model.e_step(xs)
    np.testing.assert_allclose(step.log_lik, expected.mean(), rtol=1e-13)
    np.testing.assert_allclose(step.eta.E_XXT_inv_Y[0, 0], 2 * h * np.mean((radii / radius)**2),
                               rtol=1e-12)
    assert np.isfinite(step.eta.E_log_Y)


def test_extreme_joint_density_with_large_scale():
    joint = JointStudentT.from_classical(mu=jnp.zeros(2), sigma=jnp.eye(2), nu=5.)
    x, y = jnp.array([1e160, 0.]), 1e300
    expected = stats.invgamma.logpdf(y, a=2.5, scale=2.5) - np.log(2 * np.pi * y) - 0.5e20
    np.testing.assert_allclose(joint.log_prob(jnp.append(x, y)), expected, rtol=1e-13)
    np.testing.assert_allclose(jax.grad(joint.log_prob_joint)(x, y), -x / y, rtol=1e-13)


@pytest.mark.parametrize("x", [0., [0.], [[0., 0.]]])
def test_reject_observation_broadcast(x):
    model = StudentT.from_classical(mu=jnp.zeros(2), sigma=jnp.eye(2), nu=5.)
    with pytest.raises(ValueError, match="shape"):
        model.log_prob(x)
    with pytest.raises(ValueError, match="shape"):
        model.joint.log_prob_joint(x, 1.)
    with pytest.raises(ValueError, match="shape"):
        model.joint.conditional_expectations(x)


@pytest.mark.parametrize("params", [
    {"nu": -2.}, {"nu": np.inf}, {"nu": [5.]},
    {"mu": [0., np.nan]}, {"mu": [1.]},
    {"sigma": [[1., 2.], [-2., 1.]]}, {"sigma": np.diag([1., -1.])},
    {"sigma": np.ones((2, 2))}, {"sigma": [[1., 0.], [0., np.inf]]},
    {"sigma": np.ones(2)},
])
def test_reject_invalid_parameters(params):
    valid = dict(mu=jnp.zeros(2), sigma=jnp.eye(2), nu=5.)
    with pytest.raises(ValueError, match="mu|sigma|nu"):
        StudentT.from_classical(**(valid | params))
    with pytest.raises(ValueError, match="mu|sigma|nu"):
        StudentT.from_classical(**valid).replace(**params)


@pytest.mark.parametrize("factor", [
    np.diag([1., -1.]), np.diag([1., np.nan]), [[1., 1.], [0., 1.]], np.eye(1),
])
def test_reject_invalid_cholesky(factor):
    with pytest.raises(ValueError, match="L_Sigma"):
        JointStudentT(jnp.zeros(2), factor, 5.)
    with pytest.raises(ValueError, match="L_Sigma"):
        _model().replace(L_Sigma=factor)


def test_reject_invalid_joint_coordinates():
    joint = _model().joint
    theta = joint.natural_params()
    eta = joint.expectation_params()
    skew = jnp.array([0., 1., -1., 0.])
    with pytest.raises(ValueError, match="symmetric"):
        JointStudentT.from_natural(theta.at[-4:].add(skew))
    with pytest.raises(ValueError, match="symmetric"):
        JointStudentT.from_expectation(eta.at[-4:].add(skew))
    with pytest.raises(ValueError, match="shape and rate"):
        JointStudentT.from_natural(theta.at[1].add(1.))
    with pytest.raises(ValueError, match="shape"):
        JointStudentT.from_natural(theta[None, :])
    with pytest.raises(ValueError, match="shape"):
        JointStudentT.from_expectation(eta[None, :])


@pytest.mark.parametrize("w", [[0., 0.], [1.], [np.nan, 0.]])
def test_reject_invalid_projection(w):
    with pytest.raises(ValueError, match="weights"):
        _model().project(w)


def test_scalar_construction_and_replacement():
    model = UnivariateStudentT.from_classical(mu=0., sigma=1., nu=5.)
    updated = model.replace(mu=2., sigma=4.)
    np.testing.assert_allclose(updated.log_prob(2.), stats.t.logpdf(2., 5., loc=2., scale=2.))
    with pytest.raises(ValueError, match="sigma"):
        model.replace(sigma=0.)


def test_traced_construction_and_replacement():
    def density(mu, sigma, nu):
        model = StudentT.from_classical(mu=mu, sigma=sigma, nu=nu)
        return model.replace(nu=nu + 1, sigma=2 * sigma).log_prob(jnp.zeros(2))

    sigma = jnp.stack([jnp.eye(2), 2 * jnp.eye(2)])
    values, grads = jax.jit(jax.vmap(jax.value_and_grad(density, (0, 1, 2))))(
        jnp.zeros((2, 2)), sigma, jnp.array([2., 5.]))
    np.testing.assert_allclose(values, -np.log(np.array([4., 8.]) * np.pi), rtol=1e-13)
    assert all(np.isfinite(g).all() for g in grads)


@pytest.mark.contract
def test_traced_nu_validation():
    log_prob = jax.jit(lambda nu: _model(nu).log_prob(jnp.zeros(2)))
    assert np.isfinite(jax.grad(log_prob)(3.))
    for nu in (-1., 0., np.inf, np.nan):
        with pytest.raises(Exception, match="nu must be finite and positive"):
            log_prob(nu).block_until_ready()


@pytest.mark.contract
def test_traced_natural_parameters():
    theta = _model().joint.natural_params()
    nu = jax.jit(lambda t: JointStudentT.from_natural(t).nu)
    assert nu(theta) == 3.
    assert jax.grad(nu)(theta)[0] == -2.
    with pytest.raises(Exception, match="equal shape and rate"):
        nu(theta.at[1].add(1.)).block_until_ready()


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
    assert type(projected) is UnivariateStudentT and projected.d == 1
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


@pytest.mark.parametrize("nu", [0.5, 1., 3.])
def test_posterior_needs_no_forward_moment(nu):
    model = UnivariateStudentT.from_classical(mu=1., sigma=4., nu=nu)
    X = jnp.array([[1.], [2.], [7.]])
    post = jax.jit(jax.vmap(model.joint.conditional_expectations))(X)
    assert "E_Y" not in post
    h = (nu + 1) / 2
    b = (nu + np.array([0., .25, 9.])) / 2
    np.testing.assert_allclose(post["E_inv_Y"], h / b, rtol=1e-13)
    np.testing.assert_allclose(post["E_log_Y"], np.log(b) - special.digamma(h), atol=1e-13)
    for backend in ("jax", "cpu"):
        step = model.e_step(X, backend=backend)
        assert isinstance(step.eta, StudentTEta)
        assert all(np.isfinite(v).all() for v in jax.tree.leaves(step))
        np.testing.assert_allclose(step.eta.E_log_Y, post["E_log_Y"].mean(), atol=1e-13)
        np.testing.assert_allclose(step.log_lik, model.marginal_log_likelihood(X), atol=1e-13)


@pytest.mark.contract
def test_symmetric_m_step():
    r"""Start at zero location and skew, unit scatter and :math:`\nu=3`."""
    model = StudentT.from_classical(mu=jnp.zeros(1), sigma=jnp.eye(1), nu=3.)
    X = jnp.array([[0.], [1.], [3.]])
    eta = model.e_step(X).eta
    normal = model.m_step_normal(eta)
    np.testing.assert_allclose(normal.mu, [3/4], atol=1e-15, rtol=0)
    np.testing.assert_allclose(normal.sigma(), [[5/6]], atol=1e-15, rtol=0)
    assert normal.nu == 3
    skewed = model.to_normal_inverse_gamma()
    full = skewed.e_step(X).eta
    np.testing.assert_allclose(full.E_Y, np.mean([3/2, 2., 6.]), rtol=1e-12)
    unrestricted = skewed.m_step_normal(full).replace(gamma=jnp.zeros(1))
    np.testing.assert_allclose(unrestricted.mu, [3/7], atol=1e-12)
    np.testing.assert_allclose(unrestricted.sigma(), [[2/3 + SIGMA_REG]], atol=1e-12)
    reciprocal_means = eqx.tree_at(lambda e: e.E_Y, full, jnp.mean(jnp.array([3/4, 1., 3.])))
    cleared = skewed.m_step_normal(reciprocal_means).replace(gamma=jnp.zeros(1))
    np.testing.assert_allclose(cleared.mu, [-15/22], rtol=1e-12)
    np.testing.assert_allclose(cleared.sigma(), [[1/11 + SIGMA_REG]], rtol=1e-11)
    updated = model.m_step(eta)
    np.testing.assert_array_equal(updated.mu, normal.mu)
    a = float(updated.nu / 2)
    u = np.array([4/3, 1., 1/3])
    target = np.log(2.) - special.digamma(2.) + np.mean(u - 1 - np.log(u))
    np.testing.assert_allclose(np.log(a) - special.digamma(a), target, rtol=1e-12)


@pytest.mark.parametrize("nu,d", [(2., 1), (3., 3), (5., 5), (50., 5)])
def test_ecm_recovery_and_likelihood(nu, d):
    model = _model(nu, d)
    rng = np.random.default_rng(151)
    n = 2048
    z = rng.multivariate_normal(np.zeros(d), model.sigma(), size=n)
    X = model.mu + z / np.sqrt(rng.chisquare(nu, (n, 1)) / nu)
    start = StudentT.default_init(X)
    result = start.fit(X, max_iter=400, tol=1e-8, track_ll=True)
    assert result.converged and not result.diverged and not result.solver_failed
    fitted = result.model
    history = np.append(result.log_likelihoods, fitted.marginal_log_likelihood(X))
    np.testing.assert_allclose(history[0], start.marginal_log_likelihood(X), atol=1e-12)
    assert np.all(np.diff(history) >= -1e-12)
    np.testing.assert_allclose(fitted.mu, model.mu, atol=0.1)
    np.testing.assert_allclose(fitted.sigma(), model.sigma(), atol=0.15)
    np.testing.assert_allclose(fitted.nu, nu, rtol=0.35 if nu == 50 else 0.15)


def test_weighted_ecm_matches_repeated_rows_and_rescaling():
    X = np.random.default_rng(3).normal(size=(16, 2))
    weights = np.array([0, 1, 2, 3] * 4)

    def fit(x, w=None):
        start = StudentT.default_init(x, sample_weight=w)
        return start.fit(x, sample_weight=w, max_iter=6, tol=0., track_ll=True)

    repeated = fit(np.repeat(X, weights, axis=0))
    for w in (weights, weights * 1e300):
        actual = fit(X, w)
        np.testing.assert_allclose(actual.log_likelihoods, repeated.log_likelihoods, atol=2e-12)
        for a, b in zip(jax.tree.leaves(actual.model), jax.tree.leaves(repeated.model), strict=True):
            np.testing.assert_allclose(a, b, atol=1e-11, rtol=1e-11)


def test_weighted_posterior_inversion():
    model = _model(d=3)
    X = np.random.default_rng(24).normal(size=(24, 3))
    eta = model.e_step(X, sample_weight=np.arange(len(X))).eta
    recovered = StudentT.from_expectation(eta)
    updated = model.m_step(eta)
    np.testing.assert_allclose(recovered.sigma(), updated.sigma(), atol=1e-13)
    np.testing.assert_allclose(recovered.nu, updated.nu, rtol=1e-11)


def test_translated_ecm():
    model = _model()
    X = jnp.asarray(np.random.default_rng(24).normal(size=(32, 2)))
    shift = jnp.array([-1e6, 1e6])
    far = model.replace(mu=model.mu + shift)
    for fit in (lambda m, x: m.m_step(m.e_step(x).eta),
                lambda m, x: m.fit(x, max_iter=5).model):
        near_fit, far_fit = fit(model, X), fit(far, X + shift)
        np.testing.assert_allclose(near_fit.mu, far_fit.mu - shift, rtol=0, atol=2e-10)
        np.testing.assert_allclose(near_fit.sigma(), far_fit.sigma(), rtol=0, atol=2e-10)
        np.testing.assert_allclose(near_fit.nu, far_fit.nu, rtol=1e-9)


def test_model_targets_and_shrinkage():
    model = _model(nu=0.5)
    prior = _em_reference_eta(model)
    assert isinstance(prior, StudentTEta)
    np.testing.assert_allclose(prior.E_inv_Y, 1.)
    np.testing.assert_allclose(prior.E_log_Y, np.log(.25) - special.digamma(.25), rtol=1e-13)
    np.testing.assert_allclose(prior.E_X_inv_Y, model.mu)
    np.testing.assert_allclose(prior.E_XXT_inv_Y, model.sigma() + jnp.outer(model.mu, model.mu))
    target = eta0_diagonal(model, jnp.array([1., 2.]))
    recovered = StudentT.from_expectation(target)
    np.testing.assert_allclose(recovered.sigma(), np.diag([1., 2.]), atol=1e-12)
    np.testing.assert_allclose(recovered.nu, model.nu, rtol=1e-11)
    bad = StudentTEta(1., 2., jnp.ones(2), jnp.eye(2))
    with pytest.raises(ValueError, match="same tau"):
        Shrinkage(IdentityUpdate(), tau=bad)
    X = np.random.default_rng(89).normal(size=(32, 2))
    for rule in (Shrinkage(IdentityUpdate(), tau=0.3), Shrinkage(IdentityUpdate(), prior, 0.3)):
        result = model.fit(X, nu_bounds=(0.25, 20.), eta_update=rule, max_iter=3, track_ll=True)
        assert not result.solver_failed and not result.diverged
        assert np.all(np.diff(result.log_likelihoods) >= 0)
        joint = model.joint
        penalty = joint.natural_params() @ joint.expectation_params() - joint.log_partition()
        np.testing.assert_allclose(result.log_likelihoods[0],
                                   model.marginal_log_likelihood(X) + 0.3 * penalty, atol=1e-12)


def test_mcecm_refreshes_the_same_prior_for_nu():
    model = _model(nu=3.)
    X = np.random.default_rng(48).normal(size=(24, 2))
    prior = _model(nu=12.).compute_eta_from_model()
    rule = Shrinkage(IdentityUpdate(), prior, tau=1.)
    result = model.fit(X, eta_update=rule, algorithm="mcecm", max_iter=1)
    normal = model.m_step_normal(affine_combine(prior, model.e_step(X).eta, 0.5, 0.5))
    expected = normal.m_step_subordinator(affine_combine(prior, normal.e_step(X).eta, 0.5, 0.5))
    np.testing.assert_allclose(result.model.nu, expected.nu, rtol=1e-11)


def test_mcecm_per_field_prior_reaches_nu():
    model = _model(nu=3.)
    X = np.random.default_rng(48).normal(size=(24, 2))
    X -= X.mean(axis=0)
    prior = _model(nu=12.).compute_eta_from_model()
    tau = StudentTEta(1., 1., jnp.zeros(2), jnp.zeros((2, 2)))
    rule = Shrinkage(IdentityUpdate(), prior, tau)
    result = model.fit(X, eta_update=rule, algorithm="mcecm", max_iter=1)
    a = StudentTEta(.5, .5, jnp.zeros(2), jnp.zeros((2, 2)))
    b = StudentTEta(.5, .5, jnp.ones(2), jnp.ones((2, 2)))
    shrunk = lambda eta: affine_combine(prior, eta, a, b)
    normal = model.m_step_normal(shrunk(model.e_step(X).eta))
    refreshed = normal.e_step(X).eta
    expected = normal.m_step_subordinator(shrunk(refreshed))
    np.testing.assert_allclose(result.model.mu, expected.mu, rtol=1e-11)
    np.testing.assert_allclose(result.model.nu, expected.nu, rtol=1e-11)
    assert abs(float(normal.m_step_subordinator(refreshed).nu - expected.nu)) > 1e-3


@pytest.mark.parametrize("inner,estimate", [(1, True), (2, False)])
def test_incremental_shrinkage(inner, estimate):
    model = _model(nu=0.5)
    X = np.random.default_rng(34).normal(size=(28, 2))
    results = []
    for backend in ("jax", "cpu"):
        fitter = IncrementalEMFitter(
            eta_update=Shrinkage(RobbinsMonroUpdate(2.), tau=0.15),
            max_steps=3, batch_size=10, inner_iter=inner,
            e_step_backend=backend, m_step_backend=backend,
            m_step_kwargs={"fit_nu": estimate},
        )
        result = fitter.fit(model, X, key=jax.random.key(7))
        assert result.n_iter == 3 and np.isfinite(result.param_changes).all()
        assert result.model.nu >= 1. if estimate else result.model.nu == 0.5
        results.append(result.model)
    for a, b in zip(*map(jax.tree.leaves, results), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-12)


@pytest.mark.filterwarnings("error::UserWarning")
def test_support_diagnostics():
    X = jnp.array([[0.], [0.], [1.], [2.], [3.]])
    weights = jnp.array([2., 2., 1., 1., 1.])
    model = _model(nu=3., d=1)
    with pytest.warns(UserWarning, match="rho=.*unbounded"):
        model.fit(X, sample_weight=weights, max_iter=1)
    model.fit(X, sample_weight=weights, fit_nu=False, max_iter=1)
    model.fit(X, sample_weight=weights, nu_bounds=(2., 10.), max_iter=1)
    model.fit(X[:4], max_iter=1)
    with pytest.warns(UserWarning, match="rho="):
        model.replace(nu=0.5).fit(X, fit_nu=False, max_iter=1)
    with pytest.warns(UserWarning, match=r"n=2\b.*d=2\b"):
        _model().fit(jnp.eye(2), fit_nu=False, max_iter=1)
    model.fit(X, sample_weight=weights, max_iter=1, eta_update=Shrinkage(IdentityUpdate()))


def test_nu_score_extremes_and_implicit_derivative():
    model = UnivariateStudentT.from_classical(mu=0., sigma=1., nu=1e12)
    eta = model.e_step(jnp.array([-1., 1.])).eta
    assert eta.E_inv_Y == 1.
    np.testing.assert_allclose(eta.E_log_Y, 1 / (1e12 + 1), rtol=1e-12)
    free = model.m_step_subordinator(eta, nu_bounds=(1., 2e12))
    np.testing.assert_allclose(free.nu, 1e12 + 1, rtol=2e-12)
    small = model.replace(nu=1e-12)
    np.testing.assert_allclose(small.e_step(jnp.zeros(2)).eta.E_log_Y,
                               np.log(5e-13) - special.digamma((1 + 1e-12) / 2), rtol=1e-12)

    def solve(target):
        stats = eqx.tree_at(lambda e: e.E_log_Y, eta, target)
        return model.m_step_subordinator(stats).nu

    t = 3.5
    nu, grad = jax.jit(jax.value_and_grad(solve))(np.log(t) - special.digamma(t))
    np.testing.assert_allclose(nu, 2*t, rtol=1e-11)
    np.testing.assert_allclose(grad, 2 / (1/t - special.polygamma(1, t)), rtol=1e-10)
    assert solve(0.) == 200.
    assert jax.grad(solve)(0.) == 0.


def test_weighted_jit_with_masked_outlier():
    model = _model(nu=1.)
    X = jnp.array([[1., 0.], [0., -1.], [-2., 0.], [1e200, -1e200]])
    weights = jnp.array([1., 1., 1., 0.])

    def update(x, w):
        step = model.e_step(x, sample_weight=w)
        return model.m_step(step.eta), step.log_lik

    actual = jax.jit(update)(X, weights)
    expected = update(X[:-1], None)
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(a, b, atol=2e-12)


@pytest.mark.parametrize("options,field", [
    ({"fit_nu": False, "m_step_kwargs": {"fit_nu": True}}, "fit_nu"),
    ({"m_step_kwargs": {"nu_bounds": (2., 4.)}}, "nu_bounds"),
    ({"m_step_kwargs": {"method": "newton"}}, "method"),
    ({"m_step_kwargs": {"backend": "cpu"}}, "backend"),
    ({"m_step_kwargs": {"typo": 1}}, "typo"),
    ({"regularization": "det_sigma_one"}, "regularization"),
    ({"regularization": "det_sigma_x"}, "regularization"),
    ({"regularization": "a_eq_b"}, "regularization"),
    ({"m_step_method": "typo"}, "m_step_method"),
    ({"alpha_min": 1.}, "alpha_min"),
    ({"typo": 1}, "typo"),
])
def test_reject_unsupported_fit_options(options, field):
    X = np.random.default_rng(22).normal(size=(32, 2))
    with pytest.raises(ValueError, match=field):
        StudentT.default_init(X, nu=8.).fit(X, max_iter=1, **options)


def test_fit_solver_options():
    X = np.random.default_rng(22).normal(size=(32, 2))
    start = StudentT.default_init(X, nu=8.)
    result = start.fit(X, max_iter=1, regularization="none", m_step_method="newton",
                       m_step_kwargs={"maxiter": 0})
    assert result.solver_failed
    assert result.model.nu == 8.
    with pytest.raises(ValueError, match="method"):
        start.m_step_subordinator(start.e_step(X).eta, method="typo")


def test_nu_bounds_and_fixed_nu():
    X = np.random.default_rng(22).normal(size=(256, 2))
    model = StudentT.default_init(X, nu=0.5)
    fixed = model.fit(X, fit_nu=False, max_iter=4)
    assert fixed.model.nu == 0.5 and fixed.nu_bound is None
    bounded = model.fit(X, nu_bounds=(1., 4.), max_iter=20)
    assert bounded.model.nu == 4. and bounded.nu_bound == "upper"
    heavy = model.fit(X * 100, nu_bounds=(3., 10.), max_iter=1)
    assert heavy.model.nu == 3. and heavy.nu_bound == "lower"
    assert model.m_step_subordinator(_model(nu=500.).compute_eta_from_model()).nu == 200.
    assert model.m_step_subordinator(model.compute_eta_from_model()).nu == 1.
    for bounds in [(0., 2.), (10., 1.), (1., np.inf)]:
        with pytest.raises(ValueError, match="nu_bounds"):
            model.fit(X, nu_bounds=bounds)


@pytest.mark.parametrize("backend", ["jax", "cpu"])
@pytest.mark.parametrize("inner", [None, 1, 2])
def test_failed_solve_retains_previous_model(backend, inner):
    model = _model()
    X = np.random.default_rng(73).normal(size=(16, 2))
    kwargs = dict(m_step_backend=backend, m_step_kwargs={"maxiter": 0})
    if inner is None:
        result = BatchEMFitter(max_iter=4, track_ll=True, **kwargs).fit(model, X)
        assert np.isnan(result.log_likelihoods[0])
    else:
        fitter = IncrementalEMFitter(max_steps=2, batch_size=8, inner_iter=inner, **kwargs)
        result = fitter.fit(model, X, key=jax.random.key(1))
    assert result.solver_failed and not result.converged and not result.diverged
    assert result.n_iter == 1
    for a, b in zip(jax.tree.leaves(result.model), jax.tree.leaves(model), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-15)


@pytest.mark.parametrize("backend", ["jax", "cpu"])
@pytest.mark.parametrize("inner", [1, 2])
@pytest.mark.parametrize("later", [False, True])
def test_incremental_nonfinite_scatter_rolls_back(monkeypatch, backend, inner, later):
    model = _model()
    X = np.random.default_rng(73).normal(size=(16, 2))
    original = StudentT.m_step_normal

    def nan_scatter(self, eta):
        updated = original(self, eta)
        broken = ~jnp.asarray(later) | (jnp.abs(updated.L_Sigma[0, 0] - model.L_Sigma[0, 0]) > 1e-12)
        return eqx.tree_at(lambda m: m.L_Sigma, updated, jnp.where(broken, jnp.nan, updated.L_Sigma))

    monkeypatch.setattr(StudentT, "m_step_normal", nan_scatter)
    fitter = IncrementalEMFitter(max_steps=4, batch_size=8, inner_iter=inner, m_step_backend=backend)
    result = fitter.fit(model, X, key=jax.random.key(1))
    assert result.diverged and not result.solver_failed
    assert all(np.all(np.isfinite(leaf)) for leaf in jax.tree.leaves(result.model))
    if not later:
        assert result.n_iter == 1
        for a, b in zip(jax.tree.leaves(result.model), jax.tree.leaves(model), strict=True):
            np.testing.assert_allclose(a, b, atol=1e-15)


@pytest.mark.parametrize("nu", [0.5, 1., 3., 30.])
def test_univariate_vs_scipy(nu):
    model = UnivariateStudentT.from_classical(mu=-0.3, sigma=4., nu=nu)
    ref = stats.t(nu, loc=-0.3, scale=2.)
    q = jnp.array([1e-12, 1e-8, .001, .1, .25, .5, .8, .999, 1-1e-8, 1-1e-12])
    x = model.ppf(q)
    np.testing.assert_allclose(x, ref.ppf(q), rtol=1e-10, atol=1e-13)
    np.testing.assert_allclose(model.cdf(x), ref.cdf(x), rtol=2e-12)
    np.testing.assert_allclose(model.cdf(x), q, rtol=2e-12)
    np.testing.assert_allclose(jax.vmap(model.log_prob)(x), ref.logpdf(x), atol=1e-12)
    np.testing.assert_allclose(jax.vmap(model.pdf)(x), ref.pdf(x), rtol=1e-12)


@pytest.mark.contract
@pytest.mark.parametrize("nu", [0.005, 0.01, 0.02])
def test_univariate_cdf_at_float_range_limit(nu):
    model = UnivariateStudentT.from_classical(mu=0., sigma=1., nu=nu)
    z = np.array([1e307, 1e308])
    upper = model.cdf(z)
    log_tail = (special.gammaln((nu + 1) / 2) + nu / 2 * np.log(nu) - nu * np.log(z)
                - 0.5 * np.log(np.pi) - special.gammaln(nu / 2) - np.log(nu))
    np.testing.assert_allclose(upper, 1 - np.exp(log_tail), rtol=1e-12)
    np.testing.assert_allclose(model.cdf(-z), np.exp(log_tail), rtol=1e-11)
    assert upper[0] < upper[1] < 1.
    for x in (0., 1e307, 1e308):
        with jax.debug_infs(True):
            grads = jax.grad(UnivariateStudentT.cdf, argnums=(0, 1))(model, x)
        assert all(np.all(np.isfinite(g)) for g in jax.tree.leaves(grads))
    cdf = lambda n: UnivariateStudentT.from_classical(mu=0., sigma=1., nu=n).cdf(1e308)
    shape_grad = jax.grad(cdf)(nu)
    step = 1e-6
    np.testing.assert_allclose(shape_grad, (cdf(nu + step) - cdf(nu - step)) / (2 * step), rtol=1e-6)


def test_univariate_ppf_beyond_sinh_overflow():
    model = UnivariateStudentT.from_classical(mu=0., sigma=1., nu=0.01)
    z = jnp.array([1e100, 1e300])
    q = model.cdf(-z)
    np.testing.assert_allclose(model.ppf(q), -z, rtol=1e-8)
    np.testing.assert_allclose(model.ppf(1 - q), z, rtol=1e-8)
    grad = jax.grad(model.ppf)(q[1])
    assert np.isfinite(grad) and grad > 0


def test_univariate_jit_and_grad():
    model = UnivariateStudentT.from_classical(mu=0., sigma=4., nu=0.5)
    q = jnp.array([1e-12, 0.1, 0.5, 0.9, 1-1e-12])
    x = jax.jit(UnivariateStudentT.ppf)(model, q)
    pdf = stats.t.pdf(x, df=.5, scale=2.)
    dx = jax.jit(jax.vmap(jax.grad(model.cdf)))(x)
    dq = jax.jit(jax.vmap(jax.grad(model.ppf)))(q)
    np.testing.assert_allclose(dx, pdf, rtol=1e-11)
    np.testing.assert_allclose(dq, 1 / pdf, rtol=1e-11)
    for fn, point, reference in [(UnivariateStudentT.cdf, 1., stats.t.cdf),
                                 (UnivariateStudentT.ppf, .9, stats.t.ppf)]:
        grad = jax.grad(fn)(model, point)
        step = 1e-5
        diff = (reference(point, .5+step, scale=2.) - reference(point, .5-step, scale=2.))
        np.testing.assert_allclose(grad.nu, diff / (2*step), rtol=1e-7)


def test_univariate_limits_mask_gradients():
    model = UnivariateStudentT.from_classical(mu=-0.3, sigma=2., nu=1.)
    for fn, xs, expected in [(UnivariateStudentT.log_prob, [-np.inf, np.inf], [-np.inf, -np.inf]),
                             (UnivariateStudentT.cdf, [-np.inf, np.inf], [0., 1.]),
                             (UnivariateStudentT.ppf, [-1., 0., 1., 2.], [np.nan, -np.inf, np.inf, np.nan])]:
        values, grads = jax.vmap(jax.value_and_grad(fn, (0, 1)), in_axes=(None, 0))(model, jnp.array(xs))
        np.testing.assert_array_equal(values, expected)
        for leaf in jax.tree.leaves(grads):
            np.testing.assert_array_equal(leaf, 0.)


def test_univariate_fit_and_moments():
    model = UnivariateStudentT.from_classical(mu=[1.], sigma=[2.], nu=6.)
    assert model.mean() == 1. and model.skewness() == 0. and model.kurtosis() == 3.
    np.testing.assert_allclose([model.var(), model.std()], [3., np.sqrt(3.)])
    X = model.rvs(1024, seed=15)
    assert X.shape == (1024,)
    assert model.sample(jax.random.key(1), (2, 3)).shape == (2, 3)
    fitted = UnivariateStudentT.default_init(X, nu=6.).fit(X, fit_nu=False).model
    assert isinstance(fitted, UnivariateStudentT)
    np.testing.assert_allclose(fitted.mean(), 1., atol=0.15)
    np.testing.assert_allclose(fitted.var(), 3., rtol=0.2)
    with pytest.raises(ValueError, match="d=1"):
        UnivariateStudentT(_model().joint)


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
