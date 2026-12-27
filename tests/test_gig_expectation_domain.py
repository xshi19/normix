"""Necessary moment-domain checks at the public GIG boundary."""
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import digamma

from normix import GIG, Gamma, InverseGamma


@pytest.mark.contract
@pytest.mark.parametrize("index", [1, 2])
@pytest.mark.parametrize("positive", [1.0, 1e-15])
@pytest.mark.parametrize("transform", ["eager", "jit", "vmap", "jit_vmap"])
def test_gig_invalid_natural_rates_raise(index, positive, transform):
    theta = jnp.array([0.5, -1.0, -2.0]).at[index].set(positive)
    convert = lambda t: GIG.from_natural(t).natural_params()
    if "vmap" in transform:
        convert = jax.vmap(convert)
        theta = jnp.stack((jnp.array([0.5, -1.0, -2.0]), theta))
    if "jit" in transform:
        convert = jax.jit(convert)
    with pytest.raises(Exception, match="GIG.from_natural requires"):
        jax.block_until_ready(convert(theta))


@pytest.mark.contract
def test_gig_valid_natural_rates_jit_vmap_grad():
    theta = jnp.array([[0.5, -1.0, -2.0], [2.0, 0.0, -1.0], [-4.0, -2.0, 0.0],
                       [0.5, -1e-15, -2e-15]])

    def classical(t):
        model = GIG.from_natural(t)
        return jnp.array([model.p, model.a, model.b])

    expected = jnp.stack((theta[:, 0] + 1.0, -2.0 * theta[:, 2], -2.0 * theta[:, 1]), axis=-1)
    for row, reference in zip(theta, expected, strict=True):
        np.testing.assert_array_equal(classical(row), reference)
    np.testing.assert_array_equal(jax.jit(jax.vmap(classical))(theta), expected)
    np.testing.assert_array_equal(
        jax.jit(jax.grad(lambda t: jnp.sum(classical(t))))(theta[0]),
        jnp.array([1.0, -2.0, -2.0]),
    )


_INVALID = [
    ([0.0, -1.0, 2.0], 'E[1/X] > 0'),
    ([0.0, 0.0, 2.0], 'E[1/X] > 0'),
    ([0.0, 2.0, -1.0], 'E[X] > 0'),
    ([0.0, 2.0, 0.0], 'E[X] > 0'),
    ([0.0, 0.5, 0.5], 'E[X] * E[1/X] > 1'),
    ([-1.0, 2.0, 2.0], '-log(E[1/X]) < E[log X]'),
    ([1.0, 2.0, 2.0], 'E[log X] < log(E[X])'),
    ([np.nan, 2.0, 2.0], 'finite'),
    ([0.0, np.inf, 2.0], 'finite'),
    ([0.0, 2.0, np.inf], 'finite'),
    ([0.0, 1.0, 1.0], 'E[X] * E[1/X] > 1'),
    ([-np.log(2.0), 2.0, 2.0], '-log(E[1/X]) < E[log X]'),
    ([np.log(2.0), 2.0, 2.0], 'E[log X] < log(E[X])'),
]


@pytest.mark.contract
@pytest.mark.parametrize('eta,condition', _INVALID)
@pytest.mark.parametrize('backend', ['jax', 'cpu'])
def test_gig_invalid_expectations_raise_before_solve(eta, condition, backend, monkeypatch):
    import normix.distributions.generalized_inverse_gaussian as gig_module

    def unexpected_solve(*args, **kwargs):
        pytest.fail('invalid expectation target reached the solver')

    monkeypatch.setattr(gig_module, '_gig_jax_newton_jit', unexpected_solve)
    monkeypatch.setattr(gig_module, 'solve_bregman', unexpected_solve)
    with pytest.raises(ValueError, match=re.escape(condition)):
        GIG.from_expectation(jnp.array(eta), theta0=jnp.array([-0.5, -0.5, -0.5]), backend=backend)


@pytest.mark.contract
def test_gig_invalid_expectations_jit_vmap_return_nan():
    theta0 = GIG(0.5, 1.0, 1.0).natural_params()
    invert = lambda eta: GIG.from_expectation(eta, theta0=theta0, maxiter=30).natural_params()
    invalid = jnp.array([eta for eta, _ in _INVALID])
    actual = jax.jit(jax.vmap(invert))(invalid)
    assert np.isnan(actual).all()
    for eta in invalid:
        assert np.isnan(jax.jit(invert)(eta)).all()
    assert np.isnan(jax.jit(jax.jacrev(invert))(invalid[0])).all()


@pytest.mark.contract
@pytest.mark.parametrize("backend", ["jax", "cpu"])
@pytest.mark.parametrize("inverse", [False, True])
def test_gig_projection_info(backend, inverse):
    beta = 8.
    ell = digamma(3.) - np.log(beta)
    if inverse:
        eta = jnp.array([-ell, 3 / beta, beta])
        theta = jnp.array([-4., -beta, 0.])
    else:
        eta = jnp.array([ell, beta, 3 / beta])
        theta = jnp.array([2., 0., -beta])
    model, info = GIG.from_expectation(eta, theta0=theta, backend=backend, return_info=True)
    np.testing.assert_allclose(model.natural_params(), theta, rtol=1e-10, atol=0.)
    assert info.converged and not info.moment_matched
    np.testing.assert_array_equal(info.active_bounds, theta == 0.)
    np.testing.assert_allclose(info.moment_residual, jnp.where(theta == 0., -beta / 2, 0.),
                               rtol=1e-10, atol=1e-10)
    assert info.kkt_residual < 1e-10
    with pytest.raises(ValueError):
        GIG.from_expectation(eta, theta0=theta, backend=backend, require_match=True)


@pytest.mark.contract
@pytest.mark.parametrize("scale", [1e10, 1e200, 1e-200])
def test_gig_strict_interior_after_rescaling(scale):
    model = GIG(0.5, scale, 1 / scale)
    eta = model.expectation_params()
    theta = model.natural_params()
    recovered, info = GIG.from_expectation(eta, theta0=0.9 * theta, require_match=True, return_info=True)
    assert info.converged and info.moment_matched
    assert not np.any(info.active_bounds)
    np.testing.assert_allclose(recovered.natural_params(), theta, rtol=1e-8, atol=0.)
    np.testing.assert_allclose(info.kkt_residual, np.max(np.abs(info.moment_residual)),
                               rtol=1e-12, atol=0.)


@pytest.mark.contract
@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("shape", [1.00000001, 1.000001, 1.0001])
def test_gig_strict_switch_near_divergent_moment(inverse, shape):
    model = GIG(-shape, 0., 2.) if inverse else GIG(shape, 2., 0.)
    eta = model.expectation_params()
    recovered, info = GIG.from_expectation(eta, require_match=True, return_info=True)
    assert info.converged and info.moment_matched
    np.testing.assert_array_equal(info.active_bounds, [False, not inverse, inverse])
    np.testing.assert_allclose(recovered.expectation_params(), eta, rtol=1e-10)


@pytest.mark.contract
@pytest.mark.parametrize("backend", ["jax", "cpu"])
@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("shape,delta,tol", [
    (1.0002, 6e-11, 1e-10),
    (1.0002, 1.9e-10, 1e-10),
    (1.001, 1.25e-10, 1e-10),
    (1.03, 3.5e-13, 4e-13),
])
def test_gig_face_matching_tolerance(backend, inverse, shape, delta, tol):
    """The free moments fix a unit-rate Gamma. Only the blocked target changes."""
    log = digamma(shape)
    tail = (1. + delta) / (shape - 1.)
    eta = jnp.array([-log, shape, tail] if inverse else [log, tail, shape])
    _, info = GIG.from_expectation(eta, backend=backend, tol=tol, return_info=True)
    assert info.converged
    expected = -delta / (1. + delta)
    assert bool(info.moment_matched) == (abs(expected) <= tol)
    residual = info.moment_residual[2 if inverse else 1] / tail
    np.testing.assert_allclose(residual, expected, rtol=0.,
                               atol=16 * np.finfo(float).eps / (shape - 1.))
    if abs(expected) <= tol:
        GIG.from_expectation(eta, backend=backend, tol=tol, require_match=True)
    else:
        with pytest.raises(ValueError, match="does not match"):
            GIG.from_expectation(eta, backend=backend, tol=tol, require_match=True)


@pytest.mark.contract
def test_gig_strict_jit_closed_target():
    target = jnp.array([digamma(3.), 1., 3.])

    def invert(start, tol):
        return GIG.from_expectation(target, theta0=start, tol=tol, return_info=True, require_match=True)

    start = jnp.array([2., 0., -1.])
    for model, info in (jax.jit(invert)(start, 1e-10), jax.vmap(invert, in_axes=(0, None))(start[None, :], 1e-10)):
        assert np.isnan(model.natural_params()).all()
        assert np.all(info.converged) and not np.any(info.moment_matched)


@pytest.mark.contract
def test_gig_strict_projection_info_jit_vmap():
    def invert(eta, theta0):
        model, info = GIG.from_expectation(eta, theta0=theta0, return_info=True, require_match=True)
        return model.p, (model.natural_params(), info)

    interior = GIG(0.5, 1., 1.)
    face = jnp.array([2., 0., -1.])
    matched = jnp.array([digamma(3.), 0.5, 3.])
    projected = matched.at[1].set(1.)
    invalid = matched.at[1].set(-1.)
    shape = 1.0002
    near = jnp.array([digamma(shape), (1. + 6e-11) / (shape - 1.), shape])
    outside = jnp.array([-digamma(shape), shape, (1. + 1.9e-10) / (shape - 1.)])
    targets = jnp.stack([interior.expectation_params(), matched, near, projected, outside, invalid])
    starts = jnp.stack([interior.natural_params(), face, face, face, face, face])
    (_, (theta, info)), grad = jax.jit(jax.vmap(jax.value_and_grad(invert, has_aux=True)))(targets, starts)
    np.testing.assert_allclose(theta[:2], starts[:2], rtol=1e-10, atol=0.)
    np.testing.assert_allclose(theta[2], [shape - 1., 0., -1.], rtol=0., atol=4e-15)
    assert np.isnan(theta[3:]).all()
    np.testing.assert_allclose(grad[0], np.linalg.inv(interior.fisher_information())[0], rtol=1e-10)
    assert np.isnan(grad[1]).all() and np.isnan(grad[3:]).all()
    assert np.isfinite(grad[2]).all() and grad[2, 1] == 0.
    np.testing.assert_array_equal(info.converged, [True, True, True, True, True, False])
    np.testing.assert_array_equal(info.moment_matched, [True, True, True, False, False, False])
    np.testing.assert_array_equal(info.active_bounds[:4], starts[:4] == 0.)
    np.testing.assert_allclose(info.moment_residual[:2], 0., atol=1e-10)
    np.testing.assert_allclose(info.moment_residual[3], [0., -0.5, 0.], rtol=1e-10, atol=1e-10)
    assert np.all(info.kkt_residual[:5] < 1e-10)


@pytest.mark.contract
@pytest.mark.parametrize('backend', ['jax', 'cpu'])
def test_gig_valid_expectations_still_invert(backend):
    model = GIG(0.5, 1.0, 1.0)
    recovered = GIG.from_expectation(model.expectation_params(),
                                    theta0=model.natural_params() * 0.9, backend=backend)
    np.testing.assert_allclose(recovered.natural_params(), model.natural_params(), rtol=1e-5, atol=1e-7)


@pytest.mark.contract
@pytest.mark.parametrize('dist', [Gamma(3.0, 2.0), InverseGamma(3.0, 2.0)])
def test_gig_nonpoint_boundary_moments_are_not_rejected(dist):
    gig = dist.to_gig()
    eta_fin, moment, direction = gig._gig_layout_eta()
    eta = eta_fin + moment * direction
    recovered = GIG.from_expectation(eta, theta0=gig.natural_params(), backend='cpu', method='lbfgs')
    np.testing.assert_allclose(recovered.natural_params(), gig.natural_params(), atol=2e-5)


@pytest.mark.contract
def test_cpu_cold_start_recovers_classical_parameters():
    model = GIG(0.5, 1.0, 1.0)
    recovered = GIG.from_expectation(model.expectation_params(), backend='cpu')
    np.testing.assert_allclose(
        recovered.natural_params(), model.natural_params(), rtol=1e-4, atol=1e-6,
    )


@pytest.mark.contract
@pytest.mark.parametrize('alpha', [0.5, 1.0, 1.5, 3.0])
def test_gamma_boundary_kl_matches_gamma(alpha):
    source = Gamma(alpha, 2.0)
    target = GIG(1.0, 2.0, 1.0)
    kl_source = source.kl_divergence(target)
    kl_boundary = source.to_gig().kl_divergence(target)
    if alpha <= 1.0:
        assert bool(jnp.isinf(kl_source)) and float(kl_source) > 0.0
        assert bool(jnp.isinf(kl_boundary)) and float(kl_boundary) > 0.0
        return
    np.testing.assert_allclose(kl_boundary, kl_source, rtol=1e-8, atol=1e-10)


@pytest.mark.contract
@pytest.mark.parametrize('alpha', [0.5, 1.0, 1.5, 3.0])
def test_invgamma_boundary_kl_matches_inverse_gamma(alpha):
    source = InverseGamma(alpha, 2.0)
    target = GIG(1.0, 1.0, 2.0)
    kl_source = source.kl_divergence(target)
    kl_boundary = source.to_gig().kl_divergence(target)
    if alpha <= 1.0:
        assert bool(jnp.isinf(kl_source)) and float(kl_source) > 0.0
        assert bool(jnp.isinf(kl_boundary)) and float(kl_boundary) > 0.0
        return
    np.testing.assert_allclose(kl_boundary, kl_source, rtol=1e-8, atol=1e-10)
