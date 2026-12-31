"""Distribution endpoints, approach grids and backend agreement in float64."""
from fractions import Fraction

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats
from scipy.integrate import quad_vec
from scipy.special import digamma, exp1, gammaln, kve, ndtr, polygamma

from normix import (
    GIG, FactorGeneralizedHyperbolic, FactorMixtureStats, FactorNormalMixture, FactorVarianceGamma,
    Gamma, GeneralizedHyperbolic, InverseGamma, InverseGaussian, JointGeneralizedHyperbolic,
    JointNormalInverseGamma, JointNormalInverseGaussian, JointVarianceGamma,
)
from normix.utils.constants import FACTOR_FIT_D_MIN, GIG_FIT_RATE_MAX, GIG_FIT_RATE_MIN
from tests.contracts.boundary import (
    APPROACH_GRID, BoundaryADCase, BoundaryCase, assert_boundary_rate_limit, check_boundary,
    check_boundary_autodiff,
)


def _neighbors(x):
    """Include both representable neighbors of a threshold."""
    return np.nextafter(x, 0.), x, np.nextafter(x, np.inf)


def _shape(t):
    """Use classical coordinates even when the shifted shape rounds to one."""
    gamma, inv = Gamma(t, 1.), InverseGamma(t, 1.)
    return jnp.array([gamma.mean(), gamma.var(), inv.mean(), inv.var(), inv.raw_moment(-1.)])


def _rate(t, backend="jax"):
    """Compare the forward expectation and Fisher diagonal with public moments."""
    gamma, inv = Gamma(2., t), InverseGamma(3., t)
    return jnp.array([gamma.mean(), gamma.var(), gamma.expectation_params(backend)[1],
                      gamma.fisher_information(backend)[1, 1], inv.mean(), inv.var()])


def _rate_slopes(t):
    """Differentiate only where the analytical derivative is representable."""
    points = t[t >= np.sqrt(2. / np.finfo(float).max)]
    yield lambda u: Gamma(2., u).mean(), points, -2. / points**2
    yield lambda u: InverseGamma(3., u).mean(), t, np.full_like(t, .5)


def _poles(alpha):
    """Check reciprocal Gamma moments and the two InverseGamma moment poles."""
    inv = InverseGamma(alpha, 1.)
    return jnp.array([Gamma(alpha, 1.).raw_moment(-1.), inv.mean(), inv.raw_moment(1.), inv.var()])


def _pole_reference(alpha):
    """Use the exact existence inequalities before dividing."""
    mean = 1. / (alpha - 1.) if alpha > 1. else np.inf
    variance = mean**2 / (alpha - 2.) if alpha > 2. else np.inf
    return mean, mean, mean, variance


def _partition(model, backend):
    """Use the CPU triad for distributions without a public partition backend argument."""
    if backend == "cpu":
        return type(model)._log_partition_cpu(np.asarray(model.natural_params()))
    return model.log_partition()


def _face(p):
    """Read the exact face moments from the divergence layout, including its tail."""
    model = GIG(p, jnp.where(p > 0, 4., 0.), jnp.where(p < 0, 4., 0.))
    finite, tail, direction = model._gig_layout_eta()
    eta = jnp.where(direction != 0, tail, finite)
    return jnp.array([model.log_partition(), *eta])


def _face_reference(p):
    """Gamma and inverse-gamma at rate two exchange the two power moments."""
    q = abs(p)
    log_mean = digamma(q) - np.log(2.)
    reciprocal = 2. / (q - 1.) if q > 1. else np.inf
    eta = (log_mean, reciprocal, q / 2.) if p > 0 else (-log_mean, q / 2., reciprocal)
    return gammaln(q) - q * np.log(2.), *eta


def _half_order(t, backend="jax"):
    """Approach the inverse-gamma face through strictly positive rates."""
    return GIG(-.5, t, 1.).expectation_params(backend)[2:]


def _nondecreasing(t, values):
    r"""As the rate decreases the mean increases since :math:`\partial_a E[Y]=-\mathrm{Var}(Y)/2`."""
    assert np.all(values[1:, 0] >= values[:-1, 0])


def _gig_partition(t, backend="jax"):
    """Approach the finite-slope inverse-gamma face."""
    return jnp.array([_partition(GIG(-3., t, 1.), backend)])


def _inverse_gaussian(t, backend="jax"):
    """Check the partition and both expectation coordinates at unit mean."""
    model = InverseGaussian(1., t)
    return jnp.array([_partition(model, backend), *model.expectation_params(backend),
                      model.mean(), model.var()])


def _joint_nig(t, backend="jax"):
    """Check the half-order normalizer and recovery of the mixing mean."""
    joint = JointNormalInverseGaussian.from_classical(
        mu=jnp.zeros(1), gamma=jnp.zeros(1), sigma=jnp.eye(1), mu_ig=1., lam=t)
    recovered = JointNormalInverseGaussian.from_natural(joint.natural_params())
    return jnp.array([_partition(joint, backend), recovered.mu_ig])


def _case(case, grid):
    """Give each boundary path a stable test ID."""
    return pytest.param(case, grid, id=case.name)


def _rate_reference(t):
    """Divide sequentially so a squared rate cannot round to zero before division."""
    return 2. / t, 2. / t / t, 2. / t, 2. / t / t, t / 2., t * t / 4.


def _gamma_mode(t):
    """Choose the rate so the positive mode equals the path parameter."""
    return jnp.array([Gamma(2., 1. / t).mode()])


def _gig_slope(t):
    r"""The correction to :math:`-1/8` is of order :math:`10^{-28}` on this grid."""
    yield lambda u: _gig_partition(u)[0], t, np.full_like(t, -.125)


_NORMAL = tuple(t for t in APPROACH_GRID if t >= np.finfo(float).tiny)
_NORMAL_HALF_RATE = tuple(t for t in _NORMAL if t / 2. >= np.finfo(float).tiny)
_ORDERS = (.5, .99, 1., 1.01, 1.5, 2., 2.01, 3.)
_ANALYTIC = dict(rtol=1e-12, atol=0., grad_rtol=1e-12)

CASES = [
    _case(BoundaryCase(
        "shape", _shape, _shape, lambda t: (t, t, np.inf, np.inf, t), **_ANALYTIC,
    ), _NORMAL),
    _case(BoundaryCase(
        "rate", _rate, lambda t: _rate(t, "cpu"), _rate_reference,
        extra=(*_neighbors(1e-30), *_neighbors(1e-300)), slopes=_rate_slopes, **_ANALYTIC,
    ), _NORMAL_HALF_RATE),
    _case(BoundaryCase(
        "moment-poles", _poles, _poles, _pole_reference, **_ANALYTIC,
    ), (*_neighbors(1.), *_neighbors(2.))),
    _case(BoundaryCase(
        "gig-half-order", _half_order, lambda t: _half_order(t, "cpu"),
        lambda t: (1. / np.sqrt(t),), check=_nondecreasing, extra=_neighbors(1e-30),
        rtol=1e-8, atol=0., grad_rtol=1e-7,
    ), (1e-16, 1e-32, 1e-100)),
    _case(BoundaryCase(
        "gig-half-order-extreme", _half_order, lambda t: _half_order(t, "cpu"),
        lambda t: (1. / np.sqrt(t),), rtol=1e-6, atol=0., grad_rtol=1e-7,
    ), (1e-300,)),
    _case(BoundaryCase(
        "gig-partition-slope", _gig_partition, lambda t: _gig_partition(t, "cpu"),
        lambda t: (np.log(16.) - t / 8.,), slopes=_gig_slope, **_ANALYTIC,
    ), (1e-28,)),
    _case(BoundaryCase(
        "inverse-gaussian", _inverse_gaussian, lambda t: _inverse_gaussian(t, "cpu"),
        lambda t: (-.5 * np.log(t) - t, 1., 1. + 1. / t, 1., 1. / t), **_ANALYTIC,
    ), (1e-16, 1e-32, 1e-200, 1e200)),
    _case(BoundaryCase(
        "joint-nig", _joint_nig, lambda t: _joint_nig(t, "cpu"),
        lambda t: (.5 * np.log(2. * np.pi / t) - t, 1.), **_ANALYTIC,
    ), (1e-16, 1e-32, 1e-200, 1e200)),
    _case(BoundaryCase(
        "gamma-mode", _gamma_mode, _gamma_mode, lambda t: (t,), **_ANALYTIC,
    ), (1e-16, 1e-32, 1e-200, 1e200)),
]


@pytest.mark.contract
@pytest.mark.boundary
@pytest.mark.parametrize(("case", "grid"), CASES)
def test_distribution_boundary(case, grid):
    """Compare each supported approach or endpoint with its analytical law."""
    check_boundary(case, grid)


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_exact_faces():
    """Check both signs at exact zero, including moments at and near the pole."""
    orders = np.array([sign * q for q in _ORDERS for sign in (-1, 1)])
    expected = np.stack([_face_reference(p) for p in orders])
    actual = jax.jit(jax.vmap(_face))(jnp.asarray(orders))
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=2e-15)
    for p in orders:
        model = GIG(p, 4. if p > 0 else 0., 4. if p < 0 else 0.)
        np.testing.assert_allclose(_partition(model, "cpu"), _face_reference(p)[0],
                                   rtol=1e-12, atol=2e-15)
    for p in (-1., 1.):
        np.testing.assert_allclose(_face(p), _face_reference(p), rtol=1e-12, atol=2e-15)


@pytest.mark.contract
@pytest.mark.boundary
@pytest.mark.parametrize("law", [Gamma(1., 1.), InverseGamma(.5, 1.)])
def test_gig_face_entropy(law):
    gig = law.to_gig()
    actual = [gig.entropy(), gig.varentropy(), gig.renyi(1.)]
    assert np.isfinite(actual).all()
    entropy = law.entropy()
    np.testing.assert_allclose(actual, [entropy, law.varentropy(), entropy], rtol=1e-12)


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_entropy_inward_slope():
    r"""The half-order recurrence gives the slope via :math:`e^{2z} E_1(2z)`."""
    def entropy(a):
        return GIG(-1.5, a, 2.).entropy()

    rates = np.array([1e-4, 1e-8, 1e-14, 1e-20, 1e-30])
    z = np.sqrt(2 * rates)
    expected = (5 * z * np.exp(2 * z) * exp1(2 * z) - 4) / (1 + z)**2
    for derivative in (jax.jacfwd, jax.grad):
        slope = derivative(entropy)
        np.testing.assert_allclose(slope(0.), -4., rtol=1e-12)
        actual = jax.jit(jax.vmap(slope))(jnp.asarray(rates))
        np.testing.assert_allclose(actual, expected, rtol=1e-12)


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_entropy_face_curvature():
    """The normal curvature is finite above shape two, even without a third moment."""
    def entropy(params):
        return GIG(*params).entropy()

    points = jnp.array([[-1.5, 0., 2.], [-2.5, 0., 2.], [2.5, 2., 0.]])
    hess = jax.jit(jax.vmap(jax.hessian(entropy)))(points)
    np.testing.assert_allclose(hess[0, 1, jnp.array([0, 2])], [-16., -2.], rtol=1e-12)
    np.testing.assert_allclose([hess[1, 1, 1], hess[2, 2, 2]], [52. / 27., 4. / 9.], rtol=1e-12)


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_renyi_entropy_inward_slope():
    def measures(a):
        law = GIG(-1.5, a, 2.)
        return jnp.array([law.renyi(1.), law.varentropy()])

    for derivative in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(jax.jit(derivative(measures))(0.), [-4., -32.], rtol=1e-12)


@pytest.mark.contract
@pytest.mark.boundary
def test_joint_gh_power_at_one_preserves_small_shape():
    """Shifting the shape by one can round a valid face onto the partition pole."""
    def log_power(p):
        a, b = jnp.where(p > 0, 2., 0.), jnp.where(p < 0, 2., 0.)
        law = JointGeneralizedHyperbolic(jnp.zeros(1), jnp.zeros(1), jnp.eye(1), p, a, b)
        return law.log_density_power(1.)

    actual = jax.vmap(log_power)(jnp.array([-1e-20, 1e-20]))
    np.testing.assert_array_equal(actual, jnp.zeros(2))


@pytest.mark.contract
@pytest.mark.boundary
def test_joint_gh_entropy_inward_slope():
    """The conditional Gaussian adds half the slope of the mean log subordinator."""
    def entropy(a):
        return JointGeneralizedHyperbolic(
            jnp.zeros(1), jnp.zeros(1), jnp.eye(1), -1.5, a, 2.).entropy()

    np.testing.assert_allclose(jax.jit(jax.jacfwd(entropy))(0.), -5., rtol=1e-12)
    np.testing.assert_allclose(jax.jit(jax.grad(entropy))(0.), -5., rtol=1e-12)


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_face_entropy_gradients():
    """The entropy slope needs the first tail moment even when the second diverges."""
    def entropy(params):
        return GIG(*params).entropy()

    shapes = np.array([.5, *_neighbors(1.), 1. + 1e-9, 1.5, *_neighbors(2.), 2.5])
    zeros = np.zeros_like(shapes)
    rates = np.where(shapes < 1.5, 3.1, 2.)
    points = np.vstack((np.column_stack((-shapes, zeros, rates)),
                        np.column_stack((shapes, rates, zeros))))
    trigamma = polygamma(1, shapes)
    u = np.where(shapes > 1, shapes - 1, 1.)
    inverse = np.column_stack(((shapes + 1) * trigamma - 1,
                               np.where(shapes > 1, -rates / (2 * u**2), -np.inf), 1 / rates))
    gamma = np.column_stack((1 + (1 - shapes) * trigamma, -1 / rates,
                             np.where(shapes > 1, 0., np.inf)))
    for derivative in (jax.jacfwd, jax.grad):
        actual = jax.jit(jax.vmap(derivative(entropy)))(jnp.asarray(points))
        np.testing.assert_allclose(actual, np.vstack((inverse, gamma)), rtol=1e-12, atol=2e-15)


@pytest.mark.contract
@pytest.mark.boundary
@pytest.mark.parametrize("family,shape", [(JointVarianceGamma, 1.), (JointNormalInverseGamma, .5)])
def test_joint_gh_face_entropy(family, shape):
    joint = family.from_classical(mu=jnp.zeros(1), gamma=jnp.zeros(1), sigma=jnp.eye(1),
                                  alpha=shape, beta=shape)
    gh = joint.to_joint_generalized_hyperbolic()
    actual = [gh.entropy(), gh.varentropy()]
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, [joint.entropy(), joint.varentropy()], rtol=1e-12)


@pytest.mark.contract
@pytest.mark.boundary
@pytest.mark.parametrize("family", [Gamma, GIG])
def test_gamma_endpoint_mode(family):
    """The mode is exactly zero for Gamma shapes at or below one."""
    for q in (.5, 1.):
        model = family(q, 2.) if family is Gamma else family(q, 4., 0.)
        assert model.mode() == 0.


@pytest.mark.contract
@pytest.mark.boundary
def test_gamma_endpoint_mode_rate_derivative():
    check_boundary_autodiff(BoundaryADCase(
        "Gamma endpoint mode", lambda b: Gamma(.5, b).mode(), np.array([1e-200]),
        lambda _: 0., hessian=lambda _: 0., atol=0.,
    ))


@pytest.mark.contract
@pytest.mark.boundary
def test_gamma_interior_mode_rate_derivative():
    alpha = np.nextafter(1., 2.)
    check_boundary_autodiff(BoundaryADCase(
        "Gamma interior mode", lambda b: Gamma(alpha, b).mode(), np.array([1e-160]),
        lambda b: -(alpha - 1.) / b / b, rtol=1e-12, atol=0.,
    ))


@pytest.mark.contract
@pytest.mark.boundary
@pytest.mark.parametrize("family,alpha,threshold", [
    (Gamma, .75, 4.), (Gamma, .625, 8 / 3), (Gamma, .5, 2.),
    (InverseGamma, 3., .25), (InverseGamma, 1., .5),
])
def test_gamma_density_power_threshold(family, alpha, threshold):
    def power(a, q):
        return family(a, 1.).log_density_power(q)

    def reference(q):
        shift = 1 if family is Gamma else -1
        shape = float(Fraction(q) * (Fraction(alpha) - shift) + shift)
        if shape <= 0.:
            return np.inf
        return gammaln(shape) - shape * np.log(q) - q * gammaln(alpha)

    orders = _neighbors(threshold)
    expected = [reference(q) for q in orders]
    for evaluate in (power, jax.jit(power)):
        np.testing.assert_allclose([evaluate(alpha, q) for q in orders], expected,
                                   rtol=1e-12, atol=0.)


@pytest.mark.contract
@pytest.mark.boundary
@pytest.mark.parametrize("family", [Gamma, InverseGamma])
@pytest.mark.parametrize("gap", [9e-16, 1e-8])
def test_gamma_large_shape_inversion(family, gap):
    eta = jnp.array([-gap, 1.] if family is Gamma else [-1., gap])
    expected = .5 / gap + 1. / 6.
    for invert in (family.from_expectation, jax.jit(family.from_expectation),
                   lambda e: family.from_expectation(e, backend="cpu")):
        law = invert(eta)
        np.testing.assert_allclose([law.alpha, law.beta], expected, rtol=1e-12, atol=0.)
        np.testing.assert_allclose(law.expectation_params(), eta, rtol=1e-12, atol=0.)


@pytest.mark.contract
@pytest.mark.boundary
def test_gamma_digamma_transition():
    for alpha in _neighbors((1 / (120 * np.finfo(float).eps)) ** (1 / 7)):
        eta = np.array([digamma(alpha) - np.log(alpha), 1.])
        np.testing.assert_allclose(Gamma(alpha, alpha).expectation_params(), eta, rtol=1e-12, atol=0.)
        for backend in ("jax", "cpu"):
            law = Gamma.from_expectation(eta, backend=backend)
            np.testing.assert_allclose(law.alpha, alpha, rtol=1e-12, atol=0.)


@pytest.mark.contract
@pytest.mark.boundary
@pytest.mark.parametrize("family", [Gamma, InverseGamma])
@pytest.mark.parametrize("alpha,beta", [(2., 1e-32), (1e-32, 2.)])
def test_gamma_classical_coordinates(family, alpha, beta):
    """The shape can disappear in the shift to natural coordinates."""
    law = family(alpha, beta)
    psi = gammaln(alpha) - alpha * np.log(beta)
    eta = np.array([digamma(alpha) - np.log(beta), alpha / beta])
    fisher = np.array([[polygamma(1, alpha), 1 / beta], [1 / beta, alpha / beta**2]])
    if family is InverseGamma:
        eta, fisher = -eta[::-1], fisher[::-1, ::-1]
    np.testing.assert_allclose([law.log_partition(), law.log_prob(1.)], [psi, -beta - psi], rtol=1e-12)
    assert law.log_density_power(1.) == 0.
    for backend in ("jax", "cpu"):
        np.testing.assert_allclose(law.expectation_params(backend), eta, rtol=1e-12, atol=0.)
        np.testing.assert_allclose(law.fisher_information(backend), fisher, rtol=1e-12, atol=0.)
        recovered = family.from_expectation(eta, backend=backend)
        np.testing.assert_allclose([recovered.alpha, recovered.beta], [alpha, beta], rtol=1e-12, atol=0.)

    def invert(target):
        return family.from_expectation(target).natural_params()

    a, b, c = fisher[0, 0], fisher[0, 1], fisher[1, 1]
    inverse = np.array([[c, -b], [-b, a]]) / (a * c - b**2)
    for derivative in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(jax.jit(derivative(invert))(jnp.asarray(eta)), inverse,
                                   rtol=1e-12, atol=0.)


@pytest.mark.contract
@pytest.mark.boundary
@pytest.mark.parametrize("backend", ["jax", "cpu"])
def test_inverse_gaussian_smallest_normal_rate(backend):
    def observables(lam):
        law = InverseGaussian(1., lam)
        return law.log_partition(), law.expectation_params(backend), law.fisher_information(backend)

    lam = np.finfo(float).tiny
    for evaluate in (observables, jax.jit(observables)):
        psi, eta, fisher = evaluate(lam)
        np.testing.assert_allclose(psi, -.5 * np.log(lam) - lam, rtol=1e-12)
        np.testing.assert_allclose(eta, [1., 1. + 1. / lam], rtol=1e-12)
        np.testing.assert_allclose(fisher, [[1. / lam, -1. / lam], [-1. / lam, np.inf]], rtol=1e-12)


@pytest.mark.contract
@pytest.mark.boundary
def test_inverse_gaussian_natural_roundtrip_rate_limit():
    def recover(lam):
        return InverseGaussian.from_natural(InverseGaussian(1., lam).natural_params())

    tiny = np.finfo(float).tiny
    with pytest.raises(ValueError, match="from_natural"):
        recover(tiny)
    with pytest.raises(jax.errors.JaxRuntimeError, match="from_natural"):
        jax.block_until_ready(jax.jit(recover)(tiny))
    for evaluate in (recover, jax.jit(recover)):
        law = evaluate(2 * tiny)
        np.testing.assert_allclose([law.mu, law.lam], [1., 2 * tiny], rtol=1e-12, atol=0.)


@pytest.mark.contract
@pytest.mark.boundary
def test_inverse_gaussian_classical_derivatives():
    def values(params):
        law = InverseGaussian(*params)
        return jnp.array([law.log_partition(), law.log_prob(1e-200)])

    check_boundary_autodiff(BoundaryADCase(
        "InverseGaussian classical parameters", values, np.array([[1e-200, 1e-200]]),
        lambda _: [[1e200, -1.5e200], [0., .5e200]], rtol=1e-12, atol=0.,
    ))


@pytest.mark.contract
@pytest.mark.boundary
def test_inverse_gaussian_concentrated_log_prob():
    lam = 1e100

    def density(x):
        return InverseGaussian(1., lam).log_prob(x)

    for evaluate in (density, jax.jit(density)):
        for x in _neighbors(1.):
            expected = .5 * np.log(lam / (2 * np.pi * x**3)) - lam * (x - 1.)**2 / (2 * x)
            np.testing.assert_allclose(evaluate(x), expected, rtol=1e-12, atol=0.)


@pytest.mark.contract
@pytest.mark.boundary
def test_inverse_gaussian_log_prob_tail():
    def density(mu, lam, x):
        return InverseGaussian(mu, lam).log_prob(x)

    evaluate = jax.value_and_grad(density, argnums=2)
    for fn in (evaluate, jax.jit(evaluate), jax.jit(evaluate, static_argnums=(0, 1))):
        np.testing.assert_allclose(fn(1e-120, 1e-250, 1e200), [-5e189, -5e-11], rtol=1e-12, atol=0.)


@pytest.mark.contract
@pytest.mark.boundary
def test_inverse_gaussian_log_prob_scaling():
    def density(params):
        return InverseGaussian(params[0], params[1]).log_prob(params[2])

    def reference(point):
        mu, lam, x = point
        gap = (x - mu) / mu
        penalty = .5 * (lam / x) * gap**2
        slope = (lam / mu) * gap
        value = .5 * np.log(lam / (2 * np.pi)) - 1.5 * np.log(x) - penalty
        return value, [slope / mu, (.5 - penalty) / lam, (penalty - slope - 1.5) / x]

    small = np.finfo(float).tiny**.25
    points = np.array([
        [1e-304, 1e-300, 1.0002e-304], [.8, 1., .9], [1e200, 1e200, 2e200],
        *[[.5 * t, 16 * t, 2 * t] for t in (*_neighbors(small), *_neighbors(1 / small))],
    ])
    np.testing.assert_allclose([density(p) for p in points], [reference(p)[0] for p in points],
                               rtol=1e-12, atol=0.)
    check_boundary_autodiff(BoundaryADCase(
        "InverseGaussian log density", density, points, lambda p: reference(p)[1], rtol=1e-12, atol=0.,
    ))


@pytest.mark.contract
@pytest.mark.boundary
def test_inverse_gaussian_mode():
    def mode(lam):
        return InverseGaussian(1., lam).mode()

    shapes = jnp.array([1e-32, 1e-200, 1e200])
    np.testing.assert_allclose(jax.jit(jax.vmap(mode))(shapes), [1e-32 / 3, 1e-200 / 3, 1.],
                               rtol=1e-14, atol=0.)
    for derivative in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(jax.jit(jax.vmap(derivative(mode)))(shapes[:2]), 1 / 3, rtol=1e-14)
        diagonal = lambda s: InverseGaussian(s, s).mode()
        np.testing.assert_allclose(jax.jit(jax.vmap(derivative(diagonal)))(shapes),
                                   (np.sqrt(13.) - 3.) / 2, rtol=1e-14)


@pytest.mark.contract
@pytest.mark.boundary
def test_inverse_gaussian_tiny_expectation_inverse():
    eta = jnp.array([1e-32, 3e32])
    for backend in ("jax", "cpu"):
        law = InverseGaussian.from_expectation(eta, backend=backend)
        np.testing.assert_allclose([law.mu, law.lam], [1e-32, 5e-33], rtol=1e-12, atol=0.)


@pytest.mark.contract
@pytest.mark.boundary
def test_inverse_gaussian_expectation_derivatives():
    def invert(eta):
        law = InverseGaussian.from_expectation(eta)
        return jnp.array([law.mu, law.lam])

    def jacobian(eta):
        mu, inv = eta
        lam = 1. / (inv - 1. / mu)
        return [[1., 0.], [-(lam / mu)**2, -lam**2]]

    tiny = np.finfo(float).tiny
    points = np.array([[1e-200, 2e200], [1e-100, 2e100], [1e-300, 1e307], [1e250, 1e100],
                       [tiny, 1.01 / tiny]])
    check_boundary_autodiff(BoundaryADCase(
        "InverseGaussian inversion", invert, points, jacobian, rtol=1e-12, atol=0.,
    ))


@pytest.mark.contract
@pytest.mark.boundary
def test_inverse_gaussian_natural_rate_projection():
    check_boundary_autodiff(BoundaryADCase(
        "InverseGaussian second natural coordinate",
        lambda eta: InverseGaussian.from_expectation(eta).natural_params()[1],
        np.array([[1e-200, 2e200]]), lambda _: [.5, 0.], rtol=1e-12, atol=0.,
    ))


@pytest.mark.contract
@pytest.mark.boundary
def test_gamma_shape_constraint_tiny_rate():
    for backend in ("jax", "cpu"):
        law = Gamma.from_expectation(Gamma(2., 1e-32).expectation_params(), alpha_min=3., backend=backend)
        np.testing.assert_allclose([law.alpha, law.beta], [3., 1.5e-32], rtol=1e-12, atol=0.)


@pytest.mark.contract
@pytest.mark.boundary
@pytest.mark.parametrize("family,eta", [
    (Gamma, [0., 1.]), (InverseGamma, [-1., 0.]),
    (InverseGaussian, [1., .5]), (InverseGaussian, [1., 1.]), (InverseGaussian, [0., 1.]),
    (Gamma, [-1e300, 1e300]), (InverseGaussian, [1., 1e308]),
])
def test_infeasible_expectations(family, eta):
    eta = jnp.array(eta)
    for backend in ("jax", "cpu"):
        with pytest.raises(ValueError, match="from_expectation"):
            family.from_expectation(eta, backend=backend)
    with pytest.raises(jax.errors.JaxRuntimeError, match="from_expectation"):
        jax.block_until_ready(jax.jit(family.from_expectation)(eta))


@pytest.mark.contract
@pytest.mark.boundary
def test_inverse_gaussian_invalid_natural_parameters():
    ig = InverseGaussian
    points = jnp.array([[0., -1.], [-1., 0.], [1., -1.], [-1., 1.], [jnp.inf, -1.]])
    for psi, grad, hess in (
        (ig._log_partition_from_theta, ig._grad_log_partition, ig._hessian_log_partition),
        (ig._log_partition_cpu, ig._grad_log_partition_cpu, ig._hessian_log_partition_cpu),
    ):
        for theta in points:
            assert (np.isposinf if np.isfinite(theta).all() else np.isnan)(psi(theta))
            assert np.isnan(grad(theta)).all()
            assert np.isnan(hess(theta)).all()


@pytest.mark.contract
@pytest.mark.boundary
@pytest.mark.parametrize("family,theta", [
    (InverseGaussian, [0., -1.]), (InverseGaussian, [-1., 1.]),
    (InverseGaussian, [-np.inf, -1.]), (InverseGaussian, [-1., -1e308]),
    (JointNormalInverseGaussian, [-2., -1., 0., 0., 0., -.5]),
    (JointNormalInverseGaussian, [-2., -.5, -1., 0., 1., -.5]),
    (JointNormalInverseGaussian, [np.nan, -.5, -.5, 0., 0., -.5]),
    (JointNormalInverseGaussian, [-1.5, -.5, -.5, 0., 0., -.5]),
])
def test_invalid_inverse_gaussian_from_natural(family, theta):
    theta = jnp.asarray(theta)
    with pytest.raises(ValueError, match="from_natural"):
        family.from_natural(theta)
    with pytest.raises(jax.errors.JaxRuntimeError, match="from_natural"):
        jax.block_until_ready(jax.jit(family.from_natural)(theta))


@pytest.mark.contract
@pytest.mark.boundary
def test_joint_nig_classical_partition_derivatives():
    def partition(params):
        return JointNormalInverseGaussian([0.], [0.], [[1.]], *params).log_partition()

    check_boundary_autodiff(BoundaryADCase(
        "Joint NIG partition", partition, np.array([[1e-200, 1e-200]]),
        lambda _: [1e200, -1.5e200], rtol=1e-12, atol=0.,
    ))


@pytest.mark.contract
@pytest.mark.boundary
def test_joint_nig_mixing_rates():
    """The mixing mean is representable even when its square is not."""
    def partition(rates):
        a, b = rates
        theta = jnp.array([-2., -b / 2, -a / 2, 0., 0., -.5])
        return JointNormalInverseGaussian._log_partition_from_theta(theta)

    points = jnp.array([[1e-200, 1e200], [1e200, 1e-200]])
    expected = [[-5e199, -1e-200], [-5e-201, -1e200]]
    for derivative in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(jax.jit(jax.vmap(derivative(partition)))(points),
                                   expected, rtol=1e-12, atol=0.)


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_mode():
    points = jnp.array([
        [2., 3., 0.], [-2., 0., 3.], [2., 1e200, 0.],
        [-1e200, 0., 1.], [1e200, 1e200, 0.],
        [2., 1e-200, 1e-200], [-2., 1e-200, 1e-200],
        [2., 1e200, 4e200], [-2., 1e200, 4e200],
        [1., 1e-200, 4e-200], [1., 1e-200, 1e200],
    ])
    modes = jax.jit(jax.vmap(lambda x: GIG(*x).mode()))(points)
    expected = [2. / 3., .5, 2e-200, 5e-201, 2., 2e200, 1e-200 / 6., 2., 2., 2., 1e200]
    np.testing.assert_allclose(modes, expected, rtol=1e-14, atol=0.)


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_mode_autodiff():
    r"""Differentiate :math:`a x^2 - 2(p-1)x - b = 0` at the non-singular roots."""
    def gradient(point):
        p, a, b = point
        if a == 0.:
            x = b / (2 * (1 - p))
        elif b == 0.:
            x = max(0., 2 * (p - 1) / a)
        else:
            x = np.sqrt(b / a)
        return np.array([2 * x, -x**2, 1.]) / (2 * (a * x - p + 1))

    points = np.array([[2., 2., 0.], [.5, 2., 0.], [-2., 0., 2.], [1., 2., 8.]])
    check_boundary_autodiff(BoundaryADCase(
        "GIG mode", lambda x: GIG(*x).mode(), points, gradient,
    ))
    assert jax.grad(lambda a: GIG(1., a, 0.).mode())(2.) == 0.
    assert jnp.isposinf(jax.grad(lambda b: GIG(1., 2., b).mode())(0.))


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_mode_extreme_derivatives():
    for differentiate in (jax.jacfwd, jax.jacrev):
        derivative = differentiate(lambda x: GIG(*x).mode())
        for rate in (1e-200, 1e200):
            actual = derivative(jnp.array([1., rate, rate]))
            np.testing.assert_allclose(rate * actual, [1., -.5, .5], rtol=1e-14, atol=0.)


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_cdf_ppf_faces_and_limits():
    q = np.array([.05, .25, .5, .75, .95])

    @jax.jit
    def evaluate(params, x):
        law = GIG(*params)
        return law.cdf(x), law.ppf(q)

    for p in (.5, 1., -.5, -1., 20.):
        reference = stats.gamma(p) if p > 0 else stats.invgamma(-p)
        x = reference.ppf(q)
        rates = _neighbors(5e-21) if p == 20. else (1e-30,)
        for t in (0., *rates):
            params = (p, 2., t) if p > 0 else (p, t, 2.)
            cdf, ppf = evaluate(jnp.array(params), x)
            tol = 1e-10 if t == 0. else 1e-7
            np.testing.assert_allclose(cdf, q, rtol=tol, atol=0.)
            np.testing.assert_allclose(ppf, x, rtol=tol, atol=0.)


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_cdf_ppf_inward_derivatives():
    """Compare with the truncated reciprocal moment and the implicit quantile slope."""
    def evaluate(c, p, rate, x, q):
        law = GIG(p, jnp.where(p > 0, rate, c), jnp.where(p > 0, c, rate))
        return jnp.stack((law.cdf(x), law.ppf(q)))

    points = [(2., 2., 1., 1. - 2. / np.e), (-2., 2., 1., 2. / np.e)]
    expected = [(-.5 / np.e, .5), (.5 / np.e, -.5)]
    shapes = np.array([.5, *_neighbors(1.), 1.5, 3.5])
    for p in np.concatenate((shapes, -shapes)):
        family = stats.gamma if p > 0 else stats.invgamma
        scale = .5 if p > 0 else 2.
        ref = family(abs(p), scale=scale)
        x = .75
        q = ref.cdf(x)
        if abs(p) > 1.:
            shifted = family(abs(p) - 1., scale=scale)
            slope = (q - shifted.cdf(x)) / (abs(p) - 1.)
        else:
            slope = -np.copysign(np.inf, p)
        points.append((p, 4., x, q))
        expected.append((slope, -slope / ref.pdf(x)))

    inputs = jnp.asarray(points).T
    for derivative in (jax.jacfwd, jax.jacrev):
        batch = jax.jit(jax.vmap(derivative(evaluate), in_axes=(None, 0, 0, 0, 0)))
        np.testing.assert_allclose(batch(0., *inputs), expected, rtol=2e-12, atol=0.)

    for point, slope in zip(points[:2], expected[:2], strict=True):
        assert_boundary_rate_limit(
            lambda t, point=point: evaluate(t[0], *point), [0.], 0, slope,
            (1e-4, 1e-5, 1e-6), rtol=2e-3, atol=0.,
        )


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_cdf_ppf_inward_curvature():
    """At shape three, use the first two truncated moments at unit argument."""
    def evaluate(c, p, q):
        law = GIG(p, jnp.where(p > 0, 2., c), jnp.where(p > 0, c, 2.))
        return jnp.stack((law.cdf(1.), law.ppf(q)))

    p = np.array([3., -3., 2., -2., 1.5, -1.5])
    q = np.where(p > 0, stats.gamma.cdf(1., abs(p)), stats.invgamma.cdf(1., abs(p)))
    expected = [(1. / (8. * np.e), -3. / 16.), (-1. / (8. * np.e), 5. / 16.)]
    expected += [(np.inf, -np.inf), (-np.inf, np.inf)] * 2
    for differentiate in (jax.hessian, lambda f: jax.jacrev(jax.jacfwd(f))):
        batch = jax.jit(jax.vmap(differentiate(evaluate), in_axes=(None, 0, 0)))
        np.testing.assert_allclose(batch(0., p, q), expected, rtol=2e-12, atol=0.)


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_cdf_ppf_face_projections():
    """A pole in the inward direction must not affect differentiation along a face."""
    def along(t, p, x):
        r, z = t
        law = GIG(p, jnp.where(p > 0, 2. * r / x, 0.), jnp.where(p < 0, 2. * r * x, 0.))
        cdf = law.cdf(jnp.array([0., x * z, jnp.inf]))
        median = law.ppf(jnp.array([0., .5 * z, 1.]))[1] / x
        return jnp.append(cdf, median)

    points = [(p, x) for p in (.5, -.5, 3., -3.) for x in (1e-200, 1., 1e200)]
    expected = []
    for p, _ in points:
        ref = stats.gamma(p) if p > 0 else stats.invgamma(-p)
        sign = np.sign(p)
        density, median = ref.pdf(1.), ref.ppf(.5)
        expected.append([[0., 0.], [sign * density, density], [0., 0.],
                         [-sign * median, .5 / ref.pdf(median)]])
    for derivative in (jax.jacfwd, jax.jacrev):
        batch = jax.jit(jax.vmap(derivative(along), in_axes=(None, 0, 0)))
        np.testing.assert_allclose(batch(jnp.ones(2), *jnp.asarray(points).T), expected, rtol=2e-12, atol=0.)


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_face_cdf_extreme_tails():
    """Curvature may be representable even when both the CDF and its slope underflow."""
    xs = jnp.array([1e-310, 3e-308, 1e-305, 1e-200])
    np.testing.assert_array_equal(GIG(3., 2., 0.).cdf(xs), np.zeros(4))
    assert GIG(2.125, 2., 0.).cdf(3e-308) == 0.
    assert GIG(-3., 0., 2.).cdf(1e308) == 1.
    np.testing.assert_allclose(GIG(.5, 2., 0.).cdf(1e-310), 2e-155 / np.sqrt(np.pi), rtol=2e-12)
    np.testing.assert_allclose(GIG(3., 1e308, 0.).cdf(1e-310), stats.gamma.cdf(.005, 3.), rtol=2e-12)

    def probability(b, h, x):
        return GIG(h, 2., b).cdf(x)

    for derivative in (jax.hessian, lambda f: jax.jacrev(jax.jacfwd(f))):
        second = jax.jit(derivative(probability))
        assert second(0., 5., 1e308) == 0.
        for h, x in [(3., 1e-200), (2.01, 1e-310), (2.01, 1e-305), (2.125, 3e-308)]:
            expected = stats.gamma.pdf(x, h - 1.) / (4. * (h - 1.) * (h - 2.))
            np.testing.assert_allclose(second(0., h, x), expected, rtol=2e-12, atol=0.)


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_cdf_ppf_exponential_curvature():
    """At shape one the CDF and quantile both have nonzero curvature even near zero."""
    law = GIG(1., 4., 0.)
    x = jnp.array([1e-310, 1e-200, 1e-20, .1])
    q = x[1:]
    for derivative in (jax.hessian, lambda f: jax.jacrev(jax.jacfwd(f))):
        d2f = jax.jit(jax.vmap(derivative(law.cdf)))(x)
        d2q = jax.jit(jax.vmap(derivative(law.ppf)))(q)
        np.testing.assert_allclose(d2f, -4. * np.exp(-2. * x), rtol=2e-12, atol=0.)
        np.testing.assert_allclose(d2q, .5 / (1. - q)**2, rtol=2e-12, atol=0.)


def _gig_probability_hessians(p, rate, x):
    """Integrate centered score products and differentiate the quantile identity."""
    side = np.sign(p)
    h = abs(p)
    ref = stats.gamma(h, scale=1. / rate) if p > 0 else stats.invgamma(h, scale=rate)
    q, density = ref.cdf(x), ref.pdf(x)

    def score(t):
        return np.array([t, -np.exp(side * t), -.5 * np.exp(-side * t)])

    def integrand(t):
        weight = np.exp(p * t - rate * np.exp(side * t) + h * np.log(rate) - gammaln(h))
        s = np.r_[1., score(t)]
        return weight * np.outer(s, s)

    left = quad_vec(integrand, -80., np.log(x), epsrel=1e-13)[0]
    total = left + quad_vec(integrand, np.log(x), 80., epsrel=1e-13)[0]
    centered = left - q * total
    mean, grad = total[0, 1:], centered[0, 1:]
    hf = np.empty((4, 4))
    hf[:3, :3] = centered[1:, 1:] - np.outer(mean, grad) - np.outer(grad, mean)
    hf[:3, 3] = hf[3, :3] = density * (score(np.log(x)) - mean)
    hf[3, 3] = density * (p - 1. - side * rate * x**side) / x
    jac = np.eye(4)
    jac[3] = np.r_[-grad, 1.] / density
    return q, hf, -jac.T @ hf @ jac / density


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_face_probability_hessians():
    """Check the two orders of each mixed derivative against independent integrals."""
    def evaluate(params, q_shift):
        p, rate, c, x = params
        law = GIG(p, jnp.where(p > 0, 2. * rate, c), jnp.where(p > 0, c, 2. * rate))
        return jnp.stack((law.cdf(x), law.ppf(x + q_shift)))

    points = [
        (2.5, .75, 2.), (-2.5, .75, .5), (3., 1., 1.), (-3., 1., 1.),
        (4.25, 2., 1.5), (-4.25, 2., .6),
    ]
    inputs, offsets, expected = [], [], []
    for p, r, x in points:
        q, hf, hq = _gig_probability_hessians(p, r, x)
        inputs.append([p, r, 0., x])
        offsets.append(q - x)
        expected.append([hf, hq])
    for derivative in (jax.hessian, lambda f: jax.jacrev(jax.jacfwd(f))):
        batch = jax.jit(jax.vmap(derivative(evaluate)))
        np.testing.assert_allclose(batch(jnp.asarray(inputs), jnp.asarray(offsets)),
                                   expected, rtol=3e-11, atol=2e-12)


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_half_order_quantiles():
    """Use the inverse Gaussian CDF where the positive rate still affects the answer."""
    a, b = 1e-8, 2.
    x = np.array([.5, 1., 2., 10.])
    t, s = np.sqrt(a * x), np.sqrt(b / x)
    q = ndtr(t - s) + np.exp(2 * np.sqrt(a * b)) * ndtr(-t - s)
    for law, values, probabilities in ((GIG(-.5, a, b), x, q), (GIG(.5, b, a), 1. / x, 1. - q)):
        np.testing.assert_allclose(law.cdf(values), probabilities, rtol=1e-8, atol=0.)
        np.testing.assert_allclose(law.ppf(probabilities), values, rtol=1e-8, atol=0.)


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_invalid_evaluation():
    points = jnp.array([
        [2., -1., 1.], [-2., 1., -1.], [2., 0., 1.], [-2., 1., 0.],
        [0., 0., 0.], [jnp.inf, 1., 1.], [1., jnp.nan, 1.], [1., 1., jnp.inf],
    ])

    def evaluate(params):
        law = GIG(*params)
        return jnp.array([law.mode(), law.cdf(0.), law.cdf(1.), law.ppf(.5)])

    assert jnp.isnan(jax.jit(jax.vmap(evaluate))(points)).all()


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_invalid_quadrature():
    with pytest.raises(eqx.EquinoxRuntimeError, match="GIG"):
        GIG(-1., 1., 0.).quadrature()


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_density_power_domain():
    assert jnp.isnan(GIG(0., 2., 0.).log_density_power(.75))
    assert jnp.isposinf(GIG(.5, 2., 0.).log_density_power(2.))
    assert GIG(1e-20, 2., 0.).log_density_power(1.) == 0.


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_density_domain():
    """A shape lost in the natural-coordinate shift still defines a Gamma law."""
    law = GIG(1e-20, 2., 0.)
    np.testing.assert_allclose(law.log_prob(1.), stats.gamma.logpdf(1., 1e-20), rtol=1e-13)
    for x in (0., 1.):
        assert jnp.isnan(GIG(0., 2., 0.).log_prob(x))
    assert jnp.isnan(GIG._log_partition_diff(1., 2., 3., 0., np.inf, 0.))


@pytest.mark.contract
@pytest.mark.boundary
@pytest.mark.parametrize("method", ["devroye", "pinv", "scipy"])
def test_gig_sampling_boundaries(method):
    for params in [(np.inf, 1., 1.), (np.nan, 1., 1.), (2., 0., 1.), (2., 1., -1.)]:
        assert jnp.isnan(GIG(*params).rvs(16, method=method)).all()
    for params in [(2., 2., 0.), (-2., 0., 2.)]:
        draws = GIG(*params).rvs(16, method=method)
        assert jnp.all(jnp.isfinite(draws) & (draws > 0))


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_pinv_warm_sampling():
    law = GIG(1., 1., 1.)
    n = jnp.array(8)
    reference = law.rvs(8, method="pinv")
    with jax.no_tracing():
        actual = law.rvs(n, method="pinv")
    np.testing.assert_array_equal(actual, reference)


@pytest.mark.contract
@pytest.mark.boundary
@pytest.mark.parametrize("method", ["devroye", "pinv", "scipy"])
def test_gig_sampling_extreme_rates(method):
    def sample(a, b):
        return np.asarray(GIG(2., a, b).rvs(128, method=method))

    unit = sample(1., 1.)
    for scale in (1e-200, 1e200):
        np.testing.assert_allclose(sample(1. / scale, scale) / scale, unit, rtol=1e-12, atol=0.)
    np.testing.assert_allclose(sample(1e200, 4e200), 2., rtol=1e-12, atol=0.)
    draws = sample(1e-200, 1e-200) * 1e-200
    np.testing.assert_allclose(np.mean(draws), 4., rtol=.3, atol=0.)


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_supported_rates():
    """Preserve zero and every normal rate down to the smallest float64 normal."""
    rates = np.array([0., *_NORMAL])

    def construct(t):
        """Read the stored rate before a conversion can halve it."""
        return jnp.array([GIG(-3., t, 1.).a, GIG(3., 1., t).b])

    expected = np.column_stack([rates, rates])
    np.testing.assert_array_equal(np.stack([construct(t) for t in rates]), expected)
    np.testing.assert_array_equal(jax.jit(jax.vmap(construct))(rates), expected)


@pytest.mark.contract
@pytest.mark.boundary
@pytest.mark.parametrize("backend", ["jax", "cpu"])
def test_gig_smallest_normal_statistics(backend):
    """At p=1/2 the reciprocal mean is sqrt(a/b) for every positive b."""
    tiny = np.finfo(float).tiny
    law = GIG(.5, 2., tiny)
    expected = np.sqrt(2. / tiny)
    np.testing.assert_allclose(law.expectation_params(backend)[1], expected, rtol=1e-12)
    np.testing.assert_allclose(law.fisher_information(backend)[1, 2], -.5 * expected, rtol=1e-12)
    face = GIG(.5, tiny, 0.)
    np.testing.assert_allclose(face.expectation_params(backend)[2], 1. / tiny, rtol=1e-12)
    with np.errstate(over="ignore"):
        fisher = face.fisher_information(backend)
    assert np.isposinf(fisher[2, 2])
    np.testing.assert_allclose(fisher[0, 2], 2. / tiny, rtol=1e-12)


@pytest.mark.contract
@pytest.mark.boundary
@pytest.mark.parametrize("backend", ["jax", "cpu"])
def test_gig_unit_order_smallest_rate(backend):
    tiny = np.finfo(float).tiny
    law = GIG(1., tiny, 2.)
    k0 = .5 * (np.log(2.) - np.log(tiny)) - np.euler_gamma
    with np.errstate(over="ignore"):
        eta = law.expectation_params(backend)
        fisher = law.fisher_information(backend)
    np.testing.assert_allclose(eta[1], tiny * k0, rtol=1e-10, atol=0.)
    np.testing.assert_allclose([fisher[1, 2], fisher[2, 1]], 1 - 2 * k0, rtol=1e-10)


@pytest.mark.contract
@pytest.mark.boundary
@pytest.mark.parametrize("backend", ["jax", "cpu"])
def test_subnormal_rate_rejected(backend):
    """Pass an unmodified subnormal to the batch API on each backend."""
    rates = np.array([np.nextafter(0., 1.)])
    batch = (np.array([-3.]), rates, np.ones_like(rates))
    with pytest.raises((ValueError, eqx.EquinoxRuntimeError, jax.errors.JaxRuntimeError)):
        if backend == "jax":
            jax.jit(GIG.expectation_params_batch)(*batch).block_until_ready()
        else:
            GIG.expectation_params_batch(*batch, backend="cpu").block_until_ready()


@pytest.mark.contract
@pytest.mark.boundary
def test_subnormal_mapped_cpu_batch():
    def moments(b):
        return GIG.expectation_params_batch(3., 2., b, backend="cpu")

    with jax.default_device(jax.devices("cpu")[0]):
        batch = jax.jit(jax.vmap(moments))
        valid = np.array([0., 1.])
        np.testing.assert_allclose(batch(valid), moments(valid), rtol=1e-12, atol=1e-14)
        with pytest.raises((ValueError, jax.errors.JaxRuntimeError), match="subnormal"):
            batch(np.array([0., np.nextafter(0., 1.)])).block_until_ready()


@pytest.mark.contract
@pytest.mark.boundary
@pytest.mark.parametrize("traced", [False, True], ids=["eager", "jit"])
def test_subnormal_constructor(traced):
    """Require the public constructor to reject rates just below the normal range."""
    rate = np.nextafter(np.finfo(float).tiny, 0.)
    construct = jax.jit(GIG) if traced else GIG
    with pytest.raises((ValueError, eqx.EquinoxRuntimeError, jax.errors.JaxRuntimeError)):
        jax.block_until_ready(construct(-3., rate, 1.))


@pytest.mark.contract
@pytest.mark.boundary
@pytest.mark.parametrize("construct", [
    lambda t: GIG(3., 1., t).b,
    lambda t: Gamma(2., t).beta,
    lambda t: InverseGamma(2., t).beta,
    lambda t: InverseGaussian(1., t).lam,
    lambda t: GIG.expectation_params_batch(3., 1., t),
], ids=["gig-b", "gamma", "inverse-gamma", "inverse-gaussian", "batch-b"])
def test_subnormal_mixed_batch(construct):
    rates = np.array([1., np.nextafter(0., 1.), np.finfo(float).tiny])
    with pytest.raises(ValueError, match="subnormal"):
        construct(rates[1])
    with pytest.raises(jax.errors.JaxRuntimeError, match="subnormal"):
        jax.jit(jax.vmap(construct))(rates).block_until_ready()


@pytest.mark.contract
@pytest.mark.boundary
def test_subnormal_natural_rates():
    for sign in (-1., 1.):
        theta = np.array([2., sign * np.nextafter(0., 1.), -1.])
        for construct in (GIG.from_natural, jax.jit(GIG.from_natural)):
            with pytest.raises((ValueError, eqx.EquinoxRuntimeError, jax.errors.JaxRuntimeError),
                               match="GIG.from_natural"):
                jax.block_until_ready(construct(theta))


@pytest.mark.contract
@pytest.mark.boundary
def test_factor_constructor_diagonal():
    def construct(D):
        return FactorGeneralizedHyperbolic.from_classical(
            mu=jnp.zeros(2), gamma=jnp.zeros(2), F=jnp.ones((2, 1)), D=D, p=1., a=2., b=1.).D

    tiny = np.finfo(float).tiny
    for evaluate in (construct, jax.jit(construct)):
        valid = np.array([tiny, FACTOR_FIT_D_MIN / 2])
        np.testing.assert_array_equal(evaluate(valid), valid)
        for bad in (0., -1., np.nan, np.inf, np.nextafter(tiny, 0.)):
            with pytest.raises((ValueError, jax.errors.JaxRuntimeError), match="diagonal"):
                evaluate(np.array([1., bad])).block_until_ready()


@pytest.mark.contract
@pytest.mark.boundary
@pytest.mark.parametrize("replace", [False, True])
@pytest.mark.parametrize("diagonal", [[1., -1.], [1.]])
def test_factor_diagonal_validation_at_mean(replace, diagonal):
    def construct(D):
        return FactorVarianceGamma.from_classical(
            mu=jnp.zeros(2), gamma=jnp.zeros(2), F=jnp.ones((2, 1)), D=D, alpha=2., beta=1.)

    model = construct(jnp.ones(2))

    def mean(D):
        return (model.replace(D=D) if replace else construct(D)).mean()

    for evaluate in (mean, jax.jit(mean)):
        with pytest.raises((ValueError, jax.errors.JaxRuntimeError), match="diagonal"):
            jax.block_until_ready(evaluate(jnp.array(diagonal)))


@pytest.mark.contract
@pytest.mark.boundary
def test_factor_mstep_diagonal_bound():
    """BC3 constrains a fitted residual diagonal only where the bound binds."""
    stats = FactorMixtureStats(
        E_inv_Y=2., E_Y=1., E_log_Y=-.25, E_X=jnp.zeros(2), E_X_inv_Y=jnp.zeros(2),
        E_XXT_inv_Y=jnp.diag(jnp.array([FACTOR_FIT_D_MIN / 2., FACTOR_FIT_D_MIN * 2.])),
        E_XZT_inv_sqrtY=jnp.zeros((2, 1)), E_Z_inv_sqrtY=jnp.zeros(1),
        E_Z_sqrtY=jnp.zeros(1), E_ZZT=jnp.eye(1),
    )
    *_, diagonal = FactorNormalMixture._mstep_factor_params(stats)
    np.testing.assert_array_equal(diagonal, [FACTOR_FIT_D_MIN, FACTOR_FIT_D_MIN * 2.])


@pytest.mark.contract
@pytest.mark.boundary
@pytest.mark.parametrize("backend", ["cpu", "jax"])
def test_gig_posterior_batch(backend):
    """Check the half-order and logarithmic conditional means at a positive rate."""
    t = 1e-32
    z = np.sqrt(t)
    p = np.array([-.5, -1.])
    expected = [1. / z, kve(0, z) / (z * kve(1, z))]
    batch = (p, np.full_like(p, t), np.ones_like(p))
    if backend == "cpu":
        eta = GIG.expectation_params_batch(*batch, backend="cpu")
    else:
        eta = jax.jit(GIG.expectation_params_batch)(*batch)
    np.testing.assert_allclose(eta[:, 2], expected, rtol=1e-8, atol=0.)


@pytest.mark.contract
@pytest.mark.boundary
@pytest.mark.parametrize("backend", ["jax", "cpu"])
def test_gig_off_domain(backend):
    """Finite excluded parameters have infinite partition and undefined moments and Fisher."""
    theta = np.array([[-3., -.5, .05], [-1., -.5, 0.], [-1., 0., -.5], [-1., 0., 0.]])
    if backend == "cpu":
        triad = (GIG._log_partition_cpu, GIG._grad_log_partition_cpu, GIG._hessian_log_partition_cpu)
    else:
        triad = (GIG._log_partition_from_theta, GIG._grad_log_partition, GIG._hessian_log_partition)
    with np.errstate(over="ignore", invalid="ignore"):
        psi, eta, fisher = (np.stack([f(t) for t in theta]) for f in triad)
    assert np.isposinf(psi).all()
    assert np.isnan(eta).all()
    assert np.isnan(fisher).all()


@pytest.mark.contract
@pytest.mark.boundary
def test_gh_face_rescaling():
    """Identity rescaling must preserve the face, determinant and marginal density."""
    model = GeneralizedHyperbolic.from_classical(
        mu=jnp.zeros(1), gamma=jnp.zeros(1), sigma=jnp.eye(1), p=1., a=2., b=0.)
    result = model.regularize_det_sigma_one()
    np.testing.assert_array_equal([result.a, result.b], [2., 0.])
    np.testing.assert_allclose(result.log_det_sigma(), 0., rtol=0., atol=1e-14)
    np.testing.assert_allclose(result.log_prob(jnp.zeros(1)), -.5 * np.log(2.), rtol=1e-12, atol=0.)


@pytest.mark.contract
@pytest.mark.boundary
@pytest.mark.parametrize("family,dispersion", [
    (GeneralizedHyperbolic, dict(sigma=jnp.array([[4.]]))),
    (FactorGeneralizedHyperbolic, dict(F=jnp.ones((1, 1)), D=jnp.array([3.]))),
])
@pytest.mark.parametrize("p,a,b", [
    (2., 2., 0.), (-2., 0., 2.),
    (2., 2. * GIG_FIT_RATE_MIN, 0.), (-2., 0., GIG_FIT_RATE_MAX / 2.),
])
def test_gh_exact_face_regularization(family, dispersion, p, a, b):
    """Only the determinant target is attainable on an exact face."""
    model = family.from_classical(mu=jnp.array([1.]), gamma=jnp.array([.5]),
                                  p=p, a=a, b=b, **dispersion)
    assert eqx.tree_equal(model.regularize_a_eq_b(), model)
    assert eqx.tree_equal(jax.jit(family.regularize_a_eq_b)(model), model)

    result = model.regularize_det_sigma_one()
    np.testing.assert_allclose([result.a, result.b], [a / 4., b * 4.], rtol=1e-12, atol=0.)
    np.testing.assert_allclose(result.log_det_sigma(), 0., rtol=0., atol=1e-14)
    x = jnp.array([2.])
    expected = model.log_prob(x)
    assert np.isfinite(expected)
    np.testing.assert_allclose(result.log_prob(x), expected, rtol=1e-12, atol=0.)


@pytest.mark.contract
@pytest.mark.boundary
def test_factor_rescaling():
    """The scaled positive diagonal can lie below the factor M-step bound."""
    model = FactorGeneralizedHyperbolic.from_classical(
        mu=jnp.zeros(2), gamma=jnp.zeros(2), F=jnp.array([[0.], [1.]]),
        D=jnp.array([1e-8, 1e12]), p=1., a=1., b=1.)
    result = model.regularize_det_sigma_one()
    scale = np.sqrt(1e-8 * (1e12 + 1.))
    np.testing.assert_allclose(result.D, model.D / scale, rtol=1e-12, atol=0.)
    np.testing.assert_allclose(result.log_det_sigma(), 0., rtol=0., atol=1e-13)
    np.testing.assert_allclose(result.log_prob(jnp.zeros(2)), model.log_prob(jnp.zeros(2)),
                               rtol=1e-12, atol=1e-12)


def _check_natural_derivatives(family, points, oracle):
    """Compare both triads and natural-coordinate AD with independent statistics."""
    def partition(theta):
        return family.from_natural(theta).log_partition()

    def expectation(theta):
        return family.from_natural(theta).expectation_params()

    def eta(theta):
        return oracle(theta)[0]

    def fisher(theta):
        return oracle(theta)[1]

    for theta in points:
        model = family.from_natural(theta)
        for backend in ("jax", "cpu"):
            np.testing.assert_allclose(model.expectation_params(backend), eta(theta), rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(model.fisher_information(backend), fisher(theta), rtol=1e-10, atol=1e-12)
    check_boundary_autodiff(BoundaryADCase(
        f"{family.__name__} partition", partition, points, eta, hessian=fisher,
    ))
    check_boundary_autodiff(BoundaryADCase(
        f"{family.__name__} expectations", expectation, points, fisher,
        directions=(np.arange(1., points.shape[1] + 1.),),
        projections=(np.linspace(-1., 1., points.shape[1]),),
    ))


@pytest.mark.contract
@pytest.mark.boundary
@pytest.mark.parametrize("family", [Gamma, InverseGamma])
def test_restricted_face_autodiff(family):
    """Restricted derivatives stay finite even when an ambient moment diverges."""
    inverse = family is InverseGamma

    def oracle(theta):
        alpha, beta = (-theta[1] - 1., theta[0]) if inverse else (theta[0] + 1., -theta[1])
        eta = np.array([digamma(alpha) - np.log(beta), alpha / beta])
        fisher = np.array([[polygamma(1, alpha), 1. / beta], [1. / beta, alpha / beta**2]])
        return (-eta[::-1], fisher[::-1, ::-1]) if inverse else (eta, fisher)

    points = np.stack([family(alpha, 1.5).natural_params() for alpha in (.5, 1., 4.)])
    _check_natural_derivatives(family, points, oracle)


@pytest.mark.contract
@pytest.mark.boundary
def test_inverse_gaussian_autodiff():
    def oracle(theta):
        a, b = -2 * theta
        mu = np.sqrt(b / a)
        return np.array([mu, 1 / mu + 1 / b]), np.array([
            [mu**3 / b, -mu / b], [-mu / b, (2 / b + 1 / mu) / b],
        ])

    points = np.array([[-.5, -2.], [-2e-32, -.5e-32]])
    _check_natural_derivatives(InverseGaussian, points, oracle)


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_interior_autodiff():
    r"""Integrate the sufficient statistics in log space at :math:`a=b=2`."""
    def statistics(p):
        def integrand(t):
            terms = np.array([1., t, np.exp(-t), np.exp(t)])
            return np.outer(terms, terms) * np.exp(p * t - 2. * np.cosh(t))

        moments, _ = quad_vec(integrand, -6., 6., epsabs=1e-14, epsrel=1e-13)
        moments /= moments[0, 0]
        eta = moments[0, 1:]
        return eta, moments[1:, 1:] - np.outer(eta, eta)

    reference = {p - 1.: statistics(p) for p in (-.5, 0., .5)}
    points = np.array([[order, -1., -1.] for order in reference])
    _check_natural_derivatives(GIG, points, lambda theta: reference[theta[0]])


def _gig_face_derivatives(p):
    r"""Transform the unit-rate Gamma statistics from :math:`\theta` to :math:`(p,a,b)`."""
    shape = abs(p)
    reciprocal = 1. / (shape - 1.)
    eta = np.array([digamma(shape), reciprocal, shape])
    fisher = np.array([
        [polygamma(1, shape), -reciprocal**2, 1.],
        [-reciprocal**2, reciprocal**2 / (shape - 2.), -reciprocal],
        [1., -reciprocal, shape],
    ])
    if p < 0.:
        invert = np.array([[-1., 0., 0.], [0., 0., 1.], [0., 1., 0.]])
        eta = invert @ eta
        fisher = invert @ fisher @ invert.T
    coordinates = np.array([[1., 0., 0.], [0., 0., -.5], [0., -.5, 0.]])
    return eta @ coordinates, fisher @ coordinates


def _gig_face_law(h, rate, normal, sign):
    """Use the same shape and rate coordinates for a Gamma law and its reciprocal."""
    return GIG(h, rate, normal) if sign > 0 else GIG(-h, normal, rate)


@pytest.mark.contract
@pytest.mark.boundary
@pytest.mark.parametrize("backend", ["jax", "cpu"])
@pytest.mark.parametrize("sign", [1, -1], ids=["gamma", "inverse-gamma"])
def test_gig_face_smallest_normal_moments(sign, backend):
    tiny = np.finfo(float).tiny
    i = 2 if sign > 0 else 1
    law = _gig_face_law(tiny, 2., 0., sign)
    with np.errstate(over="ignore"):
        eta = law.expectation_params(backend)
        fisher = law.fisher_information(backend)
    np.testing.assert_array_equal([eta[i], fisher[i, i]], [tiny, tiny])


@pytest.mark.contract
@pytest.mark.boundary
@pytest.mark.parametrize("backend", ["jax", "cpu"])
@pytest.mark.parametrize("sign", [1, -1], ids=["gamma", "inverse-gamma"])
def test_gig_face_large_shape_and_rate(sign, backend):
    i = 2 if sign > 0 else 1
    law = _gig_face_law(1e308, 1e308, 0., sign)
    with np.errstate(over="ignore", invalid="ignore"):
        eta = law.expectation_params(backend)
        fisher = law.fisher_information(backend)
    np.testing.assert_allclose([eta[i], eta[3 - i], fisher[i, i]], [2., .5, 4e-308],
                               rtol=1e-12, atol=0.)


@pytest.mark.contract
@pytest.mark.boundary
@pytest.mark.parametrize("backend", ["jax", "cpu"])
@pytest.mark.parametrize("sign", [1, -1], ids=["gamma", "inverse-gamma"])
def test_gig_face_small_reciprocal_fisher(sign, backend):
    tiny = np.finfo(float).tiny
    i = 1 if sign > 0 else 2
    law = _gig_face_law(2.25, 1.25 * np.sqrt(tiny), 0., sign)
    with np.errstate(over="ignore"):
        fisher = law.fisher_information(backend)
    np.testing.assert_allclose(fisher[i, i], tiny, rtol=1e-12, atol=0.)
    law = _gig_face_law(1.625, tiny, 0., sign)
    with np.errstate(over="ignore"):
        fisher = law.fisher_information(backend)
    np.testing.assert_allclose(fisher[0, i], -sign * 1.28 * tiny, rtol=1e-12, atol=0.)


@pytest.mark.contract
@pytest.mark.boundary
@pytest.mark.parametrize("sign", [1, -1], ids=["gamma", "inverse-gamma"])
def test_gig_pole_hessians(sign):
    """Differentiate along the face, then take the inward derivative where finite."""
    q = sign * .2

    def values(face, normal):
        law = _gig_face_law(*face, normal, sign)
        diff = GIG._log_partition_diff(law.p, law.a, law.b, .2, 0., 0.)
        return jnp.array([law.log_partition(), diff, law.raw_moment(.2)])

    along = jax.jit(jax.hessian(values))
    mixed = jax.jit(jax.jacfwd(jax.jacrev(values), argnums=1))
    inward = jax.jit(jax.jacfwd(values, argnums=1))
    for h in (.5, 1., 1.5, 2.):
        face = jnp.array([h, 2.])
        g = h + q
        m = np.exp(gammaln(g) - gammaln(h))
        d = digamma(g) - digamma(h)
        curvature = polygamma(1, g) - polygamma(1, h)
        expected = np.array([
            [[polygamma(1, h), -.5], [-.5, h / 4]],
            [[curvature, 0.], [0., q / 4]],
            [[curvature + d**2, -q * d / 2], [-q * d / 2, q * (q + 1) / 4]],
        ])
        expected[2] *= m
        np.testing.assert_allclose(along(face, 0.), expected, rtol=1e-11, atol=1e-13)
        if h <= 1:
            np.testing.assert_array_equal(inward(face, 0.), [-np.inf, sign * np.inf, sign * np.inf])
        else:
            u = 1 / (h - 1)
            slope = q * u / (2 * (g - 1))
            cross = -slope * (u + 1 / (g - 1))
            expected = [[u**2 / 2, -u / 4], [cross, slope / 2],
                        [m * (cross + d * slope), m * (1 - q) * slope / 2]]
            np.testing.assert_allclose(mixed(face, 0.), expected, rtol=1e-11, atol=1e-13)


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_pole_fisher():
    """Check the explicit natural-coordinate limits, including the divergent entries."""
    for h in (.5, 1., 1.5, 2.):
        u = 1 / (h - 1) if h > 1 else np.inf
        gamma = np.array([[polygamma(1, h), -u**2, 1.], [-u**2, np.inf, -u], [1., -u, h]])
        signs = np.array([-1., 1., 1.])
        inverse = (gamma * signs * signs[:, None])[[0, 2, 1]][:, [0, 2, 1]]
        for law, reference in ((GIG(h, 2., 0.), gamma), (GIG(-h, 0., 2.), inverse)):
            for backend in ("jax", "cpu"):
                np.testing.assert_allclose(law.fisher_information(backend), reference,
                                           rtol=1e-11, atol=1e-13, equal_nan=False)


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_half_order_inward_limit():
    r"""On either face the log-partition increment is :math:`-\sqrt{2b}` for inward step :math:`b`."""
    def partition(b):
        return jnp.array([GIG(.5, 2., b).log_partition(), GIG(-.5, b, 2.).log_partition()])

    rates = jnp.array([1e-8, 1e-16, 1e-24, 1e-28])
    slope = jax.jacfwd(partition)
    np.testing.assert_array_equal(slope(0.), [-np.inf, -np.inf])
    for derivative, expected in ((slope, -(2 * rates)**-.5), (jax.jacfwd(slope), (2 * rates)**-1.5)):
        actual = jax.jit(jax.vmap(derivative))(rates)
        np.testing.assert_allclose(actual, np.column_stack((expected, expected)), rtol=1e-11)


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_nonfinite_moment_order():
    assert jnp.isnan(GIG(2., 1., 1.).raw_moment(float("nan")))
    orders = jnp.array([0., 1., jnp.nan, jnp.inf, -jnp.inf])
    actual = InverseGamma(1., 1.).to_gig().raw_moments(orders)
    np.testing.assert_array_equal(actual, [1., np.inf, np.nan, np.nan, np.nan])


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_raw_moment_mixed_rate_limit():
    r"""At shape one, :math:`\partial_b\partial_a E[X]=-\partial_b\mathrm{Var}(X)/2\to-1/4`."""
    def moment(a, b, k):
        return GIG(1., a, b).raw_moment(k)

    mixed = jax.jit(jax.grad(jax.grad(moment), argnums=1))
    np.testing.assert_allclose(mixed(2., 1e-16, 1.), -.25, rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(mixed(2., 0., 0.), 0., rtol=0., atol=1e-13)


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_raw_moment_order_at_pole():
    """The order derivative stays finite beside a signed divergent rate derivative."""
    def moment(b, k):
        return GIG(.5, 2., b).raw_moment(k)

    orders = jnp.array([.2, -.2, 0.])
    rate, order = jax.jit(jax.vmap(jax.grad(moment, (0, 1)), (None, 0)))(0., orders)
    g = .5 + np.asarray(orders)
    np.testing.assert_array_equal(rate, [np.inf, -np.inf, 0.])
    np.testing.assert_allclose(order, np.exp(gammaln(g) - gammaln(.5)) * digamma(g), rtol=1e-11)

    def along(x):
        return GIG(x[0], x[1], 0.).raw_moment(x[2])

    mixed = jax.hessian(along)(jnp.array([1., 2., 0.]))
    np.testing.assert_allclose(mixed[:2, 2], [polygamma(1, 1.), -.5], rtol=1e-11)
    np.testing.assert_allclose(mixed, mixed.T, rtol=1e-11, atol=1e-13)


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_partition_projection_range():
    """Shape projections stay finite even when the rate derivative diverges."""
    def shape(p):
        return GIG(p, 2., 0.).log_partition()

    def projections(p, scale):
        _, push = jax.jvp(shape, (p,), (scale,))
        pull = jax.grad(lambda x: scale * shape(x))(p)
        return push, pull

    for project in (projections, jax.jit(projections)):
        for p in (.5, 4.):
            for scale in (-3., 0., 1e-8, 2.):
                np.testing.assert_allclose(project(p, scale), scale * digamma(p), rtol=1e-12)


@pytest.mark.contract
@pytest.mark.boundary
@pytest.mark.parametrize("p", [4., -4.], ids=["gamma", "inverse-gamma"])
@pytest.mark.parametrize("observable", ["log_partition", "expectation_params", "mean", "log_prob"])
def test_gig_face_autodiff(p, observable):
    """Each observable must retain the normal derivative as well as both tangential derivatives."""
    point = [p, 2., 0.] if p > 0. else [p, 0., 2.]
    partition, expectation = _gig_face_derivatives(p)
    expected = {
        "log_partition": partition,
        "expectation_params": expectation,
        "mean": expectation[2],
        "log_prob": np.array([0., -.5, -.5]) - partition,
    }

    def value(params):
        law = GIG(*params)
        return law.log_prob(1.) if observable == "log_prob" else getattr(law, observable)()

    check_boundary_autodiff(BoundaryADCase(
        f"GIG {observable}", value, np.array([point]), lambda _: expected[observable],
    ))


@pytest.mark.contract
@pytest.mark.boundary
@pytest.mark.parametrize(("point", "gradient"), [
    pytest.param([4., 2., 0.], [1., -4., 0.], id="gamma"),
    pytest.param([1., 2., 0.], [1., -1., .5], id="gamma-threshold"),
    pytest.param([-4., 0., 2.], [7. / 108., -1. / 27., 1. / 18.], id="inverse-gamma"),
    pytest.param([-4., 0., 3.], [7. / 48., -.125, 1. / 12.], id="inverse-gamma-scaled"),
])
def test_gig_variance_autodiff(point, gradient):
    r"""The Gamma variance slope vanishes for :math:`p>1` but equals :math:`1/a` at one."""
    def variance(x):
        return GIG(*x).var()

    for derivative in (jax.jacfwd(variance), jax.grad(variance)):
        np.testing.assert_allclose(derivative(jnp.array(point)), gradient, rtol=1e-10, atol=1e-12)


@pytest.mark.contract
@pytest.mark.boundary
@pytest.mark.parametrize(("p", "a"), [(4., 2.), (2.5, 1.7)])
def test_gig_face_mean_hessian(p, a):
    """Check the mixed shape and rate entries before any symmetrization."""
    point = jnp.array([p, a, 0.])
    mixed = -.5 / (p - 1)**2
    expected = np.array([[0., -2 / a**2, mixed], [-2 / a**2, 4 * p / a**3, 0.],
                         [mixed, 0., a * mixed / (2 * (p - 2))]])

    def mean(x):
        return GIG(*x).mean()

    for derivative in (jax.hessian(mean), jax.jacrev(jax.jacfwd(mean))):
        actual = derivative(point)
        np.testing.assert_allclose(actual, actual.T, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_raw_moment_derivatives():
    """Differentiate both the base law and the power on reciprocal faces."""
    def moments(x):
        return GIG(*x[:3]).raw_moments(x[3:])

    points = jnp.array([[4., 2., 0., 0., 1., 2.], [-4., 0., 2., 0., 1., 2.]])
    gamma = np.array([[0., 0., 0.], [1., -2., 1. / 6.], [9., -20., 4. / 3.]])
    inverse = np.array([[0., 0., 0.], [1. / 9., -1. / 36., 1. / 6.],
                        [5. / 36., -1. / 18., 1. / 6.]])
    orders = [np.diag([1., 4., 20.] * digamma([4., 5., 6.])),
              -np.diag([1., 1. / 3., 1. / 6.] * digamma([4., 3., 2.]))]
    expected = np.concatenate(([gamma, inverse], orders), axis=-1)
    for derivative in (jax.jacfwd, jax.jacrev):
        actual = jax.jit(jax.vmap(derivative(moments)))(points)
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-13)


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_raw_moment_projection():
    """The second moment overflows while the half-order mean has a finite scale slope."""
    def mean(b):
        return GIG(-.5, 1e-300, b).raw_moments(jnp.array([1., 2.]))[0]

    np.testing.assert_allclose(jax.grad(mean)(2.), 1e150 / np.sqrt(8.), rtol=1e-11)


@pytest.mark.contract
@pytest.mark.boundary
@pytest.mark.parametrize("sign", [1, -1], ids=["gamma", "inverse-gamma"])
def test_gig_face_partition_third_derivatives(sign):
    """Each extra inward derivative requires one more reciprocal moment."""
    def partition(face, normal):
        return _gig_face_law(*face, normal, sign).log_partition()

    once = jax.jit(jax.jacfwd(jax.hessian(partition), argnums=1))
    curvature = jax.grad(jax.grad(partition, argnums=1), argnums=1)
    twice = jax.jit(jax.grad(curvature))
    for h in (4., 2.5, 1.5):
        face = jnp.array([h, 2.])
        u = 1 / (h - 1)
        expected = [[-u**3, u**2 / 4], [u**2 / 4, 0.]]
        np.testing.assert_allclose(once(face, 0.), expected, rtol=1e-11, atol=1e-13)
        if h > 2:
            v = 1 / (h - 2)
            expected = [-u**2 * v * (2 * u + v) / 4, u**2 * v / 4]
            np.testing.assert_allclose(twice(face, 0.), expected, rtol=1e-11, atol=1e-13)
    third = jax.grad(curvature, argnums=1)
    np.testing.assert_allclose(third(jnp.array([4., 2.]), 0.), -1 / 108, rtol=1e-11)


@pytest.mark.contract
@pytest.mark.boundary
@pytest.mark.parametrize("sign", [1, -1], ids=["gamma", "inverse-gamma"])
def test_gig_expectation_pole_hessians(sign):
    """Differentiate the finite rate slope inward, including the shape-one limit."""
    def mean(face, normal):
        law = _gig_face_law(*face, normal, sign)
        return law.mean() if sign > 0 else law.expectation_params()[1]

    def reciprocal(face):
        law = _gig_face_law(*face, 0., sign)
        return jnp.array([law.expectation_params()[1 if sign > 0 else 2], law.raw_moment(-sign)])

    along = jax.jit(jax.hessian(mean))
    mixed = jax.jit(jax.jacfwd(jax.grad(mean), argnums=1))
    for h in (.5, 1., 1.5):
        expected = [[0., -.5], [-.5, h / 2]]
        np.testing.assert_allclose(along(jnp.array([h, 2.]), 0.), expected, rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(mixed(jnp.array([1., 2.]), 0.)[1], -.25, rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(mixed(jnp.array([1.5, 2.]), 0.), [-2., 0.], rtol=1e-11, atol=1e-13)
    expected = [[16., -2.], [-2., 0.]]
    actual = jax.jit(jax.hessian(reciprocal))(jnp.array([1.5, 2.]))
    np.testing.assert_allclose(actual, [expected, expected], rtol=1e-11, atol=1e-13)


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_face_fisher_derivatives():
    """The natural derivative of the Fisher matrix is the third cumulant tensor."""
    def fisher(theta):
        return GIG.from_natural(theta).fisher_information()

    points = jnp.array([[3., 0., -1.], [-5., -1., 0.]])
    gamma = np.array([
        [[polygamma(2, 4.), 2. / 27., 0.], [2. / 27., -7. / 108., 1. / 9.], [0., 1. / 9., 1.]],
        [[2. / 27., -7. / 108., 1. / 9.], [-7. / 108., 2. / 27., -1. / 9.], [1. / 9., -1. / 9., 0.]],
        [[0., 1. / 9., 1.], [1. / 9., -1. / 9., 0.], [1., 0., 8.]],
    ])
    invert = np.array([[-1., 0., 0.], [0., 0., 1.], [0., 1., 0.]])
    inverse = np.einsum("ia,jb,kc,abc->ijk", invert, invert, invert, gamma)
    for derivative in (jax.jacfwd, jax.jacrev):
        actual = jax.jit(jax.vmap(derivative(fisher)))(points)
        np.testing.assert_allclose(actual, [gamma, inverse], rtol=1e-11, atol=1e-13)
    partition = lambda t: GIG.from_natural(t).log_partition()
    third = jax.jit(jax.vmap(jax.jacfwd(jax.hessian(partition))))(points)
    np.testing.assert_allclose(third, jax.vmap(jax.jacfwd(fisher))(points), rtol=1e-11, atol=1e-13)


@pytest.mark.contract
@pytest.mark.boundary
@pytest.mark.parametrize(("point", "axis"), [([4., 2., 0.], 2), ([-4., 0., 2.], 1)])
def test_gig_inward_partition_limit(point, axis):
    r"""The leading secant error on either face is :math:`h/144` for step :math:`h`."""
    assert_boundary_rate_limit(
        lambda x: GIG(*x).log_partition(), point, axis, -1. / 6., (1e-5, 3e-6, 1e-6),
        rtol=5e-7, atol=0.,
    )


@pytest.mark.contract
@pytest.mark.boundary
def test_half_order_partition_autodiff():
    r"""At :math:`p=1/2,a=2` the partition increment is :math:`-\sqrt{2b}`."""
    check_boundary_autodiff(BoundaryADCase(
        "half-order increment", lambda b: -jnp.sqrt(2. * b), np.array([0.]),
        lambda b: -1. / np.sqrt(2. * b) if b else -np.inf,
        approach=(0, (1e-4, 1e-12, 1e-20, 1e-28)), projections=(-1., 1.),
    ))


@pytest.mark.contract
@pytest.mark.boundary
def test_boundary_derivative_masks():
    """Keep undefined, positive infinite and finite derivatives distinct."""
    def slope(t):
        if t < 0.:
            return np.nan
        return .5 / np.sqrt(t) if t else np.inf

    check_boundary_autodiff(BoundaryADCase(
        "square root", jnp.sqrt, np.array([-1., 0., 1.]), slope,
    ))


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_finite_projections_at_poles():
    """A zero direction or projection must isolate a finite coordinate."""
    def values(x):
        law = GIG(*x)
        return jnp.array([law.log_partition(), *law.expectation_params(), law.var()])

    point = jnp.array([1., 2., 0.])
    expected = np.array([
        [digamma(1.), -.5, -np.inf],
        [polygamma(1, 1.), -.5, np.inf],
        [-np.inf, np.inf, -np.inf],
        [1., -.5, np.inf],
        [1., -1., .5],
    ])
    for derivative in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(jax.jit(derivative(values))(point), expected, rtol=1e-12)
    _, push = jax.jvp(values, (point,), (jnp.array([1., 0., 0.]),))
    np.testing.assert_allclose(push, expected[:, 0], rtol=1e-12)
    _, pull = jax.vjp(values, point)
    np.testing.assert_allclose(pull(jnp.eye(5)[-1])[0], expected[-1], rtol=1e-12)
    shape = lambda p: GIG(p, 2., 0.).log_partition()
    np.testing.assert_allclose(jax.jacfwd(shape)(1.), digamma(1.), rtol=1e-12)


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_tiny_rate_cumulants():
    """Check the limits on both sides of the wide quadrature switch."""
    from normix.utils.constants import GIG_PSI_SMALL_Z_MAX

    def values(b):
        law = GIG(4., 2., b)
        return jnp.array([law.log_partition(), law.mean(), law.var()])

    rates = jnp.array([1e-16, *_neighbors(GIG_PSI_SMALL_Z_MAX**2 / 2), 1e-28, 0.])
    expected = np.broadcast_to([-1. / 6., 1. / 6., 0.], (len(rates), 3))
    for derivative in (jax.jacfwd, jax.jacrev):
        slopes = jax.jit(jax.vmap(derivative(values)))(rates)
        np.testing.assert_allclose(slopes, expected, rtol=1e-11, atol=1e-12)


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_kl_finite_tail_slope():
    """Keep the finite reciprocal moment when the chord coefficient vanishes."""
    def divergence(b):
        return Gamma(4., 1.).kl_divergence(GIG(3., 2., b))

    np.testing.assert_allclose(jax.grad(divergence)(0.), -1. / 12., rtol=1e-12)
    assert_boundary_rate_limit(lambda x: divergence(x[0]), [0.], 0, -1. / 12., (1e-5, 3e-6, 1e-6),
                               rtol=5e-6, atol=0.)


@pytest.mark.contract
@pytest.mark.boundary
@pytest.mark.parametrize("shape,expected", [(1.5, -5.5), (1.7, -265. / 98.), (2., -1.25)])
def test_gig_kl_source_slope_at_reciprocal_variance_pole(shape, expected):
    """A zero target rate removes the singular source variance from the KL gradient."""
    def divergences(b):
        law = GIG(shape, 2., b)
        inverse = GIG(-shape, b, 2.)
        return jnp.array([law.kl_divergence(GIG(4., 1., 0.)), inverse.kl_divergence(GIG(-4., 0., 1.)),
                          law.kl_divergence(GIG(4., 1., 1.))])

    for derivative in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(derivative(divergences)(0.), [expected, expected, -np.inf], rtol=1e-12)


@pytest.mark.contract
@pytest.mark.boundary
@pytest.mark.parametrize("p,a,b", [(1.25, 2., 0.), (-.25, 0., 2.)])
def test_gig_quadratic_rate_at_zero(p, a, b):
    r"""A posterior shape of :math:`3/4` gives a zero slope in the squared norm's argument."""
    def density(t):
        law = GeneralizedHyperbolic.from_classical(
            mu=jnp.zeros(1), gamma=jnp.array([t]), sigma=jnp.eye(1), p=p, a=a, b=b)
        return law.log_prob(jnp.array([t]))

    for derivative in (jax.jacfwd, jax.grad):
        np.testing.assert_allclose(derivative(density)(0.), 0., rtol=0., atol=1e-14)
