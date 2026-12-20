"""Distribution endpoints, approach grids and backend agreement in float64."""
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad_vec
from scipy.special import digamma, gammaln, kve, polygamma

from normix import (
    GIG, FactorGeneralizedHyperbolic, FactorMixtureStats, FactorNormalMixture,
    Gamma, GeneralizedHyperbolic, InverseGamma, InverseGaussian, JointNormalInverseGaussian,
)
from normix.utils.constants import D_FLOOR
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


def _case(case, grid, failure=None):
    """Give each path a stable ID and restrict known failures to assertion mismatches."""
    marks = pytest.mark.xfail(strict=True, raises=AssertionError, reason=failure) if failure else ()
    return pytest.param(case, grid, id=case.name, marks=marks)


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
    ), (1e-16, 1e-32), "PR 5: IG floors the shape in the partition and moments"),
    _case(BoundaryCase(
        "joint-nig", _joint_nig, lambda t: _joint_nig(t, "cpu"),
        lambda t: (.5 * np.log(2. * np.pi / t) - t, 1.), **_ANALYTIC,
    ), (1e-16, 1e-32), "PR 5: Joint NIG changes the mixing mean and normalizer"),
    _case(BoundaryCase(
        "gamma-mode", _gamma_mode, _gamma_mode, lambda t: (t,), **_ANALYTIC,
    ), (1e-16, 1e-32), "PR 5: Gamma clips a positive mode to LOG_EPS"),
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
@pytest.mark.parametrize("family", [
    pytest.param(Gamma, marks=pytest.mark.xfail(strict=True, raises=AssertionError,
                                                reason="PR 5: Gamma endpoint mode is floored")),
    pytest.param(GIG, marks=pytest.mark.xfail(strict=True, raises=AssertionError,
                                              reason="PR 4: GIG uses a positive grid seed as the mode")),
])
def test_gamma_endpoint_mode(family):
    """The mode is exactly zero for Gamma shapes at or below one."""
    for q in (.5, 1.):
        model = family(q, 2.) if family is Gamma else family(q, 4., 0.)
        assert model.mode() == 0.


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
@pytest.mark.xfail(strict=True, raises=pytest.fail.Exception,
                   reason="PR 6: positive subnormal GIG rates must be rejected before face selection")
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
@pytest.mark.xfail(strict=True, raises=pytest.fail.Exception,
                   reason="PR 6: GIG constructors must reject positive subnormal rates")
@pytest.mark.parametrize("traced", [False, True], ids=["eager", "jit"])
def test_subnormal_constructor(traced):
    """Require the public constructor to reject rates just below the normal range."""
    rate = np.nextafter(np.finfo(float).tiny, 0.)
    construct = jax.jit(GIG) if traced else GIG
    with pytest.raises((ValueError, eqx.EquinoxRuntimeError, jax.errors.JaxRuntimeError)):
        jax.block_until_ready(construct(-3., rate, 1.))


@pytest.mark.contract
@pytest.mark.boundary
def test_factor_mstep_diagonal_bound():
    """BC3 constrains a fitted residual diagonal only where the bound binds."""
    stats = FactorMixtureStats(
        E_inv_Y=2., E_Y=1., E_log_Y=-.25, E_X=jnp.zeros(2), E_X_inv_Y=jnp.zeros(2),
        E_XXT_inv_Y=jnp.diag(jnp.array([D_FLOOR / 2., D_FLOOR * 2.])),
        E_XZT_inv_sqrtY=jnp.zeros((2, 1)), E_Z_inv_sqrtY=jnp.zeros(1),
        E_Z_sqrtY=jnp.zeros(1), E_ZZT=jnp.eye(1),
    )
    *_, diagonal = FactorNormalMixture._mstep_factor_params(stats)
    np.testing.assert_array_equal(diagonal, [D_FLOOR, D_FLOOR * 2.])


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
@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="PR 3 / B3: GH determinant regularization clips the exact Gamma face")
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
@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="PR 3 / B3: the factor constructor reclamps a positive rescaled diagonal")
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


def _gig_pole_hessians(p, k):
    r"""Use unit-rate Gamma derivatives in shape, twice the rate and the vanishing rate."""
    h, q = abs(p), np.sign(p) * k
    g = h + q
    u = 1 / (h - 1) if h > 1 else np.inf
    partition = np.array([
        [polygamma(1, h), -.5, u**2 / 2],
        [-.5, h / 4, -u / 4],
        [u**2 / 2, -u / 4, np.inf],
    ])
    shape = digamma(g) - digamma(h)
    curvature = polygamma(1, g) - polygamma(1, h)
    if min(h, g) > 1:
        normal = q / (2 * (h - 1) * (g - 1))
        mixed = -normal * (1 / (h - 1) + 1 / (g - 1))
        raw_mixed = mixed + shape * normal
    else:
        normal = np.copysign(np.inf, q)
        raw_mixed = mixed = -normal
    pole = np.copysign(np.inf, -q)
    diff = np.array([[curvature, 0., mixed], [0., q / 4, normal / 2],
                     [mixed, normal / 2, pole]])
    rate_mixed = (1 - q) * normal / 2
    raw = np.exp(gammaln(g) - gammaln(h)) * np.array([
        [curvature + shape**2, -q * shape / 2, raw_mixed],
        [-q * shape / 2, q * (q + 1) / 4, rate_mixed],
        [raw_mixed, rate_mixed, pole],
    ])
    if p < 0:
        def invert(matrix):
            signs = np.array([-1., 1., 1.])
            return (matrix * signs * signs[:, None])[[0, 2, 1]][:, [0, 2, 1]]

        partition, diff, raw = map(invert, (partition, diff, raw))
    scale = np.array([1., -2., -2.])
    natural = partition[[0, 2, 1]][:, [0, 2, 1]] * scale * scale[:, None]
    return partition, natural, diff, raw


@pytest.mark.contract
@pytest.mark.boundary
@pytest.mark.parametrize("differentiate", [
    jax.hessian, lambda f: jax.jacrev(jax.jacfwd(f)),
    lambda f: jax.jacfwd(jax.jacrev(f)), lambda f: jax.jacfwd(jax.jacfwd(f)),
], ids=["hessian", "reverse-forward", "forward-reverse", "forward-forward"])
def test_gig_pole_hessians(differentiate):
    """Check both faces at the first and second moment poles, including their thresholds."""
    k = .2
    points = jnp.array([[h, 2., 0.] for h in (.5, 1., 1.5, 2.)]
                       + [[-h, 0., 2.] for h in (.5, 1., 1.5, 2.)])
    natural = jax.vmap(lambda x: GIG(*x).natural_params())(points)
    expected = np.stack([_gig_pole_hessians(p, k) for p in np.asarray(points[:, 0])], axis=1)
    fisher = jax.vmap(lambda x: GIG(*x).fisher_information())(points)
    np.testing.assert_allclose(fisher, expected[1], rtol=1e-11, atol=1e-13, equal_nan=False)
    functions = (
        lambda x: GIG(*x).log_partition(),
        lambda t: GIG.from_natural(t).log_partition(),
        lambda x: GIG._log_partition_diff(*x, k, 0., 0.),
        lambda x: GIG(*x).raw_moment(k),
    )
    for f, inputs, reference in zip(functions, (points, natural, points, points), expected, strict=True):
        actual = jax.jit(jax.vmap(differentiate(f)))(inputs)
        np.testing.assert_allclose(actual, reference, rtol=1e-11, atol=1e-13, equal_nan=False)
        np.testing.assert_allclose(actual, actual.swapaxes(-1, -2), rtol=1e-11, atol=1e-13)


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_raw_moment_mixed_rate_limit():
    """The leading mixed rate singularity cancels when the power equals the shape."""
    def mixed(h, k):
        def moment(rates):
            return GIG(h, *rates).raw_moment(k)

        return jax.hessian(moment)(jnp.array([2., 0.]))[0, 1]

    actual = jax.jit(jax.vmap(mixed))(jnp.array([.5, .5, 1., 1.]), jnp.array([.5, 1., 1., 0.]))
    np.testing.assert_allclose(actual, [-np.inf, -np.inf, -.25, 0.], rtol=1e-11, atol=1e-13)


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_raw_moment_order_at_pole():
    """The lower shape controls the rate singularity when the order also varies."""
    def moment(x):
        return GIG(.5, 2., x[0]).raw_moment(x[1])

    points = jnp.array([[0., .2], [0., -.2]])
    hessian = jax.jit(jax.vmap(jax.hessian(moment)))(points)
    np.testing.assert_array_equal(hessian[:, 0, 1], [-np.inf, np.inf])
    np.testing.assert_array_equal(hessian[:, 1, 0], [-np.inf, np.inf])


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_partition_projection_range():
    """A large finite projection and an overflowing interior variance are distinct."""
    def shape(p):
        return GIG(p, 2., 0.).log_partition()

    def projections(p, scale):
        _, push = jax.jvp(shape, (p,), (scale,))
        pull = jax.grad(lambda x: scale * shape(x))(p)
        return push, pull

    for project in (projections, jax.jit(projections)):
        for scale in (1e300, 3e300, 1e305):
            np.testing.assert_allclose(project(4., scale), scale * digamma(4.), rtol=1e-12)
        largest = np.finfo(float).max
        np.testing.assert_allclose(project(2., largest), largest * digamma(2.), rtol=1e-12)

    def partition(b):
        return GIG(1.5, 2., b).log_partition()

    assert np.isposinf(jax.jvp(jax.grad(partition), (0.,), (1e-8,))[1])
    assert np.isneginf(jax.grad(lambda b: jax.jvp(partition, (b,), (-1e-8,))[1])(0.))
    assert np.isposinf(jax.hessian(lambda b: GIG(.5, 2., b).log_partition())(1e-300))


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
def test_gig_face_partition_third_derivatives():
    """Check the inward slice against unit-rate Gamma cumulants on both faces."""
    def inward(h):
        u = 1 / (h - 1)
        v = 1 / (h - 2) if h > 2 else np.inf
        skew = -u**3 * v / (2 * (h - 3)) if h > 3 else -np.inf
        return np.array([
            [-u**3, u**2 / 4, -u**2 * v * (2 * u + v) / 4],
            [u**2 / 4, 0., u**2 * v / 4],
            [-u**2 * v * (2 * u + v) / 4, u**2 * v / 4, skew],
        ])

    points = jnp.array([[h, 2., 0.] for h in (4., 2.5, 1.5)])
    expected = np.stack([inward(h) for h in np.asarray(points[:, 0])])
    signs = np.array([-1., 1., 1.])
    inverse = (expected * signs * signs[:, None])[:, [0, 2, 1]][:, :, [0, 2, 1]]
    points = jnp.concatenate((points, points[:, [0, 2, 1]] * signs))
    third = jax.jacfwd(jax.hessian(lambda x: GIG(*x).log_partition()))
    actual = np.asarray(jax.jit(jax.vmap(third))(points))
    for values, reference, axis in ((actual[:3], expected, 2), (actual[3:], inverse, 1)):
        for index in (1, 2, 3):
            np.testing.assert_allclose(np.take(values, axis, axis=index), reference,
                                       rtol=1e-11, atol=1e-13, equal_nan=False)

    def curvature(b):
        return jax.hessian(lambda t: GIG(4., 2., t).log_partition())(b)

    np.testing.assert_allclose(jax.grad(curvature)(0.), -1 / 108, rtol=1e-11)


@pytest.mark.contract
@pytest.mark.boundary
def test_gig_expectation_pole_hessians():
    """A divergent Fisher entry can have a finite mixed derivative at shape one."""
    points = jnp.array([[h, 2., 0.] for h in (.5, 1., 1.5)])
    mean = np.array([
        [[0., -.5, -np.inf], [-.5, .25, -np.inf], [-np.inf, -np.inf, -np.inf]],
        [[0., -.5, -np.inf], [-.5, .5, -.25], [-np.inf, -.25, -np.inf]],
        [[0., -.5, -2.], [-.5, .75, 0.], [-2., 0., -np.inf]],
    ])
    reciprocal = np.array([[16., -2., np.inf], [-2., 0., -np.inf], [np.inf, -np.inf, np.inf]])
    signs = np.array([-1., 1., 1.])
    inverse = points[:, [0, 2, 1]] * signs

    def moments(x):
        law = GIG(*x)
        return jnp.array([law.mean(), law.expectation_params()[1], law.raw_moment(-1.)])

    hessians = jax.jit(jax.vmap(jax.hessian(moments)))(jnp.concatenate((points, inverse)))
    np.testing.assert_allclose(hessians, hessians.swapaxes(-1, -2), rtol=1e-11, atol=1e-13,
                               equal_nan=False)
    np.testing.assert_allclose(hessians[:3, 0], mean, rtol=1e-11, atol=1e-13)
    for i in (1, 2):
        np.testing.assert_allclose(hessians[2, i], reciprocal, rtol=1e-11, atol=1e-13)
        reflected = (mean * signs * signs[:, None])[:, [0, 2, 1]][:, :, [0, 2, 1]]
        np.testing.assert_allclose(hessians[3:, i], reflected, rtol=1e-11, atol=1e-13)
    reflected = (reciprocal * signs * signs[:, None])[[0, 2, 1]][:, [0, 2, 1]]
    np.testing.assert_allclose(hessians[-1, 0], reflected, rtol=1e-11, atol=1e-13)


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
    from normix.utils.constants import GIG_DEGEN_THRESHOLD

    def values(b):
        law = GIG(4., 2., b)
        return jnp.array([law.log_partition(), law.mean(), law.var()])

    rates = jnp.array([1e-16, *_neighbors(GIG_DEGEN_THRESHOLD**2 / 2), 1e-28, 0.])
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
