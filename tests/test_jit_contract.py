"""Provisional pins for today's host concretization of the default trimmed fit.

These six strict xfails call ``BatchEMFitter.fit`` with no ``trim`` argument.
That call stays non-jittable. ``raises`` names the exception, and the message
must contain ``int`` function or a boolean conversion. A different error is
a real failure.

When tracing succeeds, float leaves use ``rtol=1e-12`` and ``atol=1e-14``.
Skipping only the host tail differs from eager ``vmap`` by ``7.77e-16`` in ``mu``.
Shapes, dtypes, flags, and counts stay exact.

B2 will rewrite these tests against ``fit(..., trim=False)``.
Each lane compares the model, ``converged``, ``diverged``, ``solver_failed``,
``n_iter``, the tracked log-likelihood, the mask, and the NaN tail.
The plan is ``docs/design/em_framework.md`` §6.3.
The CPU test pins the host-backend exception.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from normix.distributions.generalized_hyperbolic import GeneralizedHyperbolic
from normix.distributions.variance_gamma import VarianceGamma
from normix.fitting.em import BatchEMFitter
from normix.fitting.eta_rules import EWMAUpdate, RobbinsMonroUpdate


def _data():
    return jnp.array([
        [0.1], [-0.2], [0.3], [0.0], [0.4], [-0.5], [0.2], [-0.1],
    ])


def _vg():
    return VarianceGamma.from_classical(
        mu=jnp.zeros(1), gamma=jnp.zeros(1),
        sigma=jnp.eye(1), alpha=2.0, beta=1.0,
    )


def _vg_fit(X, **kwargs):
    return BatchEMFitter(
        max_iter=3, tol=1e-6, verbose=0,
        e_step_backend="jax", m_step_backend="jax",
        **kwargs,
    ).fit(_vg(), X)


def _history(result):
    ll = result.log_likelihoods
    if ll is None:
        ll = jnp.empty((0,), dtype=jnp.float64)
    return jnp.asarray(result.param_changes), jnp.asarray(ll)


def _pack_vg(result):
    joint = result.model._joint
    return (
        joint.mu, joint.gamma, joint.L_Sigma, joint.alpha, joint.beta,
        jnp.asarray(result.converged),
        jnp.asarray(result.n_iter, dtype=jnp.int32),
        *_history(result),
    )


def _pack_gh(model):
    joint = model._joint
    return joint.mu, joint.gamma, joint.L_Sigma, joint.p, joint.a, joint.b


_FLOAT_RTOL = 1e-12
_FLOAT_ATOL = 1e-14


def _assert_same(got, expected):
    def check(actual, desired):
        actual = np.asarray(actual)
        desired = np.asarray(desired)
        assert actual.shape == desired.shape
        assert actual.dtype == desired.dtype
        if np.issubdtype(actual.dtype, np.floating):
            np.testing.assert_allclose(
                actual, desired, rtol=_FLOAT_RTOL, atol=_FLOAT_ATOL,
            )
        else:
            np.testing.assert_array_equal(actual, desired)

    jax.tree.map(check, got, expected)


def _jit_call(compiled, arg, exc_type, fragment):
    try:
        return jax.block_until_ready(compiled(arg))
    except Exception as exc:
        if type(exc) is exc_type and fragment in str(exc):
            raise
        raise AssertionError(
            f"{type(exc).__name__} does not match {exc_type.__name__} ({fragment!r})"
        ) from exc


_SCAN_TAIL = (
    "int(n_iter) in BatchEMFitter._fit_scan concretizes the scan carry; "
    "the tail also calls bool() on the flags"
)
_LOOP_BOOL = "the Python loop calls bool() on a traced flag"
_INT_FRAGMENT = "`int` function"
_BOOL_FRAGMENT = "Attempted boolean conversion"


@pytest.mark.contract
@pytest.mark.xfail(
    strict=True,
    raises=jax.errors.ConcretizationTypeError,
    reason=_SCAN_TAIL,
)
def test_jit_jax_backend_fit_returns_finite_params():
    X = _data()

    def run(X):
        return _pack_vg(_vg_fit(X))

    got = _jit_call(
        jax.jit(run), X, jax.errors.ConcretizationTypeError, _INT_FRAGMENT,
    )
    _assert_same(got, _pack_vg(_vg_fit(X)))


@pytest.mark.contract
@pytest.mark.xfail(
    strict=True,
    raises=jax.errors.ConcretizationTypeError,
    reason="jax.vmap over seeds hits int(n_iter) in BatchEMFitter._fit_scan",
)
def test_jit_vmap_over_seeds_returns_finite_params():
    def run(seed):
        X = jax.random.normal(jax.random.fold_in(jax.random.key(0), seed), (8, 1))
        return _pack_vg(_vg_fit(X))

    seeds = jnp.arange(3, dtype=jnp.uint32)
    got = _jit_call(
        jax.jit(jax.vmap(run)), seeds, jax.errors.ConcretizationTypeError, _INT_FRAGMENT,
    )
    eager = jax.tree.map(lambda *cols: jnp.stack(cols), *(run(seed) for seed in seeds))
    _assert_same(got, eager)


@pytest.mark.contract
@pytest.mark.xfail(
    strict=True,
    raises=jax.errors.TracerBoolConversionError,
    reason=f"algorithm='mcecm' forces the Python loop; {_LOOP_BOOL}",
)
def test_jit_mcecm_returns_finite_params():
    X = _data()

    def run(X):
        return _pack_vg(_vg_fit(X, algorithm="mcecm"))

    got = _jit_call(
        jax.jit(run), X, jax.errors.TracerBoolConversionError, _BOOL_FRAGMENT,
    )
    _assert_same(got, _pack_vg(_vg_fit(X, algorithm="mcecm")))


@pytest.mark.contract
@pytest.mark.parametrize("kind", ["ewma", "robbins_monro"])
@pytest.mark.xfail(
    strict=True,
    raises=jax.errors.TracerBoolConversionError,
    reason=f"eta_update forces the Python loop; {_LOOP_BOOL}",
)
def test_jit_eta_update_returns_finite_params(kind):
    X = _data()

    def run(X):
        rule = EWMAUpdate(w=0.5) if kind == "ewma" else RobbinsMonroUpdate(tau0=10.0)
        return _pack_vg(_vg_fit(X, eta_update=rule))

    got = _jit_call(
        jax.jit(run), X, jax.errors.TracerBoolConversionError, _BOOL_FRAGMENT,
    )
    rule = EWMAUpdate(w=0.5) if kind == "ewma" else RobbinsMonroUpdate(tau0=10.0)
    _assert_same(got, _pack_vg(_vg_fit(X, eta_update=rule)))


@pytest.mark.contract
@pytest.mark.xfail(
    strict=True,
    raises=jax.errors.ConcretizationTypeError,
    reason=(
        "GeneralizedHyperbolic.default_init calls BatchEMFitter.fit, "
        "which concretizes n_iter with int()"
    ),
)
def test_jit_gh_default_init_returns_finite_params():
    X = _data()

    def run(X):
        return _pack_gh(GeneralizedHyperbolic.default_init(X))

    got = _jit_call(
        jax.jit(run), X, jax.errors.ConcretizationTypeError, _INT_FRAGMENT,
    )
    _assert_same(got, _pack_gh(GeneralizedHyperbolic.default_init(X)))


@pytest.mark.contract
@pytest.mark.parametrize(
    ("e_backend", "m_backend", "exc", "fragment"),
    [
        ("jax", "cpu", jax.errors.ConcretizationTypeError, r"`float` function"),
        ("cpu", "jax", jax.errors.TracerArrayConversionError, r"__array__\(\)"),
        ("cpu", "cpu", jax.errors.TracerArrayConversionError, r"__array__\(\)"),
    ],
)
def test_cpu_backend_under_jit_raises(e_backend, m_backend, exc, fragment):
    """Pin the host-backend exception for a later clear error.

    The JAX E-step with a CPU M-step hits ``float(target)`` in the Gamma solver.
    A CPU E-step hits ``__array__`` in the host conversion.
    """

    def run(X):
        result = BatchEMFitter(
            max_iter=2, tol=1e-6, verbose=0,
            e_step_backend=e_backend, m_step_backend=m_backend,
        ).fit(_vg(), X)
        return result.model.mu

    with pytest.raises(exc, match=fragment) as caught:
        jax.jit(run)(_data())
    assert type(caught.value) is exc
