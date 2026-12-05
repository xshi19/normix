"""Target contract for a traceable ``BatchEMFitter.fit``.

The ``xfail`` tests state that contract. They fail while ``fit`` concretizes
on the host. The CPU test pins the host-backend exception.
"""

import jax
import jax.numpy as jnp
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


def _vg_leaves(model):
    joint = model._joint
    return joint.mu, joint.gamma, joint.L_Sigma, joint.alpha, joint.beta


def _assert_finite(tree):
    flat = jnp.concatenate([jnp.ravel(leaf) for leaf in jax.tree.leaves(tree)])
    assert bool(jnp.all(jnp.isfinite(flat)))


_SCAN_TAIL = (
    "int(n_iter) in BatchEMFitter._fit_scan concretizes the scan carry; "
    "the tail also calls bool() on the flags"
)


@pytest.mark.contract
@pytest.mark.xfail(strict=True, reason=_SCAN_TAIL)
def test_jit_jax_backend_fit_returns_finite_params():
    def run(X):
        result = BatchEMFitter(
            max_iter=3, tol=1e-6, verbose=0,
            e_step_backend="jax", m_step_backend="jax",
        ).fit(_vg(), X)
        return _vg_leaves(result.model)

    _assert_finite(jax.block_until_ready(jax.jit(run)(_data())))


@pytest.mark.contract
@pytest.mark.xfail(
    strict=True,
    reason="jax.vmap over seeds hits int(n_iter) in BatchEMFitter._fit_scan",
)
def test_jit_vmap_over_seeds_returns_finite_params():
    def run(seed):
        X = jax.random.normal(jax.random.fold_in(jax.random.key(0), seed), (8, 1))
        result = BatchEMFitter(
            max_iter=3, tol=1e-6, verbose=0,
            e_step_backend="jax", m_step_backend="jax",
        ).fit(_vg(), X)
        return _vg_leaves(result.model)

    seeds = jnp.arange(3, dtype=jnp.uint32)
    _assert_finite(jax.block_until_ready(jax.jit(jax.vmap(run))(seeds)))


@pytest.mark.contract
@pytest.mark.xfail(
    strict=True,
    reason="algorithm='mcecm' forces the Python loop, which calls bool() on a traced flag",
)
def test_jit_mcecm_returns_finite_params():
    def run(X):
        result = BatchEMFitter(
            algorithm="mcecm", max_iter=3, tol=1e-6, verbose=0,
            e_step_backend="jax", m_step_backend="jax",
        ).fit(_vg(), X)
        return _vg_leaves(result.model)

    _assert_finite(jax.block_until_ready(jax.jit(run)(_data())))


@pytest.mark.contract
@pytest.mark.parametrize("kind", ["ewma", "robbins_monro"])
@pytest.mark.xfail(
    strict=True,
    reason="eta_update forces the Python loop, which calls bool() on a traced flag",
)
def test_jit_eta_update_returns_finite_params(kind):
    def run(X):
        rule = EWMAUpdate(w=0.5) if kind == "ewma" else RobbinsMonroUpdate(tau0=10.0)
        result = BatchEMFitter(
            max_iter=3, tol=1e-6, verbose=0,
            e_step_backend="jax", m_step_backend="jax",
            eta_update=rule,
        ).fit(_vg(), X)
        return _vg_leaves(result.model)

    _assert_finite(jax.block_until_ready(jax.jit(run)(_data())))


@pytest.mark.contract
@pytest.mark.xfail(
    strict=True,
    reason=(
        "GeneralizedHyperbolic.default_init calls BatchEMFitter.fit, "
        "which concretizes n_iter with int()"
    ),
)
def test_jit_gh_default_init_returns_finite_params():
    def run(X):
        model = GeneralizedHyperbolic.default_init(X)
        joint = model._joint
        return joint.mu, joint.gamma, joint.L_Sigma, joint.p, joint.a, joint.b

    _assert_finite(jax.block_until_ready(jax.jit(run)(_data())))


@pytest.mark.contract
@pytest.mark.parametrize(
    ("e_backend", "m_backend", "exc"),
    [
        ("jax", "cpu", jax.errors.ConcretizationTypeError),
        ("cpu", "jax", jax.errors.TracerArrayConversionError),
        ("cpu", "cpu", jax.errors.TracerArrayConversionError),
    ],
)
def test_cpu_backend_under_jit_raises(e_backend, m_backend, exc):
    """Pin the host-backend exception for a later clear error."""

    def run(X):
        result = BatchEMFitter(
            max_iter=2, tol=1e-6, verbose=0,
            e_step_backend=e_backend, m_step_backend=m_backend,
        ).fit(_vg(), X)
        return result.model.mu

    with pytest.raises(exc) as caught:
        jax.jit(run)(_data())
    assert type(caught.value) is exc
