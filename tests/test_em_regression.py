"""
EM algorithm regression tests (current API).

Verify that EM fitting produces valid, finite results with reasonable
log-likelihoods for all mixture distribution families.
"""

import pickle

import jax
import jax.numpy as jnp
import equinox as eqx
import numpy as np
import pytest

from normix.distributions.variance_gamma import VarianceGamma
from normix.distributions.normal_inverse_gamma import NormalInverseGamma
from normix.distributions.normal_inverse_gaussian import NormalInverseGaussian
from normix.distributions.generalized_hyperbolic import GeneralizedHyperbolic
from normix.fitting.em import BatchEMFitter
from normix.fitting.solvers import SolverDidNotConverge
from normix.fitting.eta import EStepResult, NormalMixtureEta
from normix.mixtures.joint import JointNormalMixture


@pytest.mark.contract
@pytest.mark.parametrize("factor", [False, True])
@pytest.mark.parametrize("warm", [False, True])
def test_gh_subordinator_target_uses_named_gig_moments(factor, warm, monkeypatch):
    from types import SimpleNamespace

    from normix import FactorGeneralizedHyperbolic, GIG

    params = dict(mu=jnp.zeros(1), gamma=jnp.zeros(1), p=0.5, a=2.0, b=3.0)
    model = (FactorGeneralizedHyperbolic.from_classical(F=jnp.ones((1, 1)), D=jnp.ones(1), **params)
             if factor else GeneralizedHyperbolic.from_classical(sigma=jnp.eye(1), **params))
    target = SimpleNamespace(E_log_Y=jnp.array(-0.5), E_inv_Y=jnp.array(2.0), E_Y=jnp.array(5.0))
    targets = []

    def capture(cls, eta, **kwargs):
        targets.append(eta)
        return model.subordinator()

    monkeypatch.setattr(GIG, "from_expectation", classmethod(capture))
    if warm:
        model.m_step_subordinator(target)
    else:
        owner = type(model) if factor else type(model._joint)
        owner._subordinator_from_eta(target)
    assert len(targets) == 1
    np.testing.assert_array_equal(targets[0], jnp.array([-0.5, 2.0, 5.0]))


@pytest.mark.contract
@pytest.mark.parametrize("backend", ["jax", "cpu"])
@pytest.mark.parametrize("factor", [False, True])
def test_gh_em_solver_rates_stay_nonpositive(backend, factor, monkeypatch):
    from normix import FactorGeneralizedHyperbolic, GIG

    convert = GIG._from_natural_unchecked.__func__
    observed = []

    def checked(cls, theta):
        if backend == "cpu":
            observed.append(theta)
        theta = eqx.error_if(theta, jnp.any(theta[1:] > 0.0), "EM solver returned a positive GIG rate")
        return convert(cls, theta)

    monkeypatch.setattr(GIG, "_from_natural_unchecked", classmethod(checked))
    params = dict(mu=jnp.zeros(1), gamma=jnp.array([0.2]), p=0.5, a=2.0, b=3.0)
    model = (FactorGeneralizedHyperbolic.from_classical(F=jnp.array([[0.5]]), D=jnp.ones(1), **params)
             if factor else GeneralizedHyperbolic.from_classical(sigma=jnp.array([[1.25]]), **params))
    X = jax.random.normal(jax.random.key(7), (32, 1))
    result = BatchEMFitter(max_iter=3, e_step_backend=backend, m_step_backend=backend).fit(model, X)
    if backend == "cpu":
        assert observed
        for theta in observed:
            assert (theta[1:] <= 0.0).all()
    assert not result.solver_failed
    assert np.isfinite(result.model.subordinator().natural_params()).all()
    assert (result.model.subordinator().natural_params()[1:] <= 0.0).all()


@pytest.mark.contract
def test_map_penalty_uses_named_gig_moments():
    from normix.fitting.eta_rules import IdentityUpdate, Shrinkage

    model = GeneralizedHyperbolic.from_classical(
        mu=jnp.array([0.0]), gamma=jnp.array([0.0]), sigma=jnp.eye(1),
        p=2.0, a=4.0, b=6.0,
    )
    eta0 = NormalMixtureEta(
        E_inv_Y=jnp.array(2.0), E_Y=jnp.array(5.0), E_log_Y=jnp.array(-0.5),
        E_X=jnp.array([0.0]), E_X_inv_Y=jnp.array([0.0]), E_XXT_inv_Y=jnp.array([[7.0]]),
    )
    tau, log_lik = 0.25, jnp.array(-4.0)
    fitter = BatchEMFitter(eta_update=Shrinkage(IdentityUpdate(), eta0=eta0, tau=tau))
    named_dot = (model.p - 1.0 - 0.5) * eta0.E_log_Y - model.b / 2.0 * eta0.E_inv_Y \
        - model.a / 2.0 * eta0.E_Y - 0.5 * eta0.E_XXT_inv_Y[0, 0]
    expected = log_lik + tau * (named_dot - model._joint.log_partition())
    np.testing.assert_allclose(fitter._penalized_objective(model, log_lik), expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jax.jit(fitter._penalized_objective)(model, log_lik), expected, rtol=1e-12, atol=1e-12)


class TestVGEMRegression:

    def test_vg_em_1d(self):
        true = VarianceGamma.from_classical(
            mu=jnp.array([0.5]), gamma=jnp.array([0.3]),
            sigma=jnp.array([[1.0]]), alpha=2.0, beta=1.0,
        )
        X = true.rvs(2000, seed=42)
        result = true.fit(X, max_iter=50, tol=1e-8, verbose=0,
                          e_step_backend='cpu', m_step_backend='cpu')
        fitted = result.model
        np.testing.assert_allclose(
            np.array(fitted.mean()), np.array(true.mean()), atol=0.3)
        assert result.n_iter <= 50

    def test_vg_em_2d(self):
        true = VarianceGamma.from_classical(
            mu=jnp.array([0.0, 1.0]),
            gamma=jnp.array([0.2, -0.3]),
            sigma=jnp.array([[1.0, 0.3], [0.3, 1.0]]),
            alpha=3.0, beta=2.0,
        )
        X = true.rvs(3000, seed=42)
        result = true.fit(X, max_iter=50, tol=1e-8, verbose=0,
                          e_step_backend='cpu', m_step_backend='cpu')
        fitted = result.model
        L = np.array(fitted._joint.L_Sigma)
        Sigma = L @ L.T
        eigvals = np.linalg.eigvalsh(Sigma)
        assert np.all(eigvals > 0)

class TestNInvGEMRegression:

    def test_ninvg_em_1d(self):
        true = NormalInverseGamma.from_classical(
            mu=jnp.array([0.0]), gamma=jnp.array([0.5]),
            sigma=jnp.array([[1.0]]), alpha=3.0, beta=1.0,
        )
        X = true.rvs(2000, seed=42)
        result = true.fit(X, max_iter=50, tol=1e-8, verbose=0,
                          e_step_backend='cpu', m_step_backend='cpu')
        fitted = result.model
        assert float(fitted._joint.alpha) > 1.0
        assert result.n_iter <= 50

    def test_ninvg_em_2d(self):
        true = NormalInverseGamma.from_classical(
            mu=jnp.array([0.0, 0.5]),
            gamma=jnp.array([0.3, -0.2]),
            sigma=jnp.array([[1.0, 0.2], [0.2, 1.0]]),
            alpha=4.0, beta=2.0,
        )
        X = true.rvs(3000, seed=42)
        result = true.fit(X, max_iter=50, tol=1e-8, verbose=0,
                          e_step_backend='cpu', m_step_backend='cpu')
        fitted = result.model
        L = np.array(fitted._joint.L_Sigma)
        Sigma = L @ L.T
        eigvals = np.linalg.eigvalsh(Sigma)
        assert np.all(eigvals > 0)

class TestNIGEMRegression:

    def test_nig_em_1d(self):
        true = NormalInverseGaussian.from_classical(
            mu=jnp.array([0.0]), gamma=jnp.array([0.5]),
            sigma=jnp.array([[1.0]]), mu_ig=1.0, lam=1.0,
        )
        X = true.rvs(2000, seed=42)
        result = true.fit(X, max_iter=50, tol=1e-8, verbose=0,
                          e_step_backend='cpu', m_step_backend='cpu')
        fitted = result.model
        assert float(fitted._joint.mu_ig) > 0
        assert float(fitted._joint.lam) > 0
        assert result.n_iter <= 50

    def test_nig_em_2d(self):
        true = NormalInverseGaussian.from_classical(
            mu=jnp.array([0.0, 0.5]),
            gamma=jnp.array([0.3, -0.2]),
            sigma=jnp.array([[1.0, 0.2], [0.2, 1.0]]),
            mu_ig=1.0, lam=2.0,
        )
        X = true.rvs(3000, seed=42)
        result = true.fit(X, max_iter=50, tol=1e-8, verbose=0,
                          e_step_backend='cpu', m_step_backend='cpu')
        fitted = result.model
        L = np.array(fitted._joint.L_Sigma)
        Sigma = L @ L.T
        eigvals = np.linalg.eigvalsh(Sigma)
        assert np.all(eigvals > 0)

    def test_nig_docs_quick_usage_converges(self):
        """Docs gallery example: centred μ=0 must converge within 50 iters.

        Pure relative ‖Δμ‖/‖μ‖ inflated near-zero μ drifts along the (μ, γ)
        ridge; hybrid-scale RMS rms(Δ)/(1+rms(θ)) is the intended criterion.
        """
        true = NormalInverseGaussian.from_classical(
            mu=jnp.array([0.0, 0.0]),
            gamma=jnp.array([0.3, -0.4]),
            sigma=jnp.array([[1.0, 0.3], [0.3, 1.0]]),
            mu_ig=1.0, lam=1.5,
        )
        X = true.rvs(2_000, seed=0)
        result = NormalInverseGaussian.default_init(X).fit(
            X, max_iter=50, tol=1e-3)
        assert result.converged
        assert int(result.n_iter) <= 50
        assert int(result.n_iter) > 1
        np.testing.assert_allclose(
            np.asarray(result.model.gamma), np.array([0.3, -0.4]), atol=0.15)

class TestParamChangeMetric:
    """Hybrid-scale RMS change is roughly dimension-free."""

    def test_same_per_coord_drift_independent_of_d(self):
        from normix.fitting.em import _param_change

        scores = []
        for d in (1, 2, 10, 50):
            old = (jnp.zeros(d), 0.3 * jnp.ones(d), jnp.eye(d))
            new = (
                1e-3 * jnp.ones(d),
                0.3 * jnp.ones(d) + 1e-3 * jnp.ones(d),
                jnp.eye(d),
            )
            scores.append(float(_param_change(new, old)))
        np.testing.assert_allclose(scores, scores[0], rtol=1e-12)

class TestGHEMRegression:

    def test_gh_em_1d_det_sigma_one(self):
        true = GeneralizedHyperbolic.from_classical(
            mu=jnp.array([0.0]), gamma=jnp.array([0.3]),
            sigma=jnp.array([[1.0]]), p=1.0, a=1.0, b=1.0,
        )
        X = true.rvs(2000, seed=42)
        result = true.fit(X, max_iter=30, tol=1e-4, verbose=0,
                          regularization='det_sigma_one',
                          e_step_backend='cpu', m_step_backend='cpu')
        fitted = result.model
        assert float(fitted._joint.a) > 0
        assert float(fitted._joint.b) > 0
        ll = float(fitted.marginal_log_likelihood(X))
        assert np.isfinite(ll)
        np.testing.assert_allclose(
            np.array(fitted.mean()), np.array(true.mean()), atol=0.25)

    def test_gh_em_2d_det_sigma_one(self):
        true = GeneralizedHyperbolic.from_classical(
            mu=jnp.array([0.0, 0.5]),
            gamma=jnp.array([0.2, -0.3]),
            sigma=jnp.array([[1.0, 0.3], [0.3, 1.0]]),
            p=-0.5, a=1.0, b=1.0,
        )
        X = true.rvs(3000, seed=42)
        result = true.fit(X, max_iter=30, tol=1e-4, verbose=0,
                          regularization='det_sigma_one',
                          e_step_backend='cpu', m_step_backend='cpu')
        fitted = result.model
        L = np.array(fitted._joint.L_Sigma)
        Sigma = L @ L.T
        eigvals = np.linalg.eigvalsh(Sigma)
        assert np.all(eigvals > 0)
        ll = float(fitted.marginal_log_likelihood(X))
        assert np.isfinite(ll)
        np.testing.assert_allclose(
            np.array(fitted.mean()), np.array(true.mean()), atol=0.25)

def _consistent_eta(mu_t, gam_t, eta2, D):
    """Build eta so the exact M-step returns (mu_t, gam_t) for this D."""
    eta3 = (1.0 - D) / eta2
    eta5 = gam_t + eta2 * mu_t
    eta4 = mu_t * D + eta3 * eta5
    d = mu_t.shape[0]
    return NormalMixtureEta(
        E_inv_Y=jnp.asarray(eta2),
        E_Y=jnp.asarray(eta3),
        E_log_Y=jnp.asarray(0.0),
        E_X=eta4,
        E_X_inv_Y=eta5,
        E_XXT_inv_Y=jnp.eye(d),
    )

class TestMstepDenominatorSign:
    """B1: sign-preserving M-step denominator D = 1 - eta2*eta3."""

    @pytest.mark.parametrize("D", [-1e-12, -5e-11])
    def test_tiny_D_preserves_mu_gamma_sign(self, D):
        mu_t = jnp.array([0.5, -1.0])
        gam_t = jnp.array([2.0, 0.3])
        eta2 = 1.3
        ref = JointNormalMixture._mstep_normal_params(
            _consistent_eta(mu_t, gam_t, eta2, -1e-8))
        got = JointNormalMixture._mstep_normal_params(
            _consistent_eta(mu_t, gam_t, eta2, D))
        for a, b in zip(ref[:2], got[:2], strict=True):
            assert np.all(np.sign(np.array(a)) == np.sign(np.array(b)))

    def test_positive_D_roundoff_uses_negative_floor(self):
        """Near-Gaussian VG e-step: M-step μ keeps the data sign (B1).

        Correct Bessel moments make D ≤ 0 here (Cauchy–Schwarz). The
        synthetic D > 0 roundoff case lives in
        ``TestMStepDenominatorSign`` in ``test_jax_distributions.py``.
        """
        key = jax.random.PRNGKey(7)
        d, n = 2, 5000
        mu_true = jnp.array([1.5, -0.7])
        A = jax.random.normal(key, (d, d)) * 0.5
        Sigma = A @ A.T + jnp.eye(d)
        X = jax.random.multivariate_normal(
            jax.random.PRNGKey(8), mu_true, Sigma, (n,))
        model = VarianceGamma.from_classical(
            mu=mu_true, gamma=jnp.array([0.01, -0.01]),
            sigma=Sigma, alpha=1e9, beta=1e9)
        eta = model.e_step(X, backend="jax").eta
        D = float(1.0 - eta.E_inv_Y * eta.E_Y)
        assert D < 1e-6
        mu, _, _ = JointNormalMixture._mstep_normal_params(eta)
        assert float(mu[0]) * float(mu_true[0]) > 0

    @pytest.mark.parametrize(
        "cls",
        [VarianceGamma, NormalInverseGamma, NormalInverseGaussian,
         GeneralizedHyperbolic],
    )
    def test_e_step_batch_D_nonpositive(self, cls):
        key = jax.random.PRNGKey(0)
        d, n = 3, 1500
        X = jax.random.multivariate_normal(
            key, jnp.zeros(d), jnp.eye(d), (n,)) * 1.2 + 0.3
        model = cls.default_init(X)
        eta = model.e_step(X, backend="jax").eta
        D = float(1.0 - eta.E_inv_Y * eta.E_Y)
        assert D <= 1e-9

def _heavy_peaked_vg_1d():
    """Heavy-peaked d=1 VG data with a near-mode observation (T5 setup)."""
    vg_true = VarianceGamma.from_classical(
        mu=jnp.array([0.0]), gamma=jnp.array([0.2]),
        sigma=jnp.array([[1.0]]), alpha=0.7, beta=1.0,
    )
    X = vg_true.rvs(3000, seed=0).reshape(-1, 1)
    return jnp.concatenate([jnp.mean(X, axis=0, keepdims=True), X], axis=0)

def _assert_model_finite(model) -> None:
    for leaf in jax.tree.leaves(model):
        assert jnp.all(jnp.isfinite(leaf))

class TestEMMonotoneLL:
    """T5: per-iteration LL is non-decreasing (EM invariant) with track_ll."""

    @pytest.mark.parametrize("loop", ["scan", "python"])
    def test_heavy_peaked_vg_monotone_ll(self, loop):
        X = _heavy_peaked_vg_1d()
        if loop == "scan":
            fitter = BatchEMFitter(
                max_iter=100, tol=1e-4, verbose=0, track_ll=True,
                e_step_backend="jax", m_step_backend="jax",
            )
        else:
            fitter = BatchEMFitter(
                max_iter=100, tol=1e-4, verbose=0, track_ll=True,
                e_step_backend="cpu", m_step_backend="cpu",
            )
        result = fitter.fit(VarianceGamma.default_init(X), X)
        assert result.log_likelihoods is not None
        assert not result.diverged
        changes = result.param_changes
        dll = jnp.diff(result.log_likelihoods)
        # Exclude scan padding. The VG posterior floor makes this an approximate E-step.
        active = changes[:-1] > 0
        assert jnp.all(dll[active] >= -1e-5)

class TestEMAitkenEarliestStop:
    """Aitken remaining gap needs three consecutive ℓ; EMResult uses Python types."""

    @staticmethod
    def _near_mle_setup():
        """True VG parameters as init: Aitken remaining is small by step 3."""
        true = VarianceGamma.from_classical(
            mu=jnp.array([0.5]), gamma=jnp.array([0.3]),
            sigma=jnp.array([[1.0]]), alpha=2.0, beta=1.0,
        )
        X = true.rvs(2000, seed=42)
        return true, X, 1.0

    @pytest.mark.contract
    @pytest.mark.parametrize("loop", ["scan", "python"])
    def test_cannot_stop_before_three_lls(self, loop):
        init, X, _ = self._near_mle_setup()
        kwargs = dict(max_iter=2, tol=1e6, verbose=0)
        if loop == "scan":
            kwargs.update(e_step_backend="jax", m_step_backend="jax")
        else:
            kwargs.update(e_step_backend="cpu", m_step_backend="cpu")
        result = BatchEMFitter(**kwargs).fit(init, X)
        assert result.converged is False
        assert result.diverged is False
        assert result.n_iter == 2

    @pytest.mark.contract
    @pytest.mark.parametrize("loop", ["scan", "python"])
    def test_earliest_stop_is_three_and_python_types(self, loop):
        init, X, tol = self._near_mle_setup()
        kwargs = dict(max_iter=20, tol=tol, verbose=0)
        if loop == "scan":
            kwargs.update(e_step_backend="jax", m_step_backend="jax")
        else:
            kwargs.update(e_step_backend="cpu", m_step_backend="cpu")
        result = BatchEMFitter(**kwargs).fit(init, X)
        assert result.converged is True
        assert result.diverged is False
        assert result.n_iter == 3
        assert isinstance(result.converged, bool)
        assert isinstance(result.n_iter, int)
        assert isinstance(result.diverged, bool)

    @pytest.mark.contract
    def test_scan_and_loop_agree_on_earliest_stop(self):
        init, X, tol = self._near_mle_setup()
        scan = BatchEMFitter(
            max_iter=20, tol=tol, verbose=0,
            e_step_backend="jax", m_step_backend="jax",
        ).fit(init, X)
        loop = BatchEMFitter(
            max_iter=20, tol=tol, verbose=0,
            e_step_backend="cpu", m_step_backend="cpu",
        ).fit(init, X)
        assert scan.converged is True and loop.converged is True
        assert scan.n_iter == loop.n_iter == 3

    @pytest.mark.contract
    def test_scan_does_not_diverge_after_convergence(self):
        """Post-convergence scan steps must not set diverged on an accepted model."""
        init, X, tol = self._near_mle_setup()
        fitter = BatchEMFitter(
            max_iter=20, tol=tol, verbose=0,
            e_step_backend="jax", m_step_backend="jax",
        )
        fitter._force_nonfinite_at_step = 4
        result = fitter.fit(init, X)
        assert result.converged is True
        assert result.diverged is False
        assert result.n_iter == 3

    @pytest.mark.contract
    def test_scan_does_not_converge_after_divergence(self):
        """Post-divergence scan padding must not set converged=True."""
        init, X, _ = self._near_mle_setup()
        fitter = BatchEMFitter(
            max_iter=5, tol=1e6, verbose=0,
            e_step_backend="jax", m_step_backend="jax",
        )
        fitter._force_nonfinite_at_step = 1
        result = fitter.fit(init, X)
        assert result.diverged is True
        assert result.converged is False
        assert result.n_iter == 1

class TestEMDivergenceGuard:
    """T7: non-finite iterate triggers diverged=True and keep-last-finite."""

    @staticmethod
    def _fit_with_forced_divergence(fitter, model, X, *, at_step: int):
        fitter._force_nonfinite_at_step = at_step
        return fitter.fit(model, X)

    @pytest.mark.parametrize("loop", ["scan", "python"])
    def test_diverged_keeps_last_finite(self, loop):
        X = _heavy_peaked_vg_1d()
        init = VarianceGamma.default_init(X)
        if loop == "scan":
            fitter = BatchEMFitter(
                max_iter=20, tol=1e-8, verbose=0,
                e_step_backend="jax", m_step_backend="jax",
            )
        else:
            fitter = BatchEMFitter(
                max_iter=20, tol=1e-8, verbose=0,
                e_step_backend="cpu", m_step_backend="cpu",
            )
        result = self._fit_with_forced_divergence(
            fitter, init, X, at_step=2)
        assert result.diverged is True
        assert result.solver_failed is False
        assert not result.converged
        _assert_model_finite(result.model)
        assert int(result.n_iter) >= 1
        assert jnp.any(~jnp.isfinite(result.param_changes))


def _tiny_vg():
    X = jnp.array([[-0.4], [0.2], [0.7], [-0.1], [0.3], [1.1], [-0.8], [0.0]])
    return VarianceGamma.default_init(X), X


class _SolverFailModel:
    """Delegates to a real mixture and fails the M-step like a dead solver."""

    def __init__(self, inner, exc):
        self._inner = inner
        self._exc = exc

    def replace(self, **kwargs):
        return _SolverFailModel(self._inner.replace(**kwargs), self._exc)

    def e_step(self, X, backend="jax"):
        return self._inner.e_step(X, backend=backend)

    def m_step(self, eta, **kwargs):
        raise self._exc

    def em_convergence_params(self):
        return self._inner.em_convergence_params()

    @property
    def mu(self):
        return self._inner.mu


class _NonfiniteMixingVG(VarianceGamma):
    def m_step(self, eta: NormalMixtureEta, **kwargs) -> "_NonfiniteMixingVG":
        return super().m_step(eta, **kwargs).replace(alpha=jnp.nan)


class TestEMSolverFailure:
    """A failed inner solve is solver_failed, not a silent NaN model."""

    @pytest.mark.parametrize("loop", ["scan", "python"])
    def test_nonfinite_mixing_keeps_last_finite(self, loop):
        init, X = _tiny_vg()
        init = _NonfiniteMixingVG(init.joint)
        if loop == "scan":
            backends = dict(e_step_backend="jax", m_step_backend="jax", verbose=0)
        else:
            backends = dict(e_step_backend="cpu", m_step_backend="cpu", verbose=0)
        result = BatchEMFitter(max_iter=5, tol=1e-12, **backends).fit(init, X)
        assert result.solver_failed is True
        assert result.diverged is False
        assert result.converged is False
        assert result.n_iter == 1
        _assert_model_finite(result.model)
        for got, ref in zip(jax.tree.leaves(result.model), jax.tree.leaves(init), strict=True):
            np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))

    @pytest.mark.parametrize("exc", [
        SolverDidNotConverge("not inverted"),
        ValueError("GIG domain"),
    ])
    @pytest.mark.parametrize("loop", ["cpu", "eager_jax"])
    def test_solver_exception_keeps_last_finite(self, exc, loop):
        init, X = _tiny_vg()
        if loop == "cpu":
            fitter = BatchEMFitter(
                max_iter=4, tol=1e-12, verbose=0,
                e_step_backend="cpu", m_step_backend="cpu",
            )
        else:
            fitter = BatchEMFitter(
                max_iter=4, tol=1e-12, verbose=2,
                e_step_backend="jax", m_step_backend="jax",
            )
        result = fitter.fit(_SolverFailModel(init, exc), X)
        assert result.solver_failed is True
        assert result.diverged is False
        assert result.converged is False
        assert result.n_iter == 1
        for got, ref in zip(
            jax.tree.leaves(result.model._inner), jax.tree.leaves(init), strict=True,
        ):
            np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))

    def test_unrelated_runtimeerror_propagates(self):
        init, X = _tiny_vg()
        with pytest.raises(RuntimeError, match="boom"):
            BatchEMFitter(
                max_iter=4, tol=1e-12, verbose=0,
                e_step_backend="cpu", m_step_backend="cpu",
            ).fit(_SolverFailModel(init, RuntimeError("boom")), X)

    @pytest.mark.parametrize("exc", [
        SolverDidNotConverge("not inverted"),
        ValueError("GIG domain"),
    ])
    def test_cpu_gh_warm_failure_keeps_gig_and_continues(self, exc, monkeypatch):
        from normix import GeneralizedHyperbolic
        from normix.distributions.generalized_inverse_gaussian import GIG

        model = GeneralizedHyperbolic.from_classical(
            mu=jnp.zeros(1), gamma=jnp.zeros(1), sigma=jnp.eye(1),
            p=1.0, a=1.0, b=1.0,
        )
        X = jnp.array([[0.2], [-0.4], [0.1], [0.5], [-0.2], [0.0]])

        def fail(cls, eta, **kwargs):
            raise exc

        monkeypatch.setattr(GIG, "from_expectation", classmethod(fail))
        updated = model.m_step_subordinator(model.e_step(X).eta, backend="cpu")
        np.testing.assert_allclose(float(updated.p), 1.0)
        np.testing.assert_allclose(float(updated.a), 1.0)
        np.testing.assert_allclose(float(updated.b), 1.0)
        result = BatchEMFitter(
            max_iter=2, tol=1e-18, verbose=0,
            e_step_backend="jax", m_step_backend="cpu",
        ).fit(model, X)
        assert result.solver_failed is False
        assert result.diverged is False
        assert result.n_iter == 2
        np.testing.assert_allclose(float(result.model.p), 1.0)
        np.testing.assert_allclose(float(result.model.a), 1.0)
        np.testing.assert_allclose(float(result.model.b), 1.0)

    @pytest.mark.parametrize("factor", [False, True])
    @pytest.mark.parametrize("exc_type", [RuntimeError, TypeError, ValueError, SolverDidNotConverge])
    def test_gh_warm_failure_exception_contract(self, factor, exc_type, monkeypatch):
        from normix import FactorGeneralizedHyperbolic, GeneralizedHyperbolic, GIG

        common = dict(mu=jnp.zeros(2), gamma=jnp.zeros(2), p=1.0, a=1.0, b=1.0)
        model = (FactorGeneralizedHyperbolic.from_classical(
            **common, F=jnp.array([[0.3], [0.2]]), D=jnp.ones(2)) if factor else
            GeneralizedHyperbolic.from_classical(**common, sigma=jnp.eye(2)))
        eta = model.compute_eta_from_model()
        error = exc_type("injected GIG failure")

        def fail(cls, *args, **kwargs):
            raise error

        monkeypatch.setattr(GIG, "from_expectation", classmethod(fail))
        if exc_type in (ValueError, SolverDidNotConverge):
            actual = model.m_step_subordinator(eta, backend="cpu")
            for got, expected in zip(jax.tree.leaves(actual), jax.tree.leaves(model), strict=True):
                np.testing.assert_array_equal(got, expected)
        else:
            with pytest.raises(exc_type, match="injected GIG failure") as caught:
                model.m_step_subordinator(eta, backend="cpu")
            assert caught.value is error

    def test_real_gig_domain_error_follows_solver_failure(self):
        """An eager GIG moment-domain ValueError uses the item-2 paths."""
        from types import SimpleNamespace

        from normix import GeneralizedHyperbolic
        from normix.distributions.generalized_inverse_gaussian import GIG

        bad = jnp.array([0.0, 1.0, 1.0])
        with pytest.raises(ValueError, match="GIG.from_expectation"):
            GIG.from_expectation(bad)

        model = GeneralizedHyperbolic.from_classical(
            mu=jnp.zeros(1), gamma=jnp.zeros(1), sigma=jnp.eye(1),
            p=1.0, a=1.0, b=1.0,
        )
        eta = SimpleNamespace(E_log_Y=bad[0], E_inv_Y=bad[1], E_Y=bad[2])
        kept = model.m_step_subordinator(eta, backend="cpu")
        np.testing.assert_allclose(float(kept.p), 1.0)
        np.testing.assert_allclose(float(kept.a), 1.0)
        np.testing.assert_allclose(float(kept.b), 1.0)

        init, X = _tiny_vg()

        class _RealDomain:
            def __init__(self, inner):
                self._inner = inner

            def replace(self, **kwargs):
                return _RealDomain(self._inner.replace(**kwargs))

            def e_step(self, X, backend="jax"):
                return self._inner.e_step(X, backend=backend)

            def m_step(self, eta, **kwargs):
                GIG.from_expectation(bad)
                return self._inner

            def em_convergence_params(self):
                return self._inner.em_convergence_params()

            @property
            def mu(self):
                return self._inner.mu

        result = BatchEMFitter(
            max_iter=3, tol=1e-12, verbose=2,
            e_step_backend="jax", m_step_backend="jax",
        ).fit(_RealDomain(init), X)
        assert result.solver_failed is True
        assert result.diverged is False
        assert result.n_iter == 1


def _review_vg_setup(scale: float = 1.0):
    """2026-09-05 review VG: Gamma(0.7, rate=0.7), n=2000, seed 13, init α=β=2."""
    rng = np.random.default_rng(13)
    y = rng.gamma(0.7, 1.0 / 0.7, 2000)
    x = (np.sqrt(y) * rng.normal(size=2000))[:, None] * scale
    X = jnp.asarray(x, dtype=jnp.float64)
    init = VarianceGamma.from_classical(
        mu=X.mean(axis=0), gamma=jnp.zeros(1),
        sigma=jnp.atleast_2d(X.var()), alpha=2.0, beta=2.0,
    )
    return init, X


class TestAitkenRemaining:
    """Aitken remaining gap formula (geometric sequence)."""

    def test_geometric_half(self):
        from normix.fitting.em import _aitken_remaining
        # ℓ = 0, 1, 1.5 → Δ1=1, Δ2=0.5, a=0.5 → remaining = 0.5
        rem = _aitken_remaining(
            jnp.asarray(1.5), jnp.asarray(1.0), jnp.asarray(0.0))
        np.testing.assert_allclose(float(rem), 0.5, rtol=1e-12)

    def test_stalled_is_zero(self):
        from normix.fitting.em import _aitken_remaining
        rem = _aitken_remaining(
            jnp.asarray(-1.2), jnp.asarray(-1.2), jnp.asarray(-1.2))
        np.testing.assert_allclose(float(rem), 0.0, atol=1e-15)

    def test_negative_delta_does_not_stop(self):
        from normix.fitting.em import _aitken_remaining
        rem = _aitken_remaining(
            jnp.asarray(0.9), jnp.asarray(1.0), jnp.asarray(0.0))
        assert float(rem) == np.inf


class TestReviewVGAitken:
    """Review VG 2000-obs case: default tol must not stop at α≈1.59."""

    def test_default_tol_and_continuation(self):
        init, X = _review_vg_setup()
        result = init.fit(
            X, max_iter=80, verbose=0,
            e_step_backend="cpu", m_step_backend="cpu",
        )
        alpha = float(result.model.joint.subordinator().alpha)
        assert result.n_iter > 3
        assert not (result.converged and abs(alpha - 1.59) < 0.1), (
            f"stopped at α={alpha:.4f} with converged={result.converged} "
            f"after {result.n_iter} iters (review false stop was α≈1.59)"
        )
        continued = result.model.fit(
            X, max_iter=50, tol=1e-8, verbose=0,
            e_step_backend="cpu", m_step_backend="cpu",
        )
        alpha2 = float(continued.model.joint.subordinator().alpha)
        np.testing.assert_allclose(alpha2, 0.7, atol=0.15)

    def test_unit_scale_does_not_stop_after_one_iter(self):
        """Data × 0.001 must not stop after one iteration from the hybrid-RMS floor."""
        init, X = _review_vg_setup(scale=0.001)
        result = init.fit(
            X, max_iter=80, verbose=0,
            e_step_backend="cpu", m_step_backend="cpu",
        )
        assert result.n_iter > 1
        if result.converged:
            assert result.n_iter >= 3


class TestConjugacyMeanLogLik:
    """E-step conjugacy ℓ_n matches mean log_prob (GIG-convention ψ)."""

    _MU = jnp.array([0.0, 0.2])
    _GAMMA = jnp.array([0.3, -0.1])
    _SIGMA = jnp.array([[1.0, 0.2], [0.2, 1.0]])
    _F = jnp.array([[0.8], [0.4]])
    _D = jnp.array([0.5, 0.6])

    @staticmethod
    def _models():
        from normix.distributions.normal_inverse_gamma import (
            FactorNormalInverseGamma, NormalInverseGamma,
        )
        from normix.distributions.normal_inverse_gaussian import (
            FactorNormalInverseGaussian, NormalInverseGaussian,
        )
        from normix.distributions.variance_gamma import FactorVarianceGamma
        from normix.distributions.generalized_hyperbolic import (
            FactorGeneralizedHyperbolic,
        )
        mu, g, S = (
            TestConjugacyMeanLogLik._MU,
            TestConjugacyMeanLogLik._GAMMA,
            TestConjugacyMeanLogLik._SIGMA,
        )
        F, D = TestConjugacyMeanLogLik._F, TestConjugacyMeanLogLik._D
        return [
            GeneralizedHyperbolic.from_classical(
                mu=mu, gamma=g, sigma=S, p=-0.5, a=1.5, b=1.0),
            VarianceGamma.from_classical(
                mu=mu, gamma=g, sigma=S, alpha=2.0, beta=1.5),
            NormalInverseGamma.from_classical(
                mu=mu, gamma=g, sigma=S, alpha=3.0, beta=1.0),
            NormalInverseGaussian.from_classical(
                mu=mu, gamma=g, sigma=S, mu_ig=1.0, lam=1.5),
            FactorGeneralizedHyperbolic.from_classical(
                mu=mu, gamma=g, F=F, D=D, p=-0.5, a=1.5, b=1.0),
            FactorVarianceGamma.from_classical(
                mu=mu, gamma=g, F=F, D=D, alpha=2.0, beta=1.5),
            FactorNormalInverseGamma.from_classical(
                mu=mu, gamma=g, F=F, D=D, alpha=3.0, beta=1.0),
            FactorNormalInverseGaussian.from_classical(
                mu=mu, gamma=g, F=F, D=D, mu_ig=1.0, lam=1.5),
        ]

    @pytest.mark.parametrize("backend", ["jax", "cpu"])
    def test_estep_log_lik_matches_marginal(self, backend):
        rtol = 1e-8 if backend == "jax" else 1e-7
        atol = 1e-8 if backend == "jax" else 1e-7
        for model in self._models():
            X = model.rvs(80, seed=4)
            estep = model.e_step(X, backend=backend)
            mll = float(model.marginal_log_likelihood(X))
            np.testing.assert_allclose(
                float(estep.log_lik), mll, rtol=rtol, atol=atol,
                err_msg=f"{type(model).__name__} backend={backend}",
            )

    @pytest.mark.parametrize("loop", ["scan", "python"])
    def test_track_ll_length_equals_n_iter(self, loop):
        true = VarianceGamma.from_classical(
            mu=jnp.array([0.5]), gamma=jnp.array([0.3]),
            sigma=jnp.array([[1.0]]), alpha=2.0, beta=1.0,
        )
        X = true.rvs(400, seed=1)
        kwargs = dict(max_iter=20, tol=1e-3, verbose=0, track_ll=True)
        if loop == "scan":
            kwargs.update(e_step_backend="jax", m_step_backend="jax")
        else:
            kwargs.update(e_step_backend="cpu", m_step_backend="cpu")
        result = BatchEMFitter(**kwargs).fit(true, X)
        assert result.log_likelihoods is not None
        assert result.log_likelihoods.shape[0] == int(result.n_iter)
        assert result.param_changes.shape[0] == int(result.n_iter)


def _assert_host_flags(result, *, converged, diverged, solver_failed):
    assert result.converged is converged
    assert result.diverged is diverged
    assert result.solver_failed is solver_failed
    assert type(result.n_iter) is int
    assert isinstance(result.elapsed_time, float)
    assert result.elapsed_time > 0
    assert len(result.param_changes) == result.n_iter


def _short_vg(n=32, seed=0):
    true = VarianceGamma.from_classical(
        mu=jnp.array([0.2]), gamma=jnp.array([0.1]),
        sigma=jnp.array([[1.0]]), alpha=2.0, beta=1.0,
    )
    init = VarianceGamma.from_classical(
        mu=jnp.zeros(1), gamma=jnp.zeros(1),
        sigma=jnp.eye(1), alpha=2.0, beta=1.0,
    )
    return init, true.rvs(n, seed=seed)


def _fit_path(path, init, X, **kwargs):
    if path == "scan":
        kwargs.update(e_step_backend="jax", m_step_backend="jax")
    else:
        kwargs.update(e_step_backend="cpu", m_step_backend="cpu")
    return BatchEMFitter(**kwargs).fit(init, X)


def _path_backends(path):
    if path == "scan":
        return {"e_step_backend": "jax", "m_step_backend": "jax"}
    return {"e_step_backend": "cpu", "m_step_backend": "cpu"}


def _attempt_objectives(path, init, X, n_steps):
    result = BatchEMFitter(
        max_iter=n_steps, tol=1e-12, verbose=0, track_ll=True,
        **_path_backends(path),
    ).fit(init, X)
    return np.asarray(result.log_likelihoods)


@pytest.mark.contract
class TestEMFitHistoryContract:
    """Pinned scan and Python-loop history lengths."""

    @pytest.mark.parametrize("path", ["scan", "loop"])
    def test_converged_result_field_types(self, path):
        init, X = _short_vg()
        result = _fit_path(
            path, init, X, max_iter=8, tol=1e-2, verbose=0, track_ll=False,
        )
        _assert_host_flags(result, converged=True, diverged=False, solver_failed=False)
        assert result.n_iter == 3
        assert result.log_likelihoods is None
        assert np.asarray(result.param_changes).dtype == np.float64

    @pytest.mark.parametrize("path", ["scan", "loop"])
    @pytest.mark.parametrize("at_step", [1, 2])
    def test_failed_step_ll(self, path, at_step):
        init, X = _short_vg(16, seed=2)
        attempted = _attempt_objectives(path, init, X, at_step)
        assert attempted.shape == (at_step,)
        fitter = BatchEMFitter(
            max_iter=5, tol=1e-12, verbose=0, track_ll=True,
            **_path_backends(path),
        )
        fitter._force_nonfinite_at_step = at_step
        result = fitter.fit(init, X)
        _assert_host_flags(result, converged=False, diverged=True, solver_failed=False)
        assert result.n_iter == at_step
        changes = np.asarray(result.param_changes)
        assert np.isnan(changes[-1])
        if at_step > 1:
            assert np.isfinite(changes[:-1]).all()
        ll = np.asarray(result.log_likelihoods)
        assert ll.shape == (at_step,)
        np.testing.assert_array_equal(ll[:-1], attempted[:-1])
        assert np.isnan(ll[-1])
        accepted = _fit_path(path, init, X, max_iter=at_step - 1, tol=1e-12, track_ll=True)
        np.testing.assert_array_equal(changes[:-1], accepted.param_changes)
        assert eqx.tree_equal(result.model, accepted.model)

    @pytest.mark.parametrize("path", ["scan", "loop"])
    def test_nonfinite_mixing_ll(self, path):
        """A finite E-step objective is recorded only when the M-step succeeds."""
        init, X = _short_vg(16, seed=3)
        direct = np.asarray(init.marginal_log_likelihood(X))
        attempted = _attempt_objectives(path, init, X, 1)
        np.testing.assert_allclose(attempted, direct, rtol=0, atol=1e-12)
        result = _fit_path(
            path, _NonfiniteMixingVG(init.joint), X, max_iter=4, tol=1e-12, verbose=0, track_ll=True,
        )
        _assert_host_flags(result, converged=False, diverged=False, solver_failed=True)
        assert result.n_iter == 1
        assert np.isfinite(np.asarray(result.param_changes)).all()
        np.testing.assert_array_equal(result.log_likelihoods, [np.nan])

    @pytest.mark.parametrize("exc_type", [SolverDidNotConverge, ValueError])
    def test_solver_exception_loop_records_nan(self, exc_type):
        init, X = _short_vg(16, seed=4)
        result = _fit_path(
            "loop", _SolverFailModel(init, exc_type("injected")), X,
            max_iter=3, tol=1e-12, verbose=0, track_ll=True,
        )
        _assert_host_flags(result, converged=False, diverged=False, solver_failed=True)
        assert result.n_iter == 1
        assert np.isnan(np.asarray(result.param_changes)).all()
        np.testing.assert_array_equal(result.log_likelihoods, [np.nan])

    @pytest.mark.parametrize("exc_type", [SolverDidNotConverge, ValueError])
    def test_solver_exception_scan_raises(self, exc_type):
        class RaisingVG(VarianceGamma):
            def m_step(self, eta: NormalMixtureEta, **kwargs) -> "RaisingVG":
                raise exc_type("injected")

        model, X = _short_vg(16, seed=4)
        init = RaisingVG(model.joint)
        with pytest.raises(exc_type):
            _fit_path(
                "scan", init, X, max_iter=3, tol=1e-12, verbose=0, track_ll=True,
            )

    def test_summary_only_ll(self, capsys):
        """Each summary prints the final accepted objective without storing a history."""
        init, X = _short_vg()
        scan_full = _fit_path(
            "scan", init, X, max_iter=8, tol=1e-2, verbose=0, track_ll=True,
        )
        scan_summary = _fit_path(
            "scan", init, X, max_iter=8, tol=1e-2, verbose=1, track_ll=False,
        )
        scan_output = capsys.readouterr().out
        loop_full = _fit_path(
            "loop", init, X, max_iter=8, tol=1e-2, verbose=0, track_ll=True,
        )
        loop_summary = _fit_path(
            "loop", init, X, max_iter=8, tol=1e-2, verbose=1, track_ll=False,
        )
        assert scan_full.n_iter > 1
        assert scan_summary.n_iter == loop_summary.n_iter == scan_full.n_iter
        assert loop_full.n_iter == scan_full.n_iter
        assert scan_summary.converged is True
        assert loop_summary.converged is True
        assert isinstance(scan_summary.elapsed_time, float)
        assert isinstance(loop_summary.elapsed_time, float)
        scan_ll = np.asarray(scan_full.log_likelihoods)
        loop_ll = np.asarray(loop_full.log_likelihoods)
        assert scan_summary.log_likelihoods is None
        assert loop_summary.log_likelihoods is None
        assert f"E-step LL={scan_ll[-1]:.6f}" in scan_output
        assert f"E-step LL={loop_ll[-1]:.6f}" in capsys.readouterr().out

    @pytest.mark.parametrize("path", ["scan", "loop"])
    @pytest.mark.parametrize("at_step", [1, 2])
    def test_summary_after_failed_step(self, path, at_step, capsys):
        init, X = _short_vg(16, seed=2)
        attempted = _attempt_objectives(path, init, X, at_step)
        fitter = BatchEMFitter(
            max_iter=5, tol=1e-12, verbose=1, track_ll=False,
            **_path_backends(path),
        )
        fitter._force_nonfinite_at_step = at_step
        result = fitter.fit(init, X)
        assert result.n_iter == at_step
        assert result.log_likelihoods is None
        out = capsys.readouterr().out
        if at_step == 1:
            assert "E-step LL=" not in out
        else:
            assert f"E-step LL={attempted[at_step - 2]:.6f}" in out

    @pytest.mark.parametrize("path", ["scan", "loop"])
    def test_nan_objective_ll(self, path):
        class NanObjectiveVG(VarianceGamma):
            def e_step(self, *args, **kwargs) -> EStepResult:
                estep = super().e_step(*args, **kwargs)
                return EStepResult(estep.eta, jnp.asarray(jnp.nan))

        model, X = _short_vg(16, seed=5)
        init = NanObjectiveVG(model.joint)
        result = _fit_path(
            path, init, X, max_iter=3, tol=1e-12, verbose=0, track_ll=True,
        )
        _assert_host_flags(result, converged=False, diverged=True, solver_failed=False)
        assert result.n_iter == 1
        ll = np.asarray(result.log_likelihoods)
        assert ll.shape == (1,)
        assert np.isnan(ll).all()
        summary = _fit_path(
            path, init, X, max_iter=3, tol=1e-12, verbose=1, track_ll=False,
        )
        assert summary.log_likelihoods is None

    @pytest.mark.parametrize("path", ["scan", "loop"])
    def test_zero_iter_budget(self, path):
        model, X = _zero_budget_sample()
        result = _fit_path(path, model, X, max_iter=0, verbose=0, track_ll=False)
        _assert_host_flags(result, converged=False, diverged=False, solver_failed=False)
        assert result.n_iter == 0
        assert np.asarray(result.param_changes).shape == (0,)
        assert result.param_changes.dtype == jnp.float64
        assert result.log_likelihoods is None

    def test_zero_budget_ll(self):
        model, X = _zero_budget_sample()
        scan = _fit_path("scan", model, X, max_iter=0, verbose=0, track_ll=True)
        loop = _fit_path("loop", model, X, max_iter=0, verbose=0, track_ll=True)
        assert np.asarray(scan.log_likelihoods).shape == (0,)
        assert scan.log_likelihoods.dtype == jnp.float64
        assert loop.log_likelihoods.shape == (0,)
        assert loop.log_likelihoods.dtype == jnp.float64
        scan_summary = _fit_path(
            "scan", model, X, max_iter=0, verbose=1, track_ll=False,
        )
        loop_summary = _fit_path(
            "loop", model, X, max_iter=0, verbose=1, track_ll=False,
        )
        assert scan_summary.log_likelihoods is None
        assert scan_summary.n_iter == 0
        assert loop_summary.log_likelihoods is None

    @pytest.mark.parametrize("track_ll", [False, True])
    def test_zero_iter_verbose_table(self, track_ll: bool, capsys: pytest.CaptureFixture[str]) -> None:
        model, X = _zero_budget_sample()
        result = BatchEMFitter(
            max_iter=0, verbose=2, track_ll=track_ll,
            e_step_backend="jax", m_step_backend="jax",
        ).fit(model, X)
        assert result.n_iter == 0
        assert result.param_changes.shape == (0,)
        if track_ll:
            assert result.log_likelihoods.shape == (0,)
        else:
            assert result.log_likelihoods is None
        assert "after 0 iterations" in capsys.readouterr().out


@pytest.mark.contract
def test_fit_reuses_scan_trace() -> None:
    model, X = _short_vg(17)
    weights = jnp.arange(1, 18, dtype=jnp.float64)
    options = dict(
        max_iter=2, track_ll=True, regularization="det_sigma_x",
        e_step_backend="jax", m_step_backend="jax", m_step_kwargs={"alpha_min": 1.1},
    )
    fitter = BatchEMFitter(**options)
    first = fitter.fit(model, X, sample_weight=weights)
    other_options = dict(
        options, max_iter=np.int64(2), track_ll=np.bool_(True),
        m_step_backend=np.str_("jax"), m_step_kwargs={"alpha_min": np.float64(1.1)},
    )
    other_model = model.replace(sigma=jnp.array([[2.0]]))
    other_X, other_weights = 2 * X, weights[::-1]
    with jax.no_tracing():
        repeat = fitter.fit(model, X, sample_weight=weights)
        fresh = BatchEMFitter(tol=1e-8, **other_options).fit(
            other_model, other_X, sample_weight=other_weights,
        )
    np.testing.assert_array_equal(repeat.param_changes, first.param_changes)
    assert fresh.n_iter == first.n_iter == 2
    assert not np.array_equal(fresh.param_changes, first.param_changes)


@pytest.mark.contract
@pytest.mark.parametrize("path", ["scan", "loop"])
def test_fit_restores_large_location(path: str) -> None:
    model, _ = _zero_budget_sample()
    X = jnp.array([[-1.0], [-0.25], [0.75], [1.5]])
    shift = 1e6
    fit = _fit_path(path, model, X, max_iter=2, track_ll=True)
    shifted = _fit_path(
        path, model.replace(mu=model.mu + shift), X + shift, max_iter=2, track_ll=True,
    )
    assert eqx.tree_equal(shifted.model, fit.model.replace(mu=fit.model.mu + shift))
    np.testing.assert_array_equal(shifted.param_changes, fit.param_changes)
    np.testing.assert_array_equal(shifted.log_likelihoods, fit.log_likelihoods)
    _assert_host_flags(shifted, converged=False, diverged=False, solver_failed=False)
    assert shifted.n_iter == fit.n_iter == 2


@pytest.mark.contract
def test_eager_result_pickle_roundtrip() -> None:
    model, X = _zero_budget_sample()
    result = _fit_path("scan", model, X, max_iter=2, track_ll=True)
    restored = pickle.loads(pickle.dumps(result))
    assert type(restored) is type(result)
    assert eqx.tree_equal(restored.model, result.model)
    _assert_host_flags(restored, converged=False, diverged=False, solver_failed=False)
    assert restored.n_iter == result.n_iter == 2
    assert restored.elapsed_time == result.elapsed_time
    np.testing.assert_array_equal(restored.param_changes, result.param_changes)
    np.testing.assert_array_equal(restored.log_likelihoods, result.log_likelihoods)


def _zero_budget_sample():
    model = VarianceGamma.from_classical(
        mu=jnp.zeros(1), gamma=jnp.zeros(1),
        sigma=jnp.eye(1), alpha=2.0, beta=1.0,
    )
    X = jnp.array([[0.1], [-0.2], [0.3], [0.0]])
    return model, X


_SUB_FIELDS = {
    "vg": ("alpha", "beta"),
    "nig": ("mu_ig", "lam"),
    "gh": ("p", "a", "b"),
}

_GOLDEN_ATOL = {
    "mu": 2.5e-15,
    "gamma": 1.3e-15,
    "L": 6.7e-16,
    "param_changes": 1.9e-15,
    "log_likelihoods": 4.5e-15,
    "alpha": 1.7e-14,
    "beta": 8.9e-15,
    "mu_ig": 6.7e-16,
    "lam": 1.8e-15,
    "p": 4.0e-14,
    "a": 2.6e-14,
    "b": 3.7e-14,
}

_FROZEN_X = {
    "vg": [
        -1.0418456487293843, 0.18925370322428317, 0.906868212085076,
        0.6554802143609298, -0.737137748286605, 2.3129454204718325,
        0.4198136182824441, -0.7252857311457509, 0.5285211091624764,
        -1.4408444007002728, -0.8419919455504292, -1.584900785255902,
    ],
    "nig": [
        -0.29342972809864554, 0.21363598050393323, 0.5633124027174397,
        0.5618797349023439, -0.3704281988729594, 1.1750980641606492,
        0.3844171427189752, -0.6026795879800049, 0.19905633788836632,
        -1.23092836973176, -0.23572438132177484, -0.4568351609459995,
    ],
    "gh": [
        -0.48653474166554145, 0.16989402663129827, 0.6765959291248832,
        0.6317742561725426, -0.6410627462732965, 1.5777296605024396,
        0.8551170890597578, -0.5051500388713686, 0.3587824186851875,
        -2.1005415252959407, -1.413329149764917, -0.39859350865515963,
    ],
}

_JAX_FIT_GOLDEN = {
    ("vg", "unweighted"): {
        "mu": [-0.21836231013702465],
        "gamma": [0.05598561480844959],
        "L": [[0.8636784035360429]],
        "sub": {"alpha": 2.666811318270002, "beta": 1.4205543382798416},
        "param_changes": [0.05124037353318095, 0.0638136573074758, 0.09539862664572506],
        "log_likelihoods": None,
    },
    ("vg", "weighted"): {
        "mu": [-0.4800987790594069],
        "gamma": [0.12485280525412412],
        "L": [[0.8644838786133144]],
        "sub": {"alpha": 2.733902104702831, "beta": 1.4380231491443},
        "param_changes": [0.0987007373517557, 0.1405147773364108, 0.19285699917442492],
        "log_likelihoods": None,
    },
    ("vg", "track_ll"): {
        "mu": [-0.21836231013702465],
        "gamma": [0.05598561480844959],
        "L": [[0.8636784035360429]],
        "sub": {"alpha": 2.666811318270002, "beta": 1.4205543382798416},
        "param_changes": [0.05124037353318095, 0.0638136573074758, 0.09539862664572506],
        "log_likelihoods": [-1.5821541730967104, -1.5572506699264284, -1.547875907840715],
    },
    ("nig", "unweighted"): {
        "mu": [-0.00855493990816165],
        "gamma": [0.001067855357528292],
        "L": [[0.770523650332432]],
        "sub": {"mu_ig": 0.7829957780773671, "lam": 1.0970066487239412},
        "param_changes": [0.10009702580169139, 0.014672281292876819, 0.0032031915966298525],
        "log_likelihoods": None,
    },
    ("nig", "weighted"): {
        "mu": [-0.1133426219352198],
        "gamma": [0.029448631397770212],
        "L": [[0.7817335901107506]],
        "sub": {"mu_ig": 0.7951371320991386, "lam": 1.0952094077861652},
        "param_changes": [0.09341914340971202, 0.03700251940831186, 0.034034418430044615],
        "log_likelihoods": None,
    },
    ("nig", "track_ll"): {
        "mu": [-0.00855493990816165],
        "gamma": [0.001067855357528292],
        "L": [[0.770523650332432]],
        "sub": {"mu_ig": 0.7829957780773671, "lam": 1.0970066487239412},
        "param_changes": [0.10009702580169139, 0.014672281292876819, 0.0032031915966298525],
        "log_likelihoods": [-1.0473767866863857, -0.9794505562020325, -0.9743832783377934],
    },
    ("gh", "unweighted"): {
        "mu": [0.15483864550825444],
        "gamma": [-0.15259243035394388],
        "L": [[0.790601260091923]],
        "sub": {"p": 0.9825796650249011, "a": 1.8252641296852292, "b": 1.218059740505729},
        "param_changes": [0.08747430427735803, 0.049031944727467205, 0.046888107728206035],
        "log_likelihoods": None,
    },
    ("gh", "weighted"): {
        "mu": [0.04939854286111828],
        "gamma": [-0.16283902636209438],
        "L": [[0.8323858962242359]],
        "sub": {"p": 1.2192933185641162, "a": 1.9565927496614548, "b": 1.0881794829734592},
        "param_changes": [0.12836376517071804, 0.020130536613313463, 0.02314452744881853],
        "log_likelihoods": None,
    },
    ("gh", "track_ll"): {
        "mu": [0.15483864550825444],
        "gamma": [-0.15259243035394388],
        "L": [[0.790601260091923]],
        "sub": {"p": 0.9825796650249011, "a": 1.8252641296852292, "b": 1.218059740505729},
        "param_changes": [0.08747430427735803, 0.049031944727467205, 0.046888107728206035],
        "log_likelihoods": [-1.4751480763682439, -1.4241316564222797, -1.4193297657000785],
    },
}


def _golden_fit(family, mode):
    if family == "vg":
        dist = VarianceGamma
        params = dict(alpha=2.0, beta=1.0)
    elif family == "nig":
        dist = NormalInverseGaussian
        params = dict(mu_ig=1.0, lam=1.0)
    else:
        dist = GeneralizedHyperbolic
        params = dict(p=1.0, a=1.5, b=1.0)
    data = jnp.asarray(_FROZEN_X[family], dtype=jnp.float64)[:, None]
    init = dist.from_classical(
        mu=jnp.zeros(1), gamma=jnp.zeros(1), sigma=jnp.eye(1), **params,
    )
    weights = jnp.linspace(0.5, 1.5, data.shape[0]) if mode == "weighted" else None
    return BatchEMFitter(
        max_iter=3, tol=1e-12, verbose=0, track_ll=(mode == "track_ll"),
        e_step_backend="jax", m_step_backend="jax",
    ).fit(init, data, sample_weight=weights)


def _assert_golden(actual, expected, name):
    np.testing.assert_allclose(
        np.asarray(actual), np.asarray(expected),
        rtol=0, atol=_GOLDEN_ATOL[name],
    )


@pytest.mark.contract
@pytest.mark.parametrize("family", ["vg", "nig", "gh"])
@pytest.mark.parametrize("mode", ["unweighted", "weighted", "track_ll"])
def test_golden_jax_jax_fit(family, mode):
    """Three-step jax/jax fit on frozen rows.

    Each tolerance is twice the largest absolute gap between the default
    CPU ISA and ``XLA_FLAGS=--xla_cpu_max_isa=AVX``.
    That gap is rounded up to two significant figures.
    It was measured on JAX 0.9.1 and one CPU.
    """
    expected = _JAX_FIT_GOLDEN[(family, mode)]
    result = _golden_fit(family, mode)
    _assert_host_flags(result, converged=False, diverged=False, solver_failed=False)
    assert result.n_iter == 3
    model = result.model
    _assert_golden(model.mu, expected["mu"], "mu")
    _assert_golden(model.gamma, expected["gamma"], "gamma")
    _assert_golden(model.L_Sigma, expected["L"], "L")
    for name in _SUB_FIELDS[family]:
        _assert_golden(getattr(model, name), expected["sub"][name], name)
    _assert_golden(result.param_changes, expected["param_changes"], "param_changes")
    if expected["log_likelihoods"] is None:
        assert result.log_likelihoods is None
    else:
        _assert_golden(result.log_likelihoods, expected["log_likelihoods"], "log_likelihoods")
