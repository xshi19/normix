"""
Tests for normix/fitting/solvers.py.

Tests the new solve_bregman / solve_bregman_multistart API across:
  - A trivial quadratic f(θ) = ½‖θ‖² (known closed-form solution θ* = η)
  - Gamma distribution (closed-form ψ, verify against from_expectation)
  - GIG distribution (all solver variants and multi-start)
"""
from dataclasses import FrozenInstanceError

import numpy as np
import pytest
import jax
import jax.numpy as jnp

from normix.fitting import solvers
from normix.fitting.solvers import (
    BregmanResult,
    SolverDidNotConverge,
    _REASON_NAMES,
    _setup_reparam,
    bregman_objective,
    solve_bregman,
    solve_bregman_multistart,
)
from normix.utils.constants import KKT_NEAR_GAP, GIG_INIT_RATE_THETA_MAX

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def quadratic_f(theta: jax.Array) -> jax.Array:
    """f(θ) = ½‖θ‖²  →  ∇f(θ) = θ  →  θ* = η."""
    return 0.5 * jnp.dot(theta, theta)

def quadratic_grad(theta_np: np.ndarray) -> np.ndarray:
    """CPU gradient of quadratic_f."""
    return theta_np.copy()

# ---------------------------------------------------------------------------
# BregmanResult
# ---------------------------------------------------------------------------

class TestBregmanResult:

    def test_fields(self):
        r = BregmanResult(
            theta=jnp.array([1.0, 2.0]),
            fun=0.5, grad_norm=1e-12, num_steps=10, converged=True,
        )
        assert r.converged
        assert r.num_steps == 10
        np.testing.assert_allclose(r.theta, [1.0, 2.0])

    def test_immutable(self):
        r = BregmanResult(theta=jnp.zeros(2), fun=0.0,
                          grad_norm=0.0, num_steps=0, converged=True)
        with pytest.raises(FrozenInstanceError):
            r.fun = 1.0  # frozen dataclass


@pytest.mark.contract
def test_multistart_final_retry_preserves_derivative_callbacks(monkeypatch):
    starts = [jnp.array([0.0]), jnp.array([1.0])]
    calls = []
    result = BregmanResult(theta=jnp.array([2.0]), fun=-2.0, grad_norm=0.0,
                          num_steps=1, converged=True)

    def hess(theta):
        return np.eye(len(theta))

    def attempt(f, eta, theta0, **kwargs):
        calls.append((theta0, kwargs))
        if len(calls) <= len(starts):
            raise ValueError("retry this start")
        return result

    monkeypatch.setattr(solvers, "solve_bregman", attempt)
    actual = solve_bregman_multistart(
        quadratic_f, jnp.array([2.0]), starts, backend="cpu", method="newton",
        grad_fn=quadratic_grad, hess_fn=hess, max_steps=7, tol=1e-9)
    np.testing.assert_array_equal(actual.theta, result.theta)
    assert actual.converged
    assert len(calls) == len(starts) + 1
    np.testing.assert_array_equal(calls[-1][0], starts[0])
    for _, kwargs in calls:
        assert kwargs.get("grad_fn") is quadratic_grad
        assert kwargs.get("hess_fn") is hess
        assert kwargs == calls[0][1]


@pytest.mark.contract
def test_multistart_propagates_unexpected_failure(monkeypatch):
    attempts = []

    def fail(f, eta, theta0, **kwargs):
        attempts.append(theta0)
        raise RuntimeError("unexpected solver failure")

    monkeypatch.setattr(solvers, "solve_bregman", fail)
    starts = [jnp.array([0.0]), jnp.array([1.0])]
    with pytest.raises(RuntimeError, match="unexpected solver failure"):
        solve_bregman_multistart(quadratic_f, jnp.array([2.0]), starts, backend="cpu")
    assert len(attempts) == 1


# ---------------------------------------------------------------------------
# bregman_objective
# ---------------------------------------------------------------------------

class TestBregmanObjective:

    def test_quadratic(self):
        theta = jnp.array([1.0, 2.0])
        eta = jnp.array([0.5, 1.5])
        val = bregman_objective(theta, eta, quadratic_f)
        expected = 0.5 * (1.0**2 + 2.0**2) - (1.0 * 0.5 + 2.0 * 1.5)
        np.testing.assert_allclose(float(val), expected, rtol=1e-10)

    def test_minimum_at_eta(self):
        eta = jnp.array([1.0, -1.0])
        val_at_min = bregman_objective(eta, eta, quadratic_f)
        np.testing.assert_allclose(float(val_at_min), -0.5 * float(jnp.dot(eta, eta)),
                                   rtol=1e-10)

# ---------------------------------------------------------------------------
# _setup_reparam
# ---------------------------------------------------------------------------

class TestSetupReparam:

    def test_no_bounds(self):
        theta = jnp.array([1.0, -2.0])
        phi0, to_theta, to_phi = _setup_reparam(theta, None)
        np.testing.assert_allclose(phi0, theta)
        np.testing.assert_allclose(to_theta(phi0), theta)
        np.testing.assert_allclose(to_phi(theta), theta)

    def test_neg_exp_bound(self):
        # (-inf, 0): theta = -exp(phi)
        theta = jnp.array([-0.5, -2.0])
        bounds = (jnp.array([-jnp.inf, -jnp.inf]), jnp.array([0.0, 0.0]))
        phi0, to_theta, to_phi = _setup_reparam(theta, bounds)
        # round-trip
        theta_rt = to_theta(phi0)
        np.testing.assert_allclose(theta_rt, theta, rtol=1e-10)
        # all reconstructed values should be negative
        assert float(theta_rt[0]) < 0
        assert float(theta_rt[1]) < 0

    def test_pos_exp_bound(self):
        theta = jnp.array([2.0, 3.0])
        bounds = (jnp.array([0.0, 0.0]), jnp.array([jnp.inf, jnp.inf]))
        phi0, to_theta, to_phi = _setup_reparam(theta, bounds)
        theta_rt = to_theta(phi0)
        np.testing.assert_allclose(theta_rt, theta, rtol=1e-10)
        assert float(theta_rt[0]) > 0

    def test_mixed_bounds(self):
        theta = jnp.array([1.0, -0.5, -0.3])
        bounds = (jnp.array([-jnp.inf, -jnp.inf, -jnp.inf]), jnp.array([jnp.inf, 0.0, 0.0]))
        phi0, to_theta, to_phi = _setup_reparam(theta, bounds)
        theta_rt = to_theta(phi0)
        np.testing.assert_allclose(theta_rt, theta, rtol=1e-10)

    def test_bounded_interval(self):
        theta = jnp.array([0.3])
        bounds = (jnp.array([0.0]), jnp.array([1.0]))
        phi0, to_theta, to_phi = _setup_reparam(theta, bounds)
        theta_rt = to_theta(phi0)
        np.testing.assert_allclose(theta_rt, theta, rtol=1e-6)
        # enforce constraint
        assert 0.0 < float(theta_rt[0]) < 1.0

# ---------------------------------------------------------------------------
# Quadratic tests: known closed-form solution θ* = η
# ---------------------------------------------------------------------------

ETA_QUAD = jnp.array([1.0, -2.0, 0.5])
THETA0_QUAD = jnp.zeros(3)

class TestSolveBregmanQuadratic:
    """For f(θ)=½‖θ‖², min_θ [f(θ)−θ·η] has θ*=η analytically."""

    @pytest.mark.parametrize("method", ["newton", "lbfgs", "bfgs"])
    def test_jax_unconstrained(self, method):
        r = solve_bregman(quadratic_f, ETA_QUAD, THETA0_QUAD,
                          backend="jax", method=method, max_steps=100, tol=1e-8)
        assert isinstance(r, BregmanResult)
        np.testing.assert_allclose(r.theta, ETA_QUAD, rtol=1e-5, atol=1e-7)

    @pytest.mark.parametrize("method", ["lbfgs", "bfgs"])
    def test_cpu_hybrid(self, method):
        r = solve_bregman(quadratic_f, ETA_QUAD, THETA0_QUAD,
                          backend="cpu", method=method, max_steps=200, tol=1e-8)
        np.testing.assert_allclose(r.theta, ETA_QUAD, rtol=1e-5, atol=1e-7)

    def test_cpu_with_grad_fn(self):
        eta = jnp.array([1.0, -2.0])
        theta0 = jnp.zeros(2)
        r = solve_bregman(
            lambda t: 0.5 * jnp.dot(t, t),
            eta, theta0,
            backend="cpu", method="lbfgs", max_steps=200, tol=1e-8,
            grad_fn=lambda t: t.copy(),  # ∇f = θ  for quadratic
        )
        np.testing.assert_allclose(r.theta, eta, rtol=1e-5, atol=1e-7)

    def test_cpu_newton_with_hess_fn(self):
        """CPU Newton requires hess_fn."""
        eta = jnp.array([1.0, -2.0])
        theta0 = jnp.zeros(2)
        r = solve_bregman(
            lambda t: 0.5 * jnp.dot(t, t),
            eta, theta0,
            backend="cpu", method="newton", max_steps=50, tol=1e-8,
            grad_fn=lambda t: t.copy(),
            hess_fn=lambda t: np.eye(2),
        )
        np.testing.assert_allclose(r.theta, eta, rtol=1e-5, atol=1e-7)

    def test_with_bounds_lbfgs(self):
        # η = [−0.5] should be found even with bound (−∞, 0).
        eta = jnp.array([-0.5])
        theta0 = jnp.array([-0.4])
        bounds = (jnp.array([-jnp.inf]), jnp.array([0.0]))
        r = solve_bregman(
            lambda t: 0.5 * jnp.dot(t, t),
            eta, theta0,
            backend="jax", method="lbfgs", bounds=bounds, max_steps=200, tol=1e-8,
        )
        np.testing.assert_allclose(r.theta, eta, rtol=1e-5, atol=1e-7)
        # constraint satisfied
        assert float(r.theta[0]) < 0

    def test_result_fun_near_minimum(self):
        r = solve_bregman(quadratic_f, ETA_QUAD, THETA0_QUAD,
                          backend="jax", method="lbfgs", max_steps=200, tol=1e-10)
        # At θ*=η: f(θ*)−θ*·η = ½‖η‖² − η·η = −½‖η‖²
        expected_fun = -0.5 * float(jnp.dot(ETA_QUAD, ETA_QUAD))
        np.testing.assert_allclose(r.fun, expected_fun, rtol=1e-5)

    def test_jax_newton_with_analytical_grad_hess(self):
        """JAX Newton uses provided grad_fn + hess_fn in theta-space."""
        eta = jnp.array([1.0, -2.0, 0.5])
        theta0 = jnp.zeros(3)
        r = solve_bregman(
            quadratic_f, eta, theta0,
            backend="jax", method="newton", max_steps=50, tol=1e-8,
            grad_fn=lambda t: t,         # ∇f = θ for quadratic
            hess_fn=lambda t: jnp.eye(3),  # ∇²f = I for quadratic
        )
        np.testing.assert_allclose(r.theta, eta, rtol=1e-5, atol=1e-7)

    def test_jax_newton_reports_steps_until_stop(self):
        """One Newton step that lands inside tol reports 1, not the budget."""
        eta = jnp.array([1.0, -2.0])
        r = solve_bregman(
            quadratic_f, eta, jnp.zeros(2),
            backend="jax", method="newton", max_steps=40, tol=1e-4,
            grad_fn=lambda t: t,
            hess_fn=lambda t: jnp.eye(2),
        )
        assert _REASON_NAMES[int(np.asarray(r.reason))] == "converged"
        assert int(np.asarray(r.num_steps)) == 1
        assert float(r.kkt_residual) < 1e-4
        np.testing.assert_allclose(r.theta, eta, atol=1e-4)
        assert bool(np.asarray(r.converged))

    def test_jax_newton_max_steps_reason(self):
        def cosh_sum(theta):
            return jnp.sum(jnp.cosh(theta))

        r = solve_bregman(
            cosh_sum, jnp.array([0.0]), jnp.array([2.0]),
            backend="jax", method="newton", max_steps=1, tol=1e-12,
        )
        assert _REASON_NAMES[int(np.asarray(r.reason))] == "max_steps"
        assert int(np.asarray(r.num_steps)) == 1
        assert not bool(np.asarray(r.converged))
        assert float(r.kkt_residual) > 1e-3


def _cpu_quad_grad(theta):
    return np.asarray(theta, dtype=np.float64).copy()


def _cpu_quad_hess(theta):
    return np.eye(np.asarray(theta).shape[0])


def test_cpu_bfgs_and_newton_honour_bounds():
    """The unconstrained minimizer is θ=1. A θ≤0 constraint must hold it."""
    eta = jnp.array([1.0])
    theta0 = jnp.array([-0.5])
    bounds = (jnp.array([-jnp.inf]), jnp.array([0.0]))

    def objective(theta):
        return 0.5 * jnp.dot(theta, theta)

    for method, hess in (("bfgs", None), ("newton", _cpu_quad_hess), ("lbfgs", None)):
        r = solve_bregman(
            objective, eta, theta0,
            backend="cpu", method=method, bounds=bounds,
            max_steps=80, tol=1e-8,
            grad_fn=_cpu_quad_grad, hess_fn=hess,
        )
        assert float(r.theta[0]) <= 1e-8, method
        assert float(r.theta[0]) > -1e-3, method
        assert bool(np.asarray(r.converged)), method


@pytest.mark.contract
class TestCpuNewtonPolish:
    @pytest.fixture(autouse=True)
    def stalled_trust_exact(self, monkeypatch):
        from scipy.optimize import OptimizeResult

        def minimize(fun, x0, *, method, jac, **kwargs):
            assert method == "trust-exact"
            return OptimizeResult(x=x0, fun=fun(x0), jac=jac(x0), status=2, nit=3)

        monkeypatch.setattr("scipy.optimize.minimize", minimize)

    @pytest.mark.parametrize("offset", [0.0, 2.0**40])
    def test_recovers_strict_root(self, offset):
        theta = np.array([2.0])
        eta = theta + 2.0**-20

        def objective(t):
            return offset + 0.5 * np.dot(t, t)

        r = solve_bregman(
            objective, eta, theta, backend="cpu", method="newton",
            bounds=(np.zeros(1), np.full(1, np.inf)), max_steps=4,
            grad_fn=_cpu_quad_grad, hess_fn=_cpu_quad_hess,
        )
        np.testing.assert_array_equal(r.theta, eta)
        assert r.fun == offset - 0.5 * np.dot(eta, eta)
        if offset:
            assert r.fun == objective(theta) - np.dot(theta, eta)
        assert r.grad_norm == r.kkt_residual == 0.0
        assert r.num_steps == 4
        assert r.converged
        assert _REASON_NAMES[int(r.reason)] == "converged"

    @pytest.mark.parametrize("start, residual, budget, reason", [
        pytest.param(1.0, 1e-12, 4, "converged", id="strict"),
        pytest.param(KKT_NEAR_GAP / 2, 1e-6, 4, "atol", id="near-bound"),
        pytest.param(5e-7, 1e-6, 4, "atol", id="would-cross-bound"),
        pytest.param(1.0, 1e-6, 3, "atol", id="exhausted"),
        pytest.param(1.0, 1e-3, 4, "max_steps", id="outside-atol"),
    ])
    def test_skips_polish(self, start, residual, budget, reason):
        def unexpected_hessian(theta):
            pytest.fail("Ineligible candidate entered the Newton polish")

        theta = np.array([start])
        r = solve_bregman(
            quadratic_f, theta - residual, theta, backend="cpu", method="newton",
            bounds=(np.zeros(1), np.full(1, np.inf)), max_steps=budget,
            grad_fn=_cpu_quad_grad, hess_fn=unexpected_hessian,
        )
        np.testing.assert_allclose(r.theta, theta, rtol=1e-15, atol=0.0)
        assert r.num_steps == 3
        assert r.kkt_residual == pytest.approx(residual, abs=1e-16)
        assert _REASON_NAMES[int(r.reason)] == reason

    def test_accepts_hessian_roundoff(self):
        hessian = np.array([[1.0, 1e-16], [-1e-16, 1.0]])
        r = solve_bregman(
            quadratic_f, np.zeros(2), np.array([1e-6, 0.0]), backend="cpu", method="newton",
            grad_fn=_cpu_quad_grad, hess_fn=lambda t: hessian,
        )
        assert r.num_steps == 4
        assert r.kkt_residual == 0.0
        assert _REASON_NAMES[int(r.reason)] == "converged"

    @pytest.mark.parametrize("hessian", [
        np.diag([1.0, 0.0]), np.diag([1.0, np.nan]),
        np.diag([1.0, -1.0]), np.array([[1.0, 0.25], [0.0, 1.0]]),
    ], ids=["singular", "nonfinite", "indefinite", "asymmetric"])
    def test_rejects_invalid_hessian(self, hessian):
        theta = np.array([1e-6, 0.0])
        r = solve_bregman(
            quadratic_f, np.zeros(2), theta, backend="cpu", method="newton",
            grad_fn=_cpu_quad_grad, hess_fn=lambda t: hessian,
        )
        np.testing.assert_array_equal(r.theta, theta)
        assert r.fun == 0.5 * np.dot(theta, theta)
        assert r.grad_norm == r.kkt_residual == 1e-6
        assert r.num_steps == 3
        assert r.converged
        assert _REASON_NAMES[int(r.reason)] == "atol"

    def test_rejects_infeasible_trial_before_evaluation(self):
        def objective(t):
            assert t[0] >= 0.0
            return 0.5e-6 * np.dot(t, t)

        r = solve_bregman(
            objective, np.array([-1e-6]), np.ones(1), backend="cpu", method="newton",
            bounds=(np.zeros(1), np.full(1, np.inf)),
            grad_fn=lambda t: 1e-6 * t, hess_fn=lambda t: 1e-6 * np.eye(1),
        )
        np.testing.assert_array_equal(r.theta, [1.0])
        assert r.num_steps == 3
        assert r.kkt_residual == 2e-6


def test_damped_hessian_scales_with_trace():
    """Ridge is λ tr(H)/n, not an absolute 1e-6."""
    from normix.fitting.solvers import _damped_hessian
    from normix.utils.constants import HESSIAN_DAMPING

    H = 1e-8 * jnp.eye(3)
    Hs = np.asarray(_damped_hessian(H))
    ridge = HESSIAN_DAMPING * 1e-8
    np.testing.assert_allclose(np.diag(Hs), 1e-8 + ridge)
    assert ridge < 1e-12


@pytest.mark.contract
def test_jax_newton_accepts_full_step_under_cancellation():
    eta = jnp.array([100001.0])
    r = solve_bregman(
        lambda t: quadratic_f(t) + quadratic_f(eta),
        eta, eta + 2e-6, method="newton", max_steps=1, tol=1e-10,
        grad_fn=lambda t: t, hess_fn=lambda t: jnp.eye(1),
    )
    assert r.kkt_residual < 1e-10


@pytest.mark.contract
def test_armijo_cancellation_scale():
    assert solvers._armijo_accept(1.0 + 1e-7, 1.0, 0.0, scale=1e8)
    assert not solvers._armijo_accept(1.0 + 1e-5, 1.0, 0.0, scale=1e8)
    assert not solvers._armijo_accept(1.0, np.inf, 0.0, scale=1e8)


@pytest.mark.contract
@pytest.mark.parametrize("scale", [np.inf, np.nan])
def test_armijo_nonfinite_scale(scale):
    assert not solvers._armijo_accept(1.01, 1.0, 0.0, scale=scale)
    assert solvers._armijo_accept(0.99, 1.0, 0.0, scale=scale)


@pytest.mark.contract
@pytest.mark.parametrize("f0", [-10.0, -1.0, 0.0, 1.0, 10.0])
def test_backtrack_accepts_rounding_noise(f0):
    """A few ulps of trial noise must not shrink a near-optimal step."""
    phi = jnp.array([1e-9])
    delta = phi

    def objective(x):
        noise = jnp.where(x[0] != phi[0], 4e-16 * max(abs(f0), 1.0), 0.0)
        return f0 + 0.5 * x[0] ** 2 + noise

    alpha = jax.jit(lambda: solvers._backtrack(
        objective, phi, delta, objective(phi), jnp.dot(phi, delta),
    ))()
    assert float(alpha) == 1.0


@pytest.mark.contract
@pytest.mark.parametrize("bad_trial", [jnp.nan, jnp.inf, -jnp.inf, 1.01])
def test_backtrack_rejects_nonfinite_or_increasing_trials(bad_trial):
    def objective(x):
        return jnp.where(x[0] < 0.0, bad_trial, x[0] ** 2)

    alpha = jax.jit(lambda: solvers._backtrack(
        objective, jnp.array([1.0]), jnp.array([2.0]), jnp.array(1.0),
        jnp.array(4.0),
    ))()
    assert float(alpha) == 0.5


@pytest.mark.contract
@pytest.mark.parametrize("analytical", [False, True])
def test_newton_skips_line_search_at_converged_start(monkeypatch, analytical):
    def unexpected_backtrack(*args, **kwargs):
        pytest.fail("An already converged start entered the line search")

    monkeypatch.setattr(solvers, "_backtrack", unexpected_backtrack)
    eta = jnp.array([1.0, -2.0])
    with jax.disable_jit():
        result = solve_bregman(
            quadratic_f, eta, eta, method="newton",
            grad_fn=(lambda t: t) if analytical else None,
            hess_fn=(lambda t: jnp.eye(t.size)) if analytical else None,
        )
    assert result.converged
    assert int(result.num_steps) == 0
    np.testing.assert_array_equal(result.theta, eta)


@pytest.mark.contract
def test_newton_lm_bounds_backtracking_work(monkeypatch):
    """Rejected full LM steps must not each run a complete line search."""
    backtrack = solvers._backtrack
    halvings = []

    def counted_backtrack(*args, **kwargs):
        alpha = backtrack(*args, **kwargs)
        halvings.append(round(-np.log2(float(alpha))))
        return alpha

    monkeypatch.setattr(solvers, "_backtrack", counted_backtrack)
    with jax.disable_jit():
        result = solve_bregman(
            lambda t: jnp.where(t[0] == 1.0, 1.0, 2.0),
            jnp.zeros(1), jnp.ones(1), method="newton", max_steps=1,
            grad_fn=lambda t: jnp.ones_like(t),
            hess_fn=lambda t: jnp.eye(t.size),
        )
    assert int(result.num_steps) == 1
    assert len(halvings) <= 2
    assert sum(halvings) <= 68


@pytest.mark.contract
@pytest.mark.parametrize("noisy", [False, True])
def test_gig_rounding_backtracking_budget(monkeypatch, noisy):
    """Count actual halvings with eager JAX loops; no host callbacks."""
    from normix import GIG

    target = GIG(-1.0, 0.1, 10.0)
    warm = GIG(-0.75, 0.15, 5.0)
    backtrack = solvers._backtrack
    newton = solvers._jax_newton_raw
    halvings = []
    results = []

    def counted_backtrack(obj, phi, delta, f0, slope, **kwargs):
        def objective(x):
            value = obj(x)
            noise = 4e-16 * jnp.maximum(jnp.abs(f0), 1.0) if noisy else 0.0
            return value + noise

        alpha = backtrack(objective, phi, delta, f0, slope, **kwargs)
        halvings.append(round(-np.log2(float(alpha))))
        assert sum(halvings) <= 20, halvings
        return alpha

    def counted_newton(*args, **kwargs):
        result = newton(*args, **kwargs)
        results.append(result)
        return result

    monkeypatch.setattr(solvers, "_backtrack", counted_backtrack)
    monkeypatch.setattr(solvers, "_jax_newton_raw", counted_newton)
    with jax.disable_jit():
        fitted = GIG.from_expectation(
            target.expectation_params(), theta0=warm.natural_params(),
            maxiter=15, tol=1e-10,
        )
    assert len(results) == 1
    _, _, _, converged, num_steps, kkt, _ = results[0]
    assert converged
    assert float(kkt) < 1e-10
    assert int(num_steps) <= 10
    np.testing.assert_allclose(
        fitted.natural_params(), target.natural_params(), rtol=1e-7, atol=1e-9,
    )


@pytest.mark.contract
def test_gig_rounding_jit_vmap_grad():
    from normix import GIG

    warm = GIG(-0.75, 0.15, 5.0).natural_params()
    targets = [GIG(-1.0, 0.1, 10.0), GIG(-0.75, 0.15, 5.0)]
    eta = jnp.stack([target.expectation_params() for target in targets])

    def invert(target):
        return GIG.from_expectation(
            target, theta0=warm, maxiter=15, tol=1e-10,
        ).natural_params()

    def value_and_grad(target):
        return invert(target), jax.grad(lambda e: jnp.sum(invert(e)))(target)

    batched = jax.jit(jax.vmap(value_and_grad))
    theta, derivative = batched(eta)
    np.testing.assert_allclose(
        theta, jnp.stack([target.natural_params() for target in targets]),
        rtol=1e-7, atol=1e-9,
    )
    reference = np.stack([
        np.linalg.solve(np.asarray(target.fisher_information()), np.ones(3))
        for target in targets
    ])
    np.testing.assert_allclose(derivative, reference, rtol=1e-7, atol=1e-8)
    assert "callback" not in str(jax.make_jaxpr(batched)(eta))


# ---------------------------------------------------------------------------
# Gamma distribution tests
# ---------------------------------------------------------------------------

class TestSolveBregmanGamma:
    """Gamma has closed-form from_expectation; verify solvers match."""

    def setup_method(self):
        from normix import Gamma
        self.alpha, self.beta = 3.0, 2.0
        g = Gamma(alpha=self.alpha, beta=self.beta)
        self.eta = g.expectation_params()
        self.theta_true = g.natural_params()
        self.f = g._log_partition_from_theta

    @pytest.mark.parametrize("method", ["newton", "lbfgs", "bfgs"])
    def test_jax_backend(self, method):
        theta0 = jnp.array([0.0, -1.0])
        bounds = (jnp.array([-jnp.inf, -jnp.inf]), jnp.array([jnp.inf, 0.0]))
        r = solve_bregman(
            self.f, self.eta, theta0,
            backend="jax", method=method, bounds=bounds, max_steps=200, tol=1e-9,
        )
        np.testing.assert_allclose(r.theta, self.theta_true, rtol=1e-5)

    @pytest.mark.parametrize("method", ["lbfgs", "bfgs"])
    def test_cpu_backend(self, method):
        theta0 = jnp.array([0.0, -1.0])
        bounds = (jnp.array([-jnp.inf, -jnp.inf]), jnp.array([jnp.inf, 0.0]))
        r = solve_bregman(
            self.f, self.eta, theta0,
            backend="cpu", method=method, bounds=bounds, max_steps=300, tol=1e-9,
        )
        np.testing.assert_allclose(r.theta, self.theta_true, rtol=1e-5)

# ---------------------------------------------------------------------------
# GIG distribution tests
# ---------------------------------------------------------------------------

class TestSolveBregmanGIG:
    """GIG is the hard case — tests all solver variants."""

    def setup_method(self):
        from normix import GIG
        self.p, self.a, self.b = 0.5, 1.0, 1.0
        gig = GIG(p=self.p, a=self.a, b=self.b)
        self.eta = gig.expectation_params()
        self.theta_true = gig.natural_params()
        self.bounds = GIG._theta_bounds()
        # warm theta0 that's close to truth
        self.theta0 = self.theta_true + jnp.array([0.1, -0.1, -0.1])

    def _check(self, result):
        """Verify GIG round-trip."""
        from normix import GIG
        gig2 = GIG.from_natural(result.theta)
        np.testing.assert_allclose(float(gig2.p), self.p, rtol=1e-4)
        np.testing.assert_allclose(float(gig2.a), self.a, rtol=1e-4)
        np.testing.assert_allclose(float(gig2.b), self.b, rtol=1e-4)

    @pytest.mark.parametrize("backend,method", [
        ("jax", "newton"),
        pytest.param("jax", "lbfgs", marks=pytest.mark.slow),
        pytest.param("jax", "bfgs", marks=pytest.mark.slow),
        pytest.param("cpu", "lbfgs", marks=pytest.mark.slow),
    ])
    def test_from_expectation_warm_start(self, backend, method):
        from normix import GIG
        gig2 = GIG.from_expectation(
            self.eta, theta0=self.theta_true,
            backend=backend, method=method, maxiter=200,
        )
        np.testing.assert_allclose(float(gig2.p), self.p, rtol=1e-4)
        np.testing.assert_allclose(float(gig2.a), self.a, rtol=1e-4)
        np.testing.assert_allclose(float(gig2.b), self.b, rtol=1e-4)

    def test_from_expectation_cold_start(self):
        from normix import GIG
        gig2 = GIG.from_expectation(self.eta)
        np.testing.assert_allclose(float(gig2.p), self.p, rtol=1e-3)

    def test_solve_bregman_jax_newton(self):
        from normix import GIG
        r = solve_bregman(
            GIG._log_partition_from_theta, self.eta, self.theta0,
            backend="jax", method="newton",
            bounds=self.bounds, max_steps=30, tol=1e-9,
        )
        self._check(r)

    @pytest.mark.slow
    def test_solve_bregman_cpu_hybrid(self):
        from normix import GIG
        r = solve_bregman(
            GIG._log_partition_from_theta, self.eta, self.theta0,
            backend="cpu", method="lbfgs",
            bounds=self.bounds, max_steps=200, tol=1e-9,
        )
        self._check(r)

    def test_solve_bregman_cpu_pure_grad(self):
        """Use GIG triad CPU classmethods directly with solver."""
        from normix import GIG
        r = solve_bregman(
            GIG._log_partition_cpu, self.eta, self.theta0,
            backend="cpu", method="lbfgs",
            bounds=self.bounds, max_steps=200, tol=1e-9,
            grad_fn=GIG._grad_log_partition_cpu,
        )
        self._check(r)

    def test_solve_bregman_jax_newton_with_analytical_hessian(self):
        """JAX Newton + GIG analytical Hessian via hess_fn."""
        from normix import GIG
        r = solve_bregman(
            GIG._log_partition_from_theta, self.eta, self.theta0,
            backend="jax", method="newton",
            bounds=self.bounds, max_steps=50, tol=1e-9,
            grad_fn=GIG._grad_log_partition,
            hess_fn=GIG._hessian_log_partition,
        )
        self._check(r)

    @pytest.mark.parametrize("z", [100.0, 100.0 + 109 * np.spacing(100.0)])
    def test_jax_newton_concentrated_recovers_p(self, z):
        """Relative ridge is on H_θ, so a=b=100 still recovers p.

        Damping H_φ used tr(H_φ)~O(z) and walked p the wrong way.
        """
        from normix import GIG
        gig = GIG(p=0.5, a=z, b=z)
        eta = gig.expectation_params()
        theta_true = gig.natural_params()
        theta0 = theta_true + jnp.array([0.1, 0.0, 0.0])
        r = solve_bregman(
            GIG._log_partition_from_theta, eta, theta0,
            backend="jax", method="newton",
            bounds=GIG._theta_bounds(), max_steps=50, tol=1e-9,
            grad_fn=GIG._grad_log_partition,
            hess_fn=GIG._hessian_log_partition,
        )
        gig2 = GIG.from_natural(r.theta)
        np.testing.assert_allclose(float(gig2.p), 0.5, rtol=1e-3)
        assert bool(r.converged)

    def test_jax_lbfgs_at_solution(self):
        from normix import GIG
        r = solve_bregman(
            GIG._log_partition_from_theta, self.eta, self.theta_true,
            backend="jax", method="lbfgs",
            bounds=self.bounds, max_steps=500, tol=1e-9,
        )
        assert r.converged or r.grad_norm < 1e-6

# ---------------------------------------------------------------------------
# Multi-start tests
# ---------------------------------------------------------------------------

class TestSolveBregmanMultistart:

    @pytest.mark.contract
    def test_newton_stops_after_convergence(self):
        result = solve_bregman(
            quadratic_f, jnp.array([1.0, -0.5]), jnp.zeros(2),
            method='newton', max_steps=30,
        )
        assert result.converged
        assert result.num_steps < 5

    @pytest.mark.contract
    @pytest.mark.parametrize('method', ['newton', 'lbfgs', 'bfgs'])
    def test_multistart_stops_after_first_finite_convergence(self, method):
        visited = []

        def objective(theta):
            jax.debug.callback(lambda value: visited.append(float(value)), theta[0])
            return quadratic_f(theta)

        result = solve_bregman_multistart(
            objective, jnp.array([1.0]), jnp.array([[0.0], [1000.0]]),
            method=method, max_steps=10,
        )
        result.theta.block_until_ready()
        jax.effects_barrier()
        np.testing.assert_allclose(result.theta, [1.0], atol=1e-8)
        assert result.converged
        assert max(visited) < 2.0

    @pytest.mark.contract
    @pytest.mark.parametrize('method', ['newton', 'lbfgs', 'bfgs'])
    def test_multistart_reuses_trace(self, method):
        traces = []

        def objective(theta):
            traces.append(None)
            return quadratic_f(theta)

        seeds = jnp.array([[0.0], [2.0]])
        for target in (1.0, 1.5):
            result = solve_bregman_multistart(
                objective, jnp.array([target]), seeds, method=method, max_steps=10,
                tol=1e-10 if target == 1.0 else 1e-12,
            )
            np.testing.assert_allclose(result.theta, [target], atol=1e-8)
            if target == 1.0:
                first_trace_count = len(traces)
        assert first_trace_count > 0
        assert len(traces) == first_trace_count

    @pytest.mark.contract
    @pytest.mark.parametrize('method', ['newton', 'lbfgs', 'bfgs'])
    @pytest.mark.parametrize('has_solution', [False, True])
    def test_multistart_skips_nonfinite_and_unconverged_starts(self, method, has_solution):
        seeds = [[jnp.nan], [-3.0], [0.5]]
        if has_solution:
            seeds.append([1.0])
        result = solve_bregman_multistart(
            quadratic_f, jnp.array([1.0]), jnp.array(seeds),
            method=method, max_steps=0,
        )
        np.testing.assert_allclose(result.theta, [1.0 if has_solution else 0.5])
        assert bool(result.converged) == has_solution

    @pytest.mark.contract
    @pytest.mark.parametrize('params', [(0.5, 1.0, 1.0), (-1.5, 2.0, 0.7), (2.5, 0.5, 3.0)])
    def test_gig_cold_start_newton_step_budget(self, params):
        from normix import GIG

        eta = GIG(*params).expectation_params()
        geom = jnp.sqrt(eta[1] * eta[2])
        scaled = jnp.array([eta[0] + 0.5 * jnp.log(eta[1] / eta[2]), geom, geom])
        result = solve_bregman_multistart(
            GIG._log_partition_from_theta, scaled, jnp.stack(GIG._initial_guesses(scaled)),
            method='newton', max_steps=30, tol=1e-12, bounds=GIG._theta_bounds(),
            grad_fn=GIG._grad_log_partition, hess_fn=GIG._hessian_log_partition,
        )
        assert result.converged
        assert result.num_steps < 25
        np.testing.assert_allclose(GIG._grad_log_partition(result.theta), scaled,
                                   rtol=1e-8, atol=1e-9)

    @pytest.mark.contract
    @pytest.mark.parametrize('solver', [solve_bregman_multistart, solve_bregman])
    @pytest.mark.parametrize('method', ['newton', 'lbfgs', 'bfgs'])
    @pytest.mark.parametrize('compiled', [False, True])
    def test_verbose_summary_is_trace_safe(self, solver, method, compiled, capsys):
        eta = jnp.array([1.0, -0.5])
        theta0 = jnp.zeros(2)
        if solver is solve_bregman_multistart:
            theta0 = jnp.stack([theta0, jnp.array([-1.0, 0.5])])

        def invert(target):
            return solver(
                quadratic_f, target, theta0, backend='jax', method=method,
                max_steps=20, tol=1e-8, verbose=1,
            ).theta

        if compiled:
            invert = jax.jit(invert)
        np.testing.assert_allclose(invert(eta), eta, rtol=1e-7, atol=1e-8)
        output = capsys.readouterr().out
        if compiled:
            assert output == ''
        else:
            assert 'converged' in output
            assert '|grad|=' in output

    @pytest.mark.contract
    @pytest.mark.parametrize('geom', [1e3, 1e6])
    @pytest.mark.parametrize('compiled', [False, True])
    def test_gig_initial_guesses_stay_inside_rate_bounds(self, geom, compiled):
        from normix import GIG

        initial_guesses = GIG._initial_guesses
        if compiled:
            initial_guesses = jax.jit(initial_guesses)
        seeds = np.asarray(initial_guesses(jnp.array([0.0, geom, geom])))

        assert np.isfinite(seeds).all()
        assert np.all(seeds[:, 1:] <= GIG_INIT_RATE_THETA_MAX)

    def test_jax_newton_vmap(self):
        """vmap multi-start on quadratic — all starts should converge."""
        eta = jnp.array([1.0, -0.5])
        # 4 starting points stacked
        theta0_batch = jnp.array([
            [0.0, 0.0],
            [2.0, -1.0],
            [-1.0, 0.5],
            [0.5, -0.3],
        ])
        r = solve_bregman_multistart(
            quadratic_f, eta, theta0_batch,
            backend="jax", method="newton",
            max_steps=50, tol=1e-8,
        )
        np.testing.assert_allclose(r.theta, eta, rtol=1e-5, atol=1e-7)

    def test_cpu_loop(self):
        """CPU for-loop multi-start on quadratic."""
        eta = jnp.array([1.0, -0.5])
        theta0_list = [jnp.array([0.0, 0.0]), jnp.array([2.0, -1.0])]
        r = solve_bregman_multistart(
            quadratic_f, eta, theta0_list,
            backend="cpu", method="lbfgs",
            max_steps=200, tol=1e-8,
        )
        np.testing.assert_allclose(r.theta, eta, rtol=1e-5, atol=1e-7)

    @pytest.mark.slow
    @pytest.mark.stress
    def test_gig_multistart_cold(self):
        """GIG cold-start multistart via CPU — recovered eta_hat should match eta."""
        from normix import GIG
        gig = GIG(p=0.5, a=1.0, b=1.0)
        eta = gig.expectation_params()
        geom = jnp.sqrt(eta[1] * eta[2])
        eta_scaled = jnp.array([eta[0] + 0.5 * jnp.log(eta[1] / eta[2]), geom, geom])

        # GIG._initial_guesses is now a staticmethod on the class
        theta0_list = GIG._initial_guesses(eta_scaled)
        processed = [jnp.asarray(t, dtype=jnp.float64) for t in theta0_list]
        r = solve_bregman_multistart(
            GIG._log_partition_cpu, eta_scaled, processed,
            backend="cpu", method="lbfgs",
            bounds=GIG._theta_bounds(),
            max_steps=300, tol=1e-9,
            grad_fn=GIG._grad_log_partition_cpu,
        )
        assert r.grad_norm < 1e-5

    def test_best_selected(self):
        """Verify the multistart returns the start with lowest objective."""
        eta = jnp.array([0.5])
        # Give one good start and one bad start
        good = jnp.array([0.4])
        bad = jnp.array([10.0])
        theta0_list = [bad, good]
        r = solve_bregman_multistart(
            lambda t: 0.5 * jnp.dot(t, t),
            eta, theta0_list,
            backend="cpu", method="lbfgs",
            max_steps=200, tol=1e-8,
        )
        np.testing.assert_allclose(r.theta, eta, rtol=1e-5, atol=1e-7)

# ---------------------------------------------------------------------------
# ExponentialFamily.from_expectation uses solve_bregman
# ---------------------------------------------------------------------------

class TestExponentialFamilyFromExpectation:
    """After removing jaxopt from base class, verify from_expectation still works."""

    def test_gamma_roundtrip(self):
        from normix import Gamma
        g = Gamma(alpha=3.0, beta=2.0)
        eta = g.expectation_params()
        g2 = Gamma.from_expectation(eta)
        np.testing.assert_allclose(float(g2.alpha), 3.0, rtol=1e-5)
        np.testing.assert_allclose(float(g2.beta), 2.0, rtol=1e-5)

    def test_inverse_gaussian_roundtrip(self):
        from normix import InverseGaussian
        ig = InverseGaussian(mu=2.0, lam=4.0)
        eta = ig.expectation_params()
        ig2 = InverseGaussian.from_expectation(eta)
        np.testing.assert_allclose(float(ig2.mu), 2.0, rtol=1e-6)
        np.testing.assert_allclose(float(ig2.lam), 4.0, rtol=1e-6)

    @pytest.mark.slow
    def test_gig_backend_and_method_args(self):
        """GIG from_expectation uses same backend/method args as base class."""
        from normix import GIG
        gig = GIG(p=0.5, a=1.0, b=1.0)
        eta = gig.expectation_params()
        gig2 = GIG.from_expectation(
            eta, backend="jax", method="lbfgs", theta0=gig.natural_params(),
        )
        np.testing.assert_allclose(float(gig2.p), 0.5, rtol=1e-4)

# ---------------------------------------------------------------------------
# Log-Partition Triad interface tests
# ---------------------------------------------------------------------------

class TestLogPartitionTriad:
    """Verify the triad classmethods agree with jax.grad / jax.hessian."""

    def test_gamma_grad_matches_jax_grad(self):
        from normix import Gamma
        g = Gamma(alpha=2.0, beta=3.0)
        theta = g.natural_params()
        grad_analytical = Gamma._grad_log_partition(theta)
        grad_jax = jax.grad(Gamma._log_partition_from_theta)(theta)
        np.testing.assert_allclose(grad_analytical, grad_jax, rtol=1e-10)

    def test_gamma_hessian_matches_jax_hessian(self):
        from normix import Gamma
        g = Gamma(alpha=2.0, beta=3.0)
        theta = g.natural_params()
        H_analytical = Gamma._hessian_log_partition(theta)
        H_jax = jax.hessian(Gamma._log_partition_from_theta)(theta)
        np.testing.assert_allclose(H_analytical, H_jax, rtol=1e-8)

    def test_inverse_gamma_grad_matches_jax_grad(self):
        from normix import InverseGamma
        ig = InverseGamma(alpha=3.0, beta=2.0)
        theta = ig.natural_params()
        grad_analytical = InverseGamma._grad_log_partition(theta)
        grad_jax = jax.grad(InverseGamma._log_partition_from_theta)(theta)
        np.testing.assert_allclose(grad_analytical, grad_jax, rtol=1e-10)

    def test_inverse_gamma_hessian_matches_jax_hessian(self):
        from normix import InverseGamma
        ig = InverseGamma(alpha=3.0, beta=2.0)
        theta = ig.natural_params()
        H_analytical = InverseGamma._hessian_log_partition(theta)
        H_jax = jax.hessian(InverseGamma._log_partition_from_theta)(theta)
        np.testing.assert_allclose(H_analytical, H_jax, rtol=1e-8)

    def test_inverse_gaussian_grad_matches_jax_grad(self):
        from normix import InverseGaussian
        ig = InverseGaussian(mu=2.0, lam=4.0)
        theta = ig.natural_params()
        grad_analytical = InverseGaussian._grad_log_partition(theta)
        grad_jax = jax.grad(InverseGaussian._log_partition_from_theta)(theta)
        np.testing.assert_allclose(grad_analytical, grad_jax, rtol=1e-10)

    def test_inverse_gaussian_hessian_matches_jax_hessian(self):
        from normix import InverseGaussian
        ig = InverseGaussian(mu=2.0, lam=4.0)
        theta = ig.natural_params()
        H_analytical = InverseGaussian._hessian_log_partition(theta)
        H_jax = jax.hessian(InverseGaussian._log_partition_from_theta)(theta)
        np.testing.assert_allclose(H_analytical, H_jax, rtol=1e-7)

    def test_gig_hessian_matches_fd(self):
        """GIG moment-bundle Hessian vs CPU twin / jax.hessian."""
        from normix import GIG
        gig = GIG(p=0.7, a=1.4, b=0.9)
        theta = gig.natural_params()
        H_analytical = np.asarray(GIG._hessian_log_partition(theta))
        H_cpu = np.asarray(GIG._hessian_log_partition_cpu(np.asarray(theta)))
        try:
            H_ad = np.asarray(jax.jit(jax.hessian(GIG._log_partition_from_theta))(theta))
            np.testing.assert_allclose(H_analytical, H_cpu, rtol=1e-10)
            np.testing.assert_allclose(H_analytical, H_ad, rtol=1e-9)
        finally:
            # Full jax.hessian through log_kv poisons later GH varentropy compiles.
            jax.clear_caches()

    def test_gig_hessian_finite_and_symmetric(self):
        """GIG analytical Hessian should be finite and symmetric."""
        from normix import GIG
        gig = GIG(p=1.0, a=1.0, b=1.0)
        theta = gig.natural_params()
        H = np.asarray(GIG._hessian_log_partition(theta))
        assert H.shape == (3, 3)
        assert np.all(np.isfinite(H))
        np.testing.assert_allclose(H, H.T, rtol=1e-12)

    def test_gig_cpu_grad_matches_jax_grad(self):
        """GIG CPU gradient matches JAX gradient."""
        from normix import GIG
        gig = GIG(p=1.0, a=1.0, b=1.0)
        theta = np.asarray(gig.natural_params(), dtype=np.float64)
        grad_cpu = GIG._grad_log_partition_cpu(theta)
        grad_jax = np.asarray(GIG._grad_log_partition(jnp.array(theta)))
        np.testing.assert_allclose(grad_cpu, grad_jax, rtol=1e-8)

    def test_fisher_information_backends_agree_gig(self):
        """GIG fisher_information jax/cpu agree (same moment bundle)."""
        from normix import GIG
        gig = GIG(p=0.7, a=1.4, b=0.9)
        FI_jax = np.asarray(gig.fisher_information(backend='jax'))
        FI_cpu = np.asarray(gig.fisher_information(backend='cpu'))
        try:
            H_ad = np.asarray(
                jax.jit(jax.hessian(GIG._log_partition_from_theta))(gig.natural_params()))
            np.testing.assert_allclose(FI_jax, FI_cpu, rtol=1e-10)
            np.testing.assert_allclose(FI_jax, H_ad, rtol=1e-9)
        finally:
            jax.clear_caches()

    def test_expectation_params_backends_agree(self):
        """expectation_params('jax') matches ('cpu') for all distributions."""
        from normix import Gamma, InverseGamma, InverseGaussian, GIG
        dists = [
            Gamma(alpha=2.0, beta=3.0),
            InverseGamma(alpha=3.0, beta=2.0),
            InverseGaussian(mu=2.0, lam=4.0),
            GIG(p=1.0, a=1.0, b=1.0),
        ]
        for dist in dists:
            eta_jax = np.asarray(dist.expectation_params(backend='jax'))
            eta_cpu = np.asarray(dist.expectation_params(backend='cpu'))
            np.testing.assert_allclose(eta_jax, eta_cpu, rtol=1e-8,
                                       err_msg=f"{type(dist).__name__} backend mismatch")


# ---------------------------------------------------------------------------
# JAX Newton: natural residual, GIG warm start, failed-solve contract
# ---------------------------------------------------------------------------

class TestJaxNewtonGaussAndResidual:
    """Regression for the φ-Hessian ascent step and the ‖g_φ‖ stop.

    The 1-D start has ‖Jᵀ g_θ‖_∞ ~ 10⁻¹² < tol while ‖g_θ‖_∞ ~ 1.
    The GIG start is GIG(0.5, 1, 1) from GIG(0, 10, 10).
    """

    @pytest.mark.contract
    def test_stops_on_natural_residual_near_bound(self):
        eta = jnp.array([-1.0])
        theta0 = jnp.array([-1e-12])
        bounds = (jnp.array([-jnp.inf]), jnp.array([0.0]))
        tol = 1e-10
        r = solve_bregman(
            quadratic_f, eta, theta0,
            backend="jax", method="newton", bounds=bounds,
            max_steps=500, tol=tol,
            grad_fn=lambda t: t,
            hess_fn=lambda t: jnp.eye(t.shape[-1], dtype=t.dtype),
        )
        theta = float(np.asarray(r.theta).reshape(-1)[0])
        natural = abs(theta - float(eta[0]))
        reported = float(np.asarray(r.grad_norm))
        np.testing.assert_allclose(theta, -1.0, atol=1e-8, rtol=0.0)
        np.testing.assert_allclose(reported, natural, rtol=1e-10, atol=1e-14)
        if bool(r.converged):
            assert natural < tol

    @pytest.mark.contract
    def test_jax_lbfgs_does_not_accept_phi_gradient(self):
        """jaxopt stops on ‖g_φ‖. That must not count as an inverted η."""
        eta = jnp.array([-1.0])
        theta0 = jnp.array([-1e-12])
        bounds = (jnp.array([-jnp.inf]), jnp.array([0.0]))
        r = solve_bregman(
            quadratic_f, eta, theta0,
            backend="jax", method="lbfgs", bounds=bounds,
            max_steps=500, tol=1e-10,
        )
        theta = float(np.asarray(r.theta).reshape(-1)[0])
        natural = abs(theta + 1.0)
        assert not bool(r.converged)
        assert natural > 0.1

    @pytest.mark.contract
    def test_bound_optimum_keeps_multiplier_in_grad_norm(self):
        """η = +1 is infeasible for θ ≤ 0. The multiplier stays O(1).

        Convergence is the free residual, not ‖g_φ‖ and not the multiplier.
        The reported grad_norm is still |θ − η|.
        """
        eta = jnp.array([1.0])
        theta0 = jnp.array([-0.5])
        bounds = (jnp.array([-jnp.inf]), jnp.array([0.0]))
        tol = 1e-10
        r = solve_bregman(
            quadratic_f, eta, theta0,
            backend="jax", method="newton", bounds=bounds,
            max_steps=500, tol=tol,
            grad_fn=lambda t: t,
            hess_fn=lambda t: jnp.eye(t.shape[-1], dtype=t.dtype),
        )
        theta = float(np.asarray(r.theta).reshape(-1)[0])
        natural = abs(theta - float(eta[0]))
        reported = float(np.asarray(r.grad_norm))
        assert -1e-6 < theta <= 0.0
        np.testing.assert_allclose(reported, natural, rtol=1e-8, atol=1e-8)
        assert bool(r.converged)
        assert natural > tol

    @pytest.mark.contract
    def test_gig_warm_start_inverts_expectation(self):
        from normix import GIG
        target = GIG(p=0.5, a=1.0, b=1.0)
        warm = GIG(p=0.0, a=10.0, b=10.0)
        rec = GIG.from_expectation(
            target.expectation_params(),
            theta0=warm.natural_params(),
            backend="jax", method="newton", maxiter=500,
        )
        np.testing.assert_allclose(float(rec.p), 0.5, rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(float(rec.a), 1.0, rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(float(rec.b), 1.0, rtol=1e-4, atol=1e-6)
        eta = np.asarray(target.expectation_params())
        eta_hat = np.asarray(rec.expectation_params())
        assert float(np.max(np.abs(eta_hat - eta))) < 1e-8

    @pytest.mark.contract
    def test_from_expectation_refuses_failed_solve(self):
        from normix import GIG
        target = GIG(p=0.5, a=1.0, b=1.0)
        warm = GIG(p=0.0, a=10.0, b=10.0)
        with pytest.raises(SolverDidNotConverge, match="did not converge"):
            GIG.from_expectation(
                target.expectation_params(),
                theta0=warm.natural_params(),
                backend="jax", method="newton", maxiter=1,
            )

    @pytest.mark.contract
    def test_from_expectation_jit_masks_failed_solve(self):
        from normix import GIG
        target = GIG(p=0.5, a=1.0, b=1.0)
        warm = GIG(p=0.0, a=10.0, b=10.0)
        eta = target.expectation_params()
        theta0 = warm.natural_params()

        def invert(eta, theta0):
            return GIG.from_expectation(
                eta, theta0=theta0,
                backend="jax", method="newton", maxiter=1,
            ).natural_params()

        theta = np.asarray(jax.jit(invert)(eta, theta0))
        assert not np.all(np.isfinite(theta))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
