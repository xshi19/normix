r"""
Mean-risk portfolio optimization for normal-mixture models.

For a multivariate normal mixture :math:`X \stackrel{d}{=} \mu + \gamma Y
+ \sqrt{Y} Z` with :math:`Z \sim \mathcal{N}(0, \Sigma)` independent of
:math:`Y`, the mean-risk problem

.. math::

    \min_w \rho(w^\top X) \quad \text{s.t.} \quad
    w^\top e = 1, \quad E[w^\top X] \ge m

is an inequality in expected return. For a law-invariant coherent risk
measure :math:`\rho` it reduces to a two-dimensional problem in the
*reduced coordinates* :math:`\tilde\mu = w^\top\mu` and
:math:`\tilde\gamma = w^\top\gamma`. The minimum-dispersion weights that
realise a given :math:`(\tilde\mu, \tilde\gamma)` are

.. math::

    w^*(\tilde\mu, \tilde\gamma) = \Sigma^{-1}[\mu\;\gamma\;e]\,A^{-1}
    [\tilde\mu\;\tilde\gamma\;1]^\top, \qquad
    A = [\mu\;\gamma\;e]^\top \Sigma^{-1} [\mu\;\gamma\;e],

and the realised dispersion is
:math:`g(\tilde\mu, \tilde\gamma) = [\tilde\mu\;\tilde\gamma\;1] A^{-1}
[\tilde\mu\;\tilde\gamma\;1]^\top`. The map
:math:`(\tilde\mu, \tilde\gamma) \mapsto \rho` is the **efficient surface**.
Let :math:`R_{\mathrm{eq}}(m)` be the minimum risk on
:math:`w^\top e = 1` and :math:`E[w^\top X] = m`.
That level set is :math:`\tilde\mu + \tilde\gamma E[Y] = m` when
:math:`E[Y]` is finite, and :math:`\tilde\mu = m` when
:math:`\tilde\gamma = 0` and :math:`E[\sqrt{Y}]` is finite.
Let :math:`m^*` minimise :math:`R_{\mathrm{eq}}`.
The inequality has value :math:`R_{\mathrm{eq}}(\max(m, m^*))`.
Only the branch :math:`m \ge m^*` is the efficient frontier.
The full graph of :math:`R_{\mathrm{eq}}` is the minimum-risk curve.
``efficient_frontier`` returns that exact-return curve, including
targets :math:`m < m^*`, which are mean-risk dominated.

The inverse formulae hold when :math:`A` is nonsingular, that is when
:math:`r = \operatorname{rank}[\mu\;\gamma\;e] = 3`. If :math:`r < 3`, the
attainable pairs form an affine set :math:`\mathcal{S}` of dimension
:math:`r-1`. On :math:`\mathcal{S}` the same formulae hold with the
pseudoinverse :math:`A^{+}` in place of :math:`A^{-1}`. A target outside
:math:`\mathcal{S}` is not a portfolio.

See :doc:`../theory/mean_risk_optimization` for the derivation.
"""
from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.linalg import solve_triangular

from normix.distributions.student_t import StudentT
from normix.finance._conditional import UnivariateMixture, scenario_measure
from normix.finance.risk import RiskMeasure
from normix.mixtures.marginal import NormalMixture
from normix.utils.constants import MEAN_RISK_REACH_ATOL
from normix.utils.quadrature import DiscreteMeasure

# Reciprocal golden ratio for golden-section search.
_INV_PHI = (5.0 ** 0.5 - 1.0) / 2.0

_COORDINATE_NAMES = ("mu_tilde", "gamma_tilde", "budget")


class EfficientSurface(eqx.Module):
    r"""Efficient surface :math:`(\tilde\mu, \tilde\gamma) \mapsto \rho` on a grid.

    ``risk[i, j]`` is the risk of the minimum-dispersion portfolio with
    reduced coordinates ``(mu_tilde[i], gamma_tilde[j])``. Each entry of
    ``expected_return`` gives the mean of the same portfolio.
    """

    mu_tilde: Array
    gamma_tilde: Array
    risk: Array
    expected_return: Array


class EfficientFrontier(eqx.Module):
    r"""Exact-return curve: minimum risk on :math:`E[w^\top X] = m`.

    Each entry gives the minimum risk at its target return.
    The portfolio ``weights`` have shape ``(K, d)`` for ``K`` targets.
    A target below the global minimum-risk return is mean-risk dominated.
    The branch at and above that return is the efficient frontier.
    """

    expected_return: Array
    risk: Array
    mu_tilde: Array
    gamma_tilde: Array
    weights: Array


def _golden_section_min(f, lo: Array, hi: Array, n_iter: int) -> Array:
    r"""Vectorized golden-section minimiser of a unimodal ``f: (K,) -> (K,)``.

    Shrinks each bracket ``[lo_k, hi_k]`` independently; returns the
    per-component minimiser. Used to minimise risk along return-constraint
    lines (the risk is convex in the reduced coordinates).
    """
    def body(_, bracket):
        a, b = bracket
        width = (b - a) * _INV_PHI
        c = b - width
        d = a + width
        take_left = f(c) < f(d)
        return jnp.where(take_left, a, c), jnp.where(take_left, d, b)

    a, b = jax.lax.fori_loop(0, n_iter, body, (lo, hi))
    return 0.5 * (a + b)


def _reduced_factors(
    model: NormalMixture | StudentT,
) -> tuple[Array, Array, Array, Array, int]:
    r"""Whitened SVD of :math:`M = [\mu\;\gamma\;e]`.

    Returns ``(A, S, Vh, LT_U, rank)``. With :math:`\Sigma = L L^\top`,

    .. math::

        B = L^{-1} M = U \operatorname{diag}(S) V^\top,

    ``Vh`` stores :math:`V^\top` and ``LT_U`` stores :math:`L^{-\top} U`.
    The Gram matrix :math:`A = B^\top B = M^\top \Sigma^{-1} M` is
    symmetric positive semidefinite and :math:`3\times 3`. It is singular
    when :math:`\operatorname{rank}(M) < 3`; it is not inverted here.

    ``rank`` is the number of singular values strictly above
    :math:`\max(d, 3)\, \varepsilon\, \sigma_{\max}`. Here :math:`\varepsilon`
    is machine epsilon for the dtype of :math:`B`, and :math:`\sigma_{\max}`
    is its largest singular value. This is the default relative tolerance
    of a rank-revealing SVD (NumPy ``linalg.matrix_rank`` on a
    :math:`d \times 3` matrix). A backward-stable SVD perturbs singular
    values by about :math:`\varepsilon \|B\|` times a small factor of the
    dimensions, so a singular value below the tolerance is collinear at
    rounding scale.

    The test is applied to :math:`\sigma(B)`, not to the eigenvalues
    :math:`\sigma(B)^2` of :math:`A`. Forming :math:`A` and factoring it
    squares the condition number. A Cholesky factor of :math:`A` is then
    undefined, or non-finite, once a singular value of :math:`B` approaches
    :math:`\sqrt{\varepsilon}`.
    """
    mu = model.mu
    gamma = jnp.zeros_like(mu) if isinstance(model, StudentT) else model.gamma
    e = jnp.ones_like(mu)
    M = jnp.stack([mu, gamma, e], axis=1)                  # (d, 3)
    B = solve_triangular(model.L_Sigma, M, lower=True)    # L^{-1} M
    U, S, Vh = jnp.linalg.svd(B, full_matrices=False)
    LT_U = solve_triangular(model.L_Sigma.T, U, lower=False)
    A = B.T @ B

    singular = np.asarray(S)
    sigma_max = float(singular[0])
    if not np.isfinite(sigma_max) or sigma_max <= 0.0:
        raise ValueError(
            "coordinate matrix M = [mu, gamma, e] has numerical rank 0")
    eps = float(np.finfo(singular.dtype).eps)
    d = int(mu.shape[0])
    tol = max(d, 3) * eps * sigma_max
    rank = int(np.count_nonzero(singular > tol))
    if rank < 1:
        raise ValueError(
            "coordinate matrix M = [mu, gamma, e] has numerical rank 0")
    return A, S, Vh, LT_U, rank


def _raise_from_host_residual(values: np.ndarray) -> None:
    """Raise if any entry of :math:`M^\\top w - c` exceeds the reach gap."""
    bad = [
        name for name, value in zip(_COORDINATE_NAMES, values, strict=True)
        if not np.isfinite(value) or abs(float(value)) > MEAN_RISK_REACH_ATOL
    ]
    if not bad:
        return
    noun = "coordinate" if len(bad) == 1 else "coordinates"
    shown = np.array2string(np.asarray(values), precision=6)
    raise ValueError(
        f"unattainable reduced {noun} {', '.join(bad)}; "
        f"residual of M^T w - c is {shown}")


class MeanRiskProblem(eqx.Module):
    r"""Mean-risk optimization in reduced :math:`(\tilde\mu, \tilde\gamma)` coordinates.

    By default, CVaR uses the analytical tail mean for Student-t and
    builds quadrature once for other mixtures. Pass an array for equal
    weights or a ``DiscreteMeasure`` for weighted scenarios. Each grid or
    frontier shares one measure. Expected returns use the model mean.

    The whitened factorisation of :math:`M = [\mu\;\gamma\;e]` is computed
    once at construction. The Gram matrix :math:`A = M^\top\Sigma^{-1}M`
    is stored for the minimum-dispersion anchor; it is positive semidefinite
    and need not be invertible. Weights use the truncated pseudoinverse of
    the whitened factor and are returned only for attainable targets.
    """

    model: NormalMixture | StudentT
    risk: RiskMeasure
    scenarios: DiscreteMeasure | None
    A: Array
    S: Array
    Vh: Array
    LT_U: Array
    rank: int = eqx.field(static=True)

    def __init__(self, model: NormalMixture | StudentT, risk: RiskMeasure,
                 scenarios: DiscreteMeasure | Array | None = None) -> None:
        self.A, self.S, self.Vh, self.LT_U, self.rank = _reduced_factors(model)
        self.model = model
        self.risk = risk
        self.scenarios = scenario_measure(model, scenarios)

    # ------------------------------------------------------------------
    # Reduced-coordinate algebra
    # ------------------------------------------------------------------

    def E_Y(self) -> Array:
        r""":math:`E[Y]` — subordinator mean."""
        return self.model.joint.subordinator().mean()

    def _target(self, mu_tilde: Array, gamma_tilde: Array) -> Array:
        return jnp.stack([
            jnp.asarray(mu_tilde, dtype=jnp.float64),
            jnp.asarray(gamma_tilde, dtype=jnp.float64),
            jnp.ones((), dtype=jnp.float64),
        ])

    def _solve(self, c: Array) -> tuple[Array, Array]:
        r"""Truncated factors :math:`w = L^{-\top} U_r S_r^{-1} V_r^\top c`
        and :math:`g = \|S_r^{-1} V_r^\top c\|^2`.
        """
        r = self.rank
        alpha = (self.Vh[:r] @ c) / self.S[:r]
        w = self.LT_U[:, :r] @ alpha
        g = jnp.dot(alpha, alpha)
        return w, g

    def _constraint_residual(self, C: Array) -> Array:
        r"""Residual :math:`M^\top w - c = P_r c - c` for one target or a batch."""
        r = self.rank
        Vh_r = self.Vh[:r]
        return (C @ Vh_r.T) @ Vh_r - C

    def _raise_if_unreachable(self, c: Array) -> None:
        resid = self._constraint_residual(c)
        try:
            values = np.array([float(resid[0]), float(resid[1]), float(resid[2])])
        except jax.errors.ConcretizationTypeError:
            return
        _raise_from_host_residual(values)

    def _raise_if_any_unreachable(self, C: Array) -> None:
        resid = np.asarray(self._constraint_residual(C))
        flat = resid.reshape(-1, 3)
        worst = int(np.argmax(np.max(np.abs(flat), axis=1)))
        _raise_from_host_residual(flat[worst])

    def weights(self, mu_tilde: Array, gamma_tilde: Array) -> Array:
        r"""Minimum-dispersion weights realising :math:`(\tilde\mu, \tilde\gamma)`.

        Raises
        ------
        ValueError
            If :math:`(\tilde\mu, \tilde\gamma)` is outside the reachable
            set. The message names each coordinate of
            :math:`M^\top w - c` whose absolute residual exceeds
            ``MEAN_RISK_REACH_ATOL``.
        """
        c = self._target(mu_tilde, gamma_tilde)
        w, _g = self._solve(c)
        self._raise_if_unreachable(c)
        return w

    def dispersion(self, mu_tilde: Array, gamma_tilde: Array) -> Array:
        r"""Realised dispersion :math:`g(\tilde\mu, \tilde\gamma) = w^{*\top}\Sigma w^*`.

        Raises
        ------
        ValueError
            If :math:`(\tilde\mu, \tilde\gamma)` is outside the reachable set.
        """
        c = self._target(mu_tilde, gamma_tilde)
        _w, g = self._solve(c)
        self._raise_if_unreachable(c)
        return g

    def expected_return(self, mu_tilde: Array, gamma_tilde: Array) -> Array:
        r"""Return :math:`\tilde\mu + \tilde\gamma\,E[Y]` for variance-mean mixtures.

        For Student-t, return :math:`\tilde\mu` if :math:`\nu>1` and :math:`+\infty` otherwise.
        """
        if isinstance(self.model, StudentT):
            return jnp.where(self.model.nu > 1, mu_tilde, jnp.inf)
        return mu_tilde + gamma_tilde * self.E_Y()

    def min_dispersion_point(self) -> tuple[Array, Array]:
        r"""Reduced coordinates :math:`(\tilde\mu, \tilde\gamma)` of the global
        minimum-dispersion portfolio :math:`w = \Sigma^{-1}e / (e^\top\Sigma^{-1}e)`.

        The objective is :math:`w^\top\Sigma w` subject to :math:`w^\top e = 1`,
        not :math:`w^\top\mathrm{Cov}(X)w`. A convenient anchor for choosing
        efficient-surface grid ranges.
        """
        denom = self.A[2, 2]
        return self.A[0, 2] / denom, self.A[1, 2] / denom

    def projection_at(self, mu_tilde: Array, gamma_tilde: Array) -> UnivariateMixture:
        r"""Univariate portfolio return at :math:`(\tilde\mu, \tilde\gamma)`.

        Projects the minimum-dispersion :meth:`weights` to a distribution
        with location :math:`\tilde\mu` and dispersion :math:`g(\tilde\mu, \tilde\gamma)`.
        Student-t requires :math:`\tilde\gamma=0`.
        """
        return self.model.project(self.weights(mu_tilde, gamma_tilde))

    def _line_frame(self) -> tuple[np.ndarray, np.ndarray]:
        r"""Affine frame :math:`c(t) = c_0 + t\, dc` of a rank-2 reachable set.

        :math:`c_0` has third coordinate 1 and :math:`dc` has third
        coordinate 0. ``dc`` is nonzero.
        """
        V = np.asarray(self.Vh[:2], dtype=np.float64).T
        budget = V[2]
        scale = float(budget @ budget)
        if scale <= float(np.finfo(np.float64).eps):
            raise ValueError(
                "budget coordinate is orthogonal to the row space of M")
        alpha0 = budget / scale
        direction = np.array([-budget[1], budget[0]], dtype=np.float64)
        direction /= np.linalg.norm(direction)
        return V @ alpha0, V @ direction

    def _search_return_line(
        self,
        returns: Array,
        scenarios: DiscreteMeasure | None,
        gamma_bounds: tuple[float, float],
        n_iter: int,
    ) -> tuple[Array, Array]:
        r"""Golden-section search of :math:`\tilde\mu = m - \tilde\gamma E[Y]`."""
        E_Y = self.E_Y()
        lo = jnp.full_like(returns, gamma_bounds[0])
        hi = jnp.full_like(returns, gamma_bounds[1])

        def risk_of_gamma(gamma_vec: Array) -> Array:
            return self._surface_risk(returns - gamma_vec * E_Y, gamma_vec, scenarios)

        gamma_star = _golden_section_min(risk_of_gamma, lo, hi, n_iter)
        return returns - gamma_star * E_Y, gamma_star

    def _degenerate_targets(
        self,
        returns: Array,
        scenarios: DiscreteMeasure | None,
        gamma_bounds: tuple[float, float],
        n_iter: int,
    ) -> tuple[Array, Array]:
        """Coordinates on :math:`S` realising each target return, or an error."""
        returns_np = np.asarray(returns, dtype=np.float64)
        if isinstance(self.model, StudentT) and self.model.nu <= 1:
            raise ValueError("Student-t expected return requires nu > 1.")
        lo = float(gamma_bounds[0])
        hi = float(gamma_bounds[1])
        if self.rank == 1:
            return self._point_targets(returns, returns_np, lo, hi)
        return self._line_targets(returns, returns_np, scenarios, lo, hi, gamma_bounds, n_iter)

    def _point_targets(
        self,
        returns: Array,
        returns_np: np.ndarray,
        lo: float,
        hi: float,
    ) -> tuple[Array, Array]:
        v = np.asarray(self.Vh[0], dtype=np.float64)
        if abs(float(v[2])) <= float(np.finfo(np.float64).eps):
            raise ValueError(
                "budget coordinate is orthogonal to the row space of M")
        c = v / v[2]
        m_star = float(self.expected_return(c[0], c[1]))
        if np.any(np.abs(returns_np - m_star) > MEAN_RISK_REACH_ATOL):
            raise ValueError(
                "expected return is not attainable; the reachable set is the "
                f"point (mu_tilde, gamma_tilde) = ({c[0]}, {c[1]}), "
                f"with expected return {m_star}")
        if not lo - MEAN_RISK_REACH_ATOL <= float(c[1]) <= hi + MEAN_RISK_REACH_ATOL:
            raise ValueError(
                "unattainable reduced coordinate gamma_tilde; the only "
                f"portfolio has gamma_tilde={c[1]} outside gamma_bounds {(lo, hi)}")
        return jnp.full_like(returns, c[0]), jnp.full_like(returns, c[1])

    def _line_targets(
        self,
        returns: Array,
        returns_np: np.ndarray,
        scenarios: DiscreteMeasure | None,
        lo: float,
        hi: float,
        gamma_bounds: tuple[float, float],
        n_iter: int,
    ) -> tuple[Array, Array]:
        c0, dc = self._line_frame()
        mu, gamma, _ = np.column_stack((c0, dc))
        m0, slope = np.asarray(self.expected_return(mu, gamma))
        if abs(slope) <= MEAN_RISK_REACH_ATOL:
            if np.any(np.abs(returns_np - m0) > MEAN_RISK_REACH_ATOL):
                raise ValueError(
                    "expected return is not attainable; on the reachable set "
                    f"the return is constant and equal to {m0}")
            # The return constraint contains S, so the line search stays on S.
            return self._search_return_line(returns, scenarios, gamma_bounds, n_iter)
        t = (returns_np - m0) / slope
        gamma_np = c0[1] + t * dc[1]
        if np.any(gamma_np < lo - MEAN_RISK_REACH_ATOL) or np.any(
            gamma_np > hi + MEAN_RISK_REACH_ATOL
        ):
            raise ValueError(
                "unattainable reduced coordinate gamma_tilde; the portfolio "
                "on the reachable set has "
                f"gamma_tilde={np.array2string(gamma_np, precision=6)} "
                f"outside gamma_bounds {(lo, hi)}")
        mu_np = c0[0] + t * dc[0]
        return jnp.asarray(mu_np), jnp.asarray(gamma_np)

    # ------------------------------------------------------------------
    # Risk on the efficient surface
    # ------------------------------------------------------------------

    def _reduced_risk(
        self, mu: Array, gamma: Array, sigma: Array, scenarios: DiscreteMeasure | None,
    ) -> Array:
        if isinstance(self.model, StudentT) and scenarios is None:
            return self.risk.value(self.model._projected(mu, sigma))
        return self.risk.value_reduced(mu, gamma, sigma, scenarios)

    @eqx.filter_jit
    def _surface_risk(self, mu_flat: Array, gamma_flat: Array, scenarios: DiscreteMeasure | None) -> Array:
        r"""Risk over flattened reduced coordinates (vectorized, JIT-able)."""
        C = jnp.stack([mu_flat, gamma_flat, jnp.ones_like(mu_flat)], axis=-1)
        r = self.rank
        alpha = (C @ self.Vh[:r].T) / self.S[:r]
        g = jnp.sum(alpha * alpha, axis=-1)
        sigma = jnp.sqrt(g)
        return jax.vmap(self._reduced_risk, in_axes=(0, 0, 0, None))(
            mu_flat, gamma_flat, sigma, scenarios)

    def risk_at(self, mu_tilde: Array, gamma_tilde: Array,
                scenarios: DiscreteMeasure | Array | None = None) -> Array:
        r"""Efficient-surface risk at a single :math:`(\tilde\mu, \tilde\gamma)`."""
        scenarios = self.scenarios if scenarios is None else DiscreteMeasure.coerce(scenarios)
        sigma = jnp.sqrt(self.dispersion(mu_tilde, gamma_tilde))
        return self._reduced_risk(
            jnp.asarray(mu_tilde, dtype=jnp.float64),
            jnp.asarray(gamma_tilde, dtype=jnp.float64), sigma, scenarios)

    def efficient_surface(
        self, mu_tilde: Array, gamma_tilde: Array,
        scenarios: DiscreteMeasure | Array | None = None,
    ) -> EfficientSurface:
        r"""Evaluate the efficient surface over the grid ``mu_tilde × gamma_tilde``.

        ``mu_tilde`` and ``gamma_tilde`` are 1-D arrays; the returned
        ``risk`` has shape ``(len(mu_tilde), len(gamma_tilde))``. Memory
        scales as ``len(mu_tilde) * len(gamma_tilde) * len(scenarios.Y)``.
        Every grid node must lie in the reachable set.

        Raises
        ------
        ValueError
            If any node lies outside the reachable set.
        """
        scenarios = self.scenarios if scenarios is None else DiscreteMeasure.coerce(scenarios)
        mu_tilde = jnp.asarray(mu_tilde, dtype=jnp.float64)
        gamma_tilde = jnp.asarray(gamma_tilde, dtype=jnp.float64)
        MU, GA = jnp.meshgrid(mu_tilde, gamma_tilde, indexing='ij')
        C = jnp.stack([MU.ravel(), GA.ravel(), jnp.ones(MU.size)], axis=-1)
        self._raise_if_any_unreachable(C)
        risk = self._surface_risk(MU.ravel(), GA.ravel(), scenarios).reshape(MU.shape)
        return EfficientSurface(
            mu_tilde=mu_tilde, gamma_tilde=gamma_tilde,
            risk=risk, expected_return=self.expected_return(MU, GA),
        )

    def efficient_frontier(
        self,
        returns: Array,
        scenarios: DiscreteMeasure | Array | None = None,
        *,
        gamma_bounds: tuple[float, float],
        n_iter: int = 48,
    ) -> EfficientFrontier:
        r"""Return the exact-return curve for the targets in ``returns``.

        For each target :math:`m` this minimises risk subject to
        :math:`w^\top e = 1` and :math:`E[w^\top X] = m`.
        The curve is the minimum-risk curve.
        It is convex in :math:`m` and is minimised at a global
        minimum-risk return :math:`m^*`.
        Points with :math:`m < m^*` are mean-risk dominated.
        Only the branch :math:`m \ge m^*` is the efficient frontier.
        The inequality :math:`E[w^\top X] \ge m` has the curve's value at
        :math:`\max(m, m^*)`.

        ``gamma_bounds`` constrains the scalar
        :math:`\tilde\gamma = w^\top\gamma`.
        It does not constrain the vector :math:`\gamma`, and it is not a
        search hint.
        The bound is not part of the theory.
        On a reachable plane, if the bound excludes the unconstrained
        minimiser, the result is the constrained optimum on the interval
        and no warning is raised.

        The search restricts :meth:`expected_return` to the target
        :math:`m` within the reachable set and ``gamma_bounds``.
        For Student-t this requires :math:`\nu>1` and :math:`\tilde\mu=m`.
        When the reachable set is a plane this is golden-section search in
        :math:`\tilde\gamma`.
        When it is a line, the return constraint selects one point of the
        line, or the whole line if the return is constant there.
        A constant return that misses the line, and any target off the
        reachable set, is infeasible.
        When the reachable set is a point, that portfolio is returned for
        its own expected return and every other return is infeasible.

        Raises
        ------
        ValueError
            If a target return is not attainable on the reachable set, or
            the feasible :math:`\tilde\gamma` lies outside ``gamma_bounds``.
        """
        scenarios = self.scenarios if scenarios is None else DiscreteMeasure.coerce(scenarios)
        returns = jnp.asarray(returns, dtype=jnp.float64)
        if self.rank == 3:
            mu_star, gamma_star = self._search_return_line(
                returns, scenarios, gamma_bounds, n_iter)
        else:
            mu_star, gamma_star = self._degenerate_targets(
                returns, scenarios, gamma_bounds, n_iter)
        C = jnp.stack([mu_star, gamma_star, jnp.ones_like(mu_star)], axis=-1)
        self._raise_if_any_unreachable(C)
        risk_star = self._surface_risk(mu_star, gamma_star, scenarios)
        weights = jax.vmap(self.weights)(mu_star, gamma_star)
        return EfficientFrontier(
            expected_return=returns, risk=risk_star,
            mu_tilde=mu_star, gamma_tilde=gamma_star, weights=weights,
        )
