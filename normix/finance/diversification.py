r"""
Diversification analytics: effective number of bets under a torsion.

Variance ENB diagonalizes the return covariance
:math:`\mathrm{Cov}[X] = E[Y]\Sigma + \mathrm{Var}[Y]\,\gamma\gamma^\top`
(:doc:`/theory/enb`); generalized ENB diagonalizes the Hessian of the squared
coherent risk :math:`H_{r^2} = 2\nabla r\,\nabla r^\top + 2 r H_r`
(:doc:`/theory/generalized_enb`). Both reduce to one core: normalize
:math:`d_k v_k^2` over a torsion :math:`T H T^\top = \operatorname{diag}(d)`,
:math:`v = (T^\top)^{-1} w`, and exponentiate the entropy.

Minimum torsion is a diagonalization *strategy*, not a diversification measure.
"""
from __future__ import annotations

import abc

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

from normix.distributions.student_t import StudentT
from normix.finance.risk import RiskMeasure
from normix.mixtures.marginal import NormalMixture
from normix.utils.constants import TORSION_SPECTRAL_FLOOR
from normix.utils.quadrature import DiscreteMeasure


class TorsionDecomposition(eqx.Module):
    r"""Diagonalization :math:`T H T^\top = \operatorname{diag}(d)` of a PSD matrix.

    ``T_inv_T`` is :math:`(T^\top)^{-1}`, the map from portfolio weights
    :math:`w` to torsion-adjusted weights :math:`v`. Both concrete torsions
    supply it in closed form (no solve at evaluation time).
    ``eigenvalues`` is the pre-clamp spectrum used for validity checks.
    ``valid`` is ``False`` when a material negative eigenvalue was present.
    """

    T: Array
    T_inv_T: Array
    d: Array
    eigenvalues: Array
    valid: Array


class Torsion(eqx.Module):
    """Strategy: how to diagonalize a PSD matrix into uncorrelated bets."""

    @abc.abstractmethod
    def decompose(self, H: Array) -> TorsionDecomposition:
        r"""Return :math:`(T, (T^\top)^{-1}, d)` with :math:`THT^\top = \operatorname{diag}(d)`.

        Roundoff-scale negative eigenvalues are projected to zero; material
        indefiniteness sets ``valid=False`` (callers NaN the ENB).
        """


def _scale(x: Array) -> Array:
    """Choose units for homogeneous arithmetic, with unit scale for the zero array."""
    size = jax.lax.stop_gradient(jnp.max(jnp.abs(x)))
    return jnp.where(size > 0, size, 1.)


def _matrix_scale(H: Array) -> Array:
    """Balance the largest and smallest nonzero entries before diagonalization."""
    magnitude = jax.lax.stop_gradient(jnp.abs(H))
    largest = jnp.max(magnitude)
    smallest = jnp.min(jnp.where(magnitude > 0, magnitude, largest))
    return jnp.where(largest > 0, jnp.sqrt(largest) * jnp.sqrt(smallest), 1.)


def _binary_scale(size: Array) -> Array:
    """Use a power of two so rescaling preserves cancellation in the quadratic form."""
    mantissa, _ = jnp.frexp(size)
    return size / (2 * mantissa)


def _positive_root(x: Array) -> Array:
    return jnp.where(x > 0, jnp.sqrt(jnp.where(x > 0, x, 1.)), 0.)


class MinimumTorsion(Torsion):
    r"""Constrained minimum torsion (Meucci 2014): :math:`T = C^{-1/2}\operatorname{diag}(s)^{-1}`.

    Closed form at :math:`D = I`. The iterative algorithm (unconstrained
    :math:`D`) is deferred; it would land as a sibling
    ``IterativeMinimumTorsion`` without touching callers.
    """

    def decompose(self, H: Array) -> TorsionDecomposition:
        scale = _matrix_scale(H)
        H = H / scale
        H = 0.5 * (H + H.T)
        h = jnp.diag(H)
        h_scale = jnp.max(h)
        h = jnp.maximum(h, TORSION_SPECTRAL_FLOOR * jnp.where(h_scale > 0, h_scale, 1.))
        s = jnp.sqrt(h)
        C = H / jnp.outer(s, s)
        C = C.at[jnp.diag_indices(h.size)].set(jnp.diag(H) / h)
        C_half, C_inv_half, S = self._correlation_roots(C)
        valid = jnp.all(S >= -TORSION_SPECTRAL_FLOOR * jnp.max(jnp.abs(S)))
        T = C_inv_half / (s * jnp.sqrt(scale))[None, :]
        T_inv_T = C_half * s[None, :]
        lost = (jnp.diag(C) == 0.) & (jnp.diag(H) > 0.)
        residual = jnp.diag(H) - jnp.sum(T_inv_T**2, axis=0)
        T_inv_T += jnp.diag(jnp.where(lost, _positive_root(residual), 0.))
        return TorsionDecomposition(
            T=T,
            T_inv_T=T_inv_T * jnp.sqrt(scale),
            d=jnp.ones_like(h),
            eigenvalues=S,
            valid=valid,
        )

    @staticmethod
    def _correlation_roots(C):
        r"""Differentiate the matrix root without differentiating eigenvectors at ties.

        In the eigenbasis of :math:`C=R^2`, the root increment solves
        :math:`R X + X R = dC - X^2`. Two substitutions give the exact
        first and second derivatives on the positive definite cone.
        The inverse uses the same expansion above the spectral cutoff.
        """
        base = jax.lax.stop_gradient(C)
        S, U = jnp.linalg.eigh(base)
        change = U.T @ (C - base) @ U
        r = _positive_root(S)
        denom = r[:, None] + r
        denom = jnp.where(denom > 0, denom, jnp.inf)
        linear = change / denom
        delta = linear - (linear @ linear) / denom
        root = U @ (jnp.diag(r) + delta) @ U.T

        spectrum = S + jnp.diag(change)
        largest = jnp.max(spectrum)
        cutoff = TORSION_SPECTRAL_FLOOR * jnp.where(largest > 0, largest, 1.)
        inv = jax.lax.rsqrt(jnp.maximum(S, cutoff))
        correction = jnp.outer(inv, inv) * (linear @ (inv[:, None] * linear) - delta)
        gap = S[:, None] - S
        divided = (inv[:, None] - inv) / jnp.where(gap != 0, gap, 1.)
        clipped = (S[:, None] <= cutoff) | (S <= cutoff)
        inverse = U @ (jnp.diag(inv) + jnp.where(clipped, divided * change, correction)) @ U.T
        return root, inverse, spectrum


class PCATorsion(Torsion):
    r"""Principal-components torsion (Meucci 2010): :math:`T = E^\top`, :math:`d = \Lambda`.

    Rows ordered by descending eigenvalue. Eigenvector sign/order is unstable
    under near-ties — documented; :class:`MinimumTorsion` is the default.
    """

    def decompose(self, H: Array) -> TorsionDecomposition:
        scale = _matrix_scale(H)
        H = H / scale
        H = 0.5 * (H + H.T)
        lam, E = jnp.linalg.eigh(H)
        lam = jax.lax.cond(jnp.any(lam == 0.),
                           lambda: jnp.where(lam == 0., jnp.sum(E * (H @ E), axis=0), lam),
                           lambda: lam)
        # Ascending from eigh -> reverse to descending.
        lam = lam[::-1]
        E = E[:, ::-1]
        valid = jnp.all(lam >= -TORSION_SPECTRAL_FLOOR * jnp.max(jnp.abs(lam)))
        lam = lam * scale
        d = jnp.maximum(lam, 0.0)
        T = E.T
        return TorsionDecomposition(
            T=T,
            T_inv_T=T,  # orthogonal: (T^T)^{-1} = E^T = T
            d=d,
            eigenvalues=lam,
            valid=valid,
        )


class ENBResult(eqx.Module):
    r"""Effective number of bets and its decomposition at one portfolio.

    ``p`` is normalized by :math:`\sum_k d_k v_k^2` (a simplex up to floating
    point). ``risk`` is the 1-homogeneous risk whose square was diagonalized:
    portfolio volatility :math:`\sqrt{w^\top\Sigma_X w}` for
    :class:`VarianceENB`, :math:`\rho(w^\top X)` for :class:`GeneralizedENB`.
    ``enb`` is NaN when the local matrix is materially indefinite, the
    portfolio risk is non-positive, or the total contribution vanishes.
    """

    enb: Array
    p: Array
    risk: Array
    v: Array
    d: Array
    T: Array
    eigenvalues: Array


def _enb_core(
    dec: TorsionDecomposition,
    w: Array,
    weight_scale: Array,
    risk: Array,
) -> ENBResult:
    r"""Shared ENB kernel from a torsion decomposition and weights."""
    v = dec.T_inv_T @ w
    root = _positive_root(dec.d) * v
    scale = _scale(root)
    c = (root / scale) ** 2
    total = jnp.sum(c)
    denom = jnp.where(total > 0, total, 1.)
    risk = weight_scale * risk
    p = c / denom
    entropy = -jnp.sum(p * jnp.log(jnp.where(p > 0, p, 1.)))
    N = jnp.exp(entropy)
    valid = dec.valid & (risk > 0) & (total > 0)
    enb = jnp.where(valid, N, jnp.nan)
    p_out = jnp.where(valid, p, jnp.full_like(p, jnp.nan))
    return ENBResult(
        enb=enb,
        p=p_out,
        risk=risk,
        v=v * weight_scale,
        d=dec.d,
        T=dec.T,
        eigenvalues=dec.eigenvalues,
    )


class VarianceENB(eqx.Module):
    r"""Variance-based effective number of bets (:doc:`/theory/enb`).

    Diagonalizes the return covariance ``model.cov()`` without sampling.
    The covariance must be finite, which requires :math:`\nu>2` for Student-t.
    """

    torsion: Torsion = MinimumTorsion()

    @eqx.filter_jit
    def evaluate(self, model: NormalMixture | StudentT, w: Array) -> ENBResult:
        r"""ENB of :math:`w^\top X` under the fitted model. Y-free by design.

        vmap-able over a weight grid:
        ``jax.vmap(enb.evaluate, in_axes=(None, 0))``.
        """
        return self.evaluate_covariance(model.cov(), w)

    @eqx.filter_jit
    def evaluate_covariance(self, Sigma_X: Array, w: Array) -> ENBResult:
        r"""ENB from an explicit covariance (empirical, factor-model, stress).

        Precondition: ``Sigma_X`` PSD with nonzero diagonal, ``w != 0``.
        """
        Sigma_X = jnp.asarray(Sigma_X, dtype=jnp.float64)
        w = jnp.asarray(w, dtype=jnp.float64)
        scale = _binary_scale(_scale(w))
        w = w / scale
        dec = self.torsion.decompose(Sigma_X)
        units = _binary_scale(_matrix_scale(Sigma_X))
        risk = jnp.sqrt(units) * _positive_root(w @ (Sigma_X / units) @ w)
        return _enb_core(dec, w, scale, risk)


class GeneralizedENB(eqx.Module):
    r"""ENB of a squared coherent risk measure (:doc:`/theory/generalized_enb`).

    For 1-homogeneous :math:`\rho`, diagonalizes
    :math:`H_{r^2}(w) = 2\nabla r\,\nabla r^\top + 2 r H_r` where
    :math:`(r, \nabla r, H_r)` come from **one** call to
    ``risk.value_grad_hess_w(model, w, scenarios)``. Meaningful only for
    :math:`r(w) > 0` (else :math:`r^2` is not convex at ``w`` and ``enb``
    is NaN).
    """

    risk: RiskMeasure
    torsion: Torsion = MinimumTorsion()

    @eqx.filter_jit
    def evaluate(
        self, model: NormalMixture | StudentT, w: Array,
        scenarios: DiscreteMeasure | Array | None = None,
    ) -> ENBResult:
        """Evaluate ENB at ``w``, optionally under fixed scenarios.

        CVaR defaults to the analytical Student-t tail mean and to
        quadrature for other mixtures. Supports ``vmap`` over weights.
        """
        w = jnp.asarray(w, dtype=jnp.float64)
        scale = _scale(w)
        w = w / scale
        r, g, H_r = self.risk.value_grad_hess_w(model, w, scenarios)
        H2 = 2.0 * jnp.outer(g, g) + 2.0 * r * H_r
        dec = self.torsion.decompose(H2)
        return _enb_core(dec, w, scale, r)
