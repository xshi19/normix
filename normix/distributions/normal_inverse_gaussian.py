"""
Normal-Inverse Gaussian (NIG) distribution.

Special case of GH with GIG → InverseGaussian subordinator (:math:`p = -1/2`).
:math:`Y \\sim \\mathrm{InvGaussian}(\\mu_{IG}, \\lambda)`,
i.e. GIG(:math:`p = -1/2`, :math:`a = \\lambda/\\mu_{IG}^2`, :math:`b = \\lambda`).

Stored: :math:`\\mu`, :math:`\\gamma`, :math:`L_\\Sigma` (Cholesky of :math:`\\Sigma`),
:math:`\\mu_{IG}` (IG mean), :math:`\\lambda` (IG shape).
"""
from __future__ import annotations

from typing import Tuple

import jax
import jax.numpy as jnp

from normix.distributions.generalized_inverse_gaussian import GIG
from normix.distributions.inverse_gaussian import InverseGaussian
from normix.exponential_family import ExponentialFamily, _check_expectation_domain
from normix.mixtures.factor import FactorNormalMixture
from normix.mixtures.joint import JointNormalMixture
from normix.mixtures.marginal import NormalMixture, _UnivariateNormalMixtureMixin


class JointNormalInverseGaussian(JointNormalMixture):
    r"""
    Joint :math:`f(x,y)`: :math:`X\mid Y \sim \mathcal{N}(\mu+\gamma y, \Sigma y)`,
    :math:`Y \sim \mathrm{InvGaussian}(\mu_{IG}, \lambda)`.

    Stored: :math:`\mu_{IG}` (IG mean) and :math:`\lambda` (IG shape) directly.
    GIG params: :math:`p = -1/2`, :math:`a = \lambda/\mu_{IG}^2`, :math:`b = \lambda`.
    """

    mu_ig: jax.Array   # IG mean parameter
    lam: jax.Array     # IG shape parameter

    def __init__(self, mu, gamma, L_Sigma, mu_ig, lam):
        object.__setattr__(self, 'mu', jnp.asarray(mu, dtype=jnp.float64))
        object.__setattr__(self, 'gamma', jnp.asarray(gamma, dtype=jnp.float64))
        object.__setattr__(self, 'L_Sigma', jnp.asarray(L_Sigma, dtype=jnp.float64))
        object.__setattr__(self, 'mu_ig', jnp.asarray(mu_ig, dtype=jnp.float64))
        object.__setattr__(self, 'lam', jnp.asarray(lam, dtype=jnp.float64))

    def subordinator(self) -> ExponentialFamily:
        return InverseGaussian(mu=self.mu_ig, lam=self.lam)

    def _ambient_moment_contract(self) -> bool:
        return True

    def natural_params(self) -> jax.Array:
        r"""
        :math:`\theta = [-3/2-d/2,\; -(\lambda/2+\tfrac{1}{2}\mu^\top\Lambda\mu),\;
        -(\lambda/(2\mu_{IG}^2)+\tfrac{1}{2}\gamma^\top\Lambda\gamma),\;
        \Lambda\gamma,\; \Lambda\mu,\; -\tfrac{1}{2}\mathrm{vec}(\Lambda)]`

        where :math:`p=-1/2`, :math:`a=\lambda/\mu_{IG}^2`, :math:`b=\lambda`, aligned
        with GIG natural parameters on :math:`[\log y,\,1/y,\,y]`.
        """
        a_ig = self.lam / self.mu_ig / self.mu_ig
        Lambda_mu, Lambda_gamma, mu_quad, gamma_quad, Lambda = self._precision_quantities()
        return self._assemble_natural_params(
            -1.5 - self.d / 2.0,
            -(self.lam / 2.0 + mu_quad),
            -(a_ig / 2.0 + gamma_quad),
            Lambda_mu, Lambda_gamma, Lambda,
        )

    @classmethod
    def _log_partition_from_theta(cls, theta: jax.Array) -> jax.Array:
        r"""
        :math:`\psi(\theta)` for Joint NIG. Uses :math:`K_{-1/2}(z) = \sqrt{\pi/(2z)}\,e^{-z}` —
        no Bessel function evaluation needed.
        """
        mu, _, L_Sigma, theta_ig = cls._split_natural(theta)
        return (jnp.sum(jnp.log(jnp.diag(L_Sigma))) + jnp.dot(mu, theta[3:3 + mu.size])
                + 0.5 * jnp.log(2.0 * jnp.pi) + InverseGaussian._log_partition_from_theta(theta_ig))

    def log_partition(self) -> jax.Array:
        """Use the stored mixing rates before adding the normal quadratic forms."""
        return (0.5 * self.log_det_sigma() + self._mu_Lambda_gamma()
                + 0.5 * jnp.log(2.0 * jnp.pi) + self.subordinator().log_partition())

    @classmethod
    def from_classical(cls, *, mu, gamma, sigma, mu_ig, lam):
        mu = jnp.asarray(mu, dtype=jnp.float64)
        gamma = jnp.asarray(gamma, dtype=jnp.float64)
        sigma = jnp.asarray(sigma, dtype=jnp.float64)
        L = jnp.linalg.cholesky(sigma)
        return cls(mu=mu, gamma=gamma, L_Sigma=L, mu_ig=mu_ig, lam=lam)

    @classmethod
    def from_natural(cls, theta: jax.Array) -> "JointNormalInverseGaussian":
        r"""Recover classical parameters from :math:`\theta`.

        From :math:`b = -2\theta_2 - 2\mu_{\mathrm{quad}} = \lambda` and
        :math:`a = -2\theta_3 - 2\gamma_{\mathrm{quad}} = \lambda/\mu_{IG}^2`,
        so :math:`\mu_{IG} = \sqrt{b/a}`.
        """
        mu, gamma, L_Sigma, theta_ig = cls._split_natural(theta)
        ig = InverseGaussian.from_natural(theta_ig)
        law = cls(mu=mu, gamma=gamma, L_Sigma=L_Sigma, mu_ig=ig.mu, lam=ig.lam)
        return _check_expectation_domain(
            law, theta[0] == -1.5 - law.d / 2.,
            "JointNormalInverseGaussian.from_natural requires theta[0] = -3/2 - d/2",
        )

    @classmethod
    def _split_natural(cls, theta: jax.Array):
        """Remove the conditional normal quadratic forms to recover the IG coordinates."""
        theta = jnp.asarray(theta, dtype=jnp.float64)
        d, mu, gamma, L_Sigma = cls._recover_normal_params(theta)
        mu_quad = 0.5 * jnp.dot(mu, theta[3 + d:3 + 2 * d])
        gamma_quad = 0.5 * jnp.dot(gamma, theta[3:3 + d])
        return mu, gamma, L_Sigma, jnp.array([theta[2] + gamma_quad, theta[1] + mu_quad])

    @classmethod
    def _subordinator_from_eta(cls, eta, *, theta0=None, **kwargs):
        r"""Fit InverseGaussian subordinator from :math:`(E[Y], E[1/Y])`.

        ``theta0`` is accepted for API uniformity and ignored —
        InverseGaussian's ``from_expectation`` is closed-form
        (:math:`\mu = E[Y]`, :math:`\lambda = 1/(E[1/Y] - 1/E[Y])`).
        """
        return InverseGaussian.from_expectation(
            jnp.array([eta.E_Y, eta.E_inv_Y]))

    @classmethod
    def _from_normal_and_subordinator(cls, mu, gamma, L_Sigma, subordinator):
        return cls(mu=mu, gamma=gamma, L_Sigma=L_Sigma,
                   mu_ig=subordinator.mu, lam=subordinator.lam)

    def log_density_power(self, alpha: jax.Array) -> jax.Array:
        r"""Log density-power integral via the exact :class:`JointGeneralizedHyperbolic` embedding.

        Unlike the VG / NInvG joints (whose shape :math:`p` is a free
        coordinate read back from :math:`\theta_1`), this class fixes
        :math:`p=-1/2` and drops :math:`\theta_1` from
        ``_log_partition_from_theta`` (using :math:`K_{-1/2}`). The
        density-power scaling :math:`\theta\mapsto\alpha\theta` moves
        :math:`\theta_1` (i.e. the GIG order) off :math:`-1/2`, so the
        constant-base-measure formula in
        :class:`~normix.exponential_family.ExponentialFamily` must be
        evaluated on the GH embedding, where :math:`p` is carried faithfully
        through ``log_kv``. This drives
        :meth:`~normix.exponential_family.ExponentialFamily.entropy`,
        :meth:`~normix.exponential_family.ExponentialFamily.varentropy`, and
        :meth:`~normix.exponential_family.ExponentialFamily.renyi`.
        """
        return self.to_joint_generalized_hyperbolic().log_density_power(alpha)

class NormalInverseGaussian(NormalMixture):
    """Marginal Normal-Inverse Gaussian distribution f(x)."""

    def __init__(self, joint: JointNormalInverseGaussian):
        object.__setattr__(self, '_joint', joint)

    @classmethod
    def from_classical(cls, *, mu, gamma, sigma, mu_ig, lam):
        joint = JointNormalInverseGaussian.from_classical(
            mu=mu, gamma=gamma, sigma=sigma, mu_ig=mu_ig, lam=lam)
        return cls(joint)

    def log_prob(self, x: jax.Array) -> jax.Array:
        r"""
        Marginal NIG log-density.

        ``GIG._mixture_log_partition_diff`` computes the change in the
        mixing log-partition from the inverse Gaussian prior at
        :math:`p=-1/2` to the posterior at :math:`p=-(d+1)/2`.
        """
        j = self._joint
        a = j.lam / j.mu_ig ** 2
        _, _, q, w2, zw = j._quad_forms(x)
        log_h = -0.5 * (j.d * jnp.log(2.0 * jnp.pi) + j.log_det_sigma()) + zw
        return log_h + GIG._mixture_log_partition_diff(-0.5, a, j.lam, j.d, q, w2)

    def _subordinator_expectations(self) -> Tuple[jax.Array, jax.Array, jax.Array]:
        r"""Prior IG moments: closed-form :math:`E[Y], E[1/Y]`; Bessel for :math:`E[\log Y]`."""
        from normix.utils.bessel import log_kv_moments
        j = self._joint
        mu, lam = j.mu_ig, j.lam
        E_Y = mu
        E_inv_Y = 1.0 / mu + 1.0 / lam
        # IG = GIG(p=-1/2, a=λ/μ², b=λ); E[log Y] = ∂_p log K_p(z) + log μ
        E_log_Y = log_kv_moments(-0.5, lam / mu).d_order + jnp.log(mu)
        return E_log_Y, E_inv_Y, E_Y

    @classmethod
    def _joint_class(cls):
        return JointNormalInverseGaussian

    @classmethod
    def _subordinator_keys(cls):
        return ('mu_ig', 'lam')

    @classmethod
    def _univariate_class(cls):
        return UnivariateNormalInverseGaussian

    @property
    def mu_ig(self) -> jax.Array:
        r""":math:`\mu_{IG}` — InverseGaussian mean (forwarded from the joint)."""
        return self._joint.mu_ig

    @property
    def lam(self) -> jax.Array:
        r""":math:`\lambda` — InverseGaussian shape (forwarded from the joint)."""
        return self._joint.lam

    def _build_rescaled(self, mu, gamma_new, L_new, scale) -> "NormalInverseGaussian":
        # Σ → Σ/s pairs with Y → s·Y. For IG(μ_IG, λ):
        # s·Y ~ IG(s·μ_IG, s·λ).
        j = self._joint
        joint_new = JointNormalInverseGaussian(
            mu=mu, gamma=gamma_new, L_Sigma=L_new,
            mu_ig=j.mu_ig * scale, lam=j.lam * scale,
        )
        return NormalInverseGaussian(joint_new)

    def regularize_a_eq_b(self) -> "NormalInverseGaussian":
        r"""Rescale so :math:`a = b = \sqrt{ab}`.

        For NIG, :math:`a = \lambda/\mu_{IG}^2,\;b = \lambda`, so
        :math:`s = \sqrt{a/b} = 1/\mu_{IG}`. After rescaling
        :math:`\mu_{IG}' = 1`, i.e. the InverseGaussian has unit mean.
        """
        scale = 1.0 / self._joint.mu_ig
        return self._rescale(scale)

    @classmethod
    def _from_init_params(cls, mu, gamma, sigma):
        return cls.from_classical(
            mu=mu, gamma=gamma, sigma=sigma, mu_ig=1.0, lam=1.0)

    def to_generalized_hyperbolic(self):
        r"""Exact embedding into the :class:`GeneralizedHyperbolic` family.

        No boundary approximation: NIG sits in the strict interior of GH's
        parameter space (:math:`p = -1/2,\; a = \lambda/\mu_{IG}^2,\; b = \lambda`).
        """
        from normix.distributions.generalized_hyperbolic import GeneralizedHyperbolic
        return GeneralizedHyperbolic(self._joint.to_joint_generalized_hyperbolic())


# ============================================================================
# Univariate Normal-Inverse Gaussian (scalar API + cdf/ppf)
# ============================================================================


class UnivariateNormalInverseGaussian(_UnivariateNormalMixtureMixin, NormalInverseGaussian):
    r"""Univariate (d=1) Normal-Inverse-Gaussian distribution.

    Sibling of :class:`NormalInverseGaussian` for 1-D problems; see
    :class:`~normix.distributions.variance_gamma.UnivariateVarianceGamma`
    for the contract.
    """

    @classmethod
    def from_classical(
        cls, *, mu, gamma, sigma, mu_ig, lam,
    ) -> "UnivariateNormalInverseGaussian":
        joint = JointNormalInverseGaussian.from_classical(
            mu=jnp.atleast_1d(jnp.asarray(mu, dtype=jnp.float64)),
            gamma=jnp.atleast_1d(jnp.asarray(gamma, dtype=jnp.float64)),
            sigma=jnp.atleast_2d(jnp.asarray(sigma, dtype=jnp.float64)),
            mu_ig=mu_ig, lam=lam,
        )
        return cls(joint)


# ============================================================================
# Factor-analysis Normal-Inverse Gaussian (Σ = F Fᵀ + diag(D))
# ============================================================================


class FactorNormalInverseGaussian(FactorNormalMixture):
    r"""Factor-analysis Normal-Inverse-Gaussian:
    :math:`Y \sim \mathrm{InvGaussian}(\mu_{IG}, \lambda)`,
    :math:`\Sigma = F F^\top + \mathrm{diag}(D)`.

    GIG params: :math:`p = -1/2`, :math:`a = \lambda/\mu_{IG}^2`,
    :math:`b = \lambda`.
    """

    def __init__(self, mu, gamma, F, D, *, mu_ig, lam):
        mu, gamma, F, D = FactorNormalMixture._check_init_args(mu, gamma, F, D)
        sub = InverseGaussian(
            mu=jnp.asarray(mu_ig, dtype=jnp.float64),
            lam=jnp.asarray(lam, dtype=jnp.float64),
        )
        object.__setattr__(self, 'mu', mu)
        object.__setattr__(self, 'gamma', gamma)
        object.__setattr__(self, 'F', F)
        object.__setattr__(self, 'D', D)
        object.__setattr__(self, '_subordinator', sub)

    @classmethod
    def from_classical(
        cls, *, mu, gamma, F, D, mu_ig, lam,
    ) -> "FactorNormalInverseGaussian":
        return cls(mu=mu, gamma=gamma, F=F, D=D, mu_ig=mu_ig, lam=lam)

    @property
    def mu_ig(self) -> jax.Array:
        return self._subordinator.mu

    @property
    def lam(self) -> jax.Array:
        return self._subordinator.lam

    def log_prob(self, x: jax.Array) -> jax.Array:
        x = jnp.asarray(x, dtype=jnp.float64)
        a = self.lam / self.mu_ig ** 2
        q, w2, zw = self._quad_forms(x)
        log_h = -0.5 * (self.d * jnp.log(2.0 * jnp.pi) + self._log_det_sigma()) + zw
        return log_h + GIG._mixture_log_partition_diff(-0.5, a, self.lam, self.d, q, w2)

    def _subordinator_expectations(self):
        r"""Prior IG moments: closed-form :math:`E[Y], E[1/Y]`; Bessel for :math:`E[\log Y]`."""
        from normix.utils.bessel import log_kv_moments
        mu, lam = self.mu_ig, self.lam
        E_Y = mu
        E_inv_Y = 1.0 / mu + 1.0 / lam
        E_log_Y = log_kv_moments(-0.5, lam / mu).d_order + jnp.log(mu)
        return E_log_Y, E_inv_Y, E_Y

    @classmethod
    def _subordinator_from_eta(cls, eta, *, theta0=None, **kwargs):
        return InverseGaussian.from_expectation(
            jnp.array([eta.E_Y, eta.E_inv_Y]))

    def _build_rescaled(self, mu, gamma_new, F_new, D_new, scale):
        # Σ → Σ/s pairs with Y → s·Y so that Y·Σ keeps its dispersion.
        # IG(μ_IG, λ): Y → s·Y ⇒ μ_IG → s·μ_IG, λ → s·λ.
        return FactorNormalInverseGaussian(
            mu=mu, gamma=gamma_new, F=F_new, D=D_new,
            mu_ig=self.mu_ig * scale, lam=self.lam * scale,
        )

    def regularize_a_eq_b(self) -> "FactorNormalInverseGaussian":
        r"""Rescale so :math:`a = b`. For NIG (:math:`a = \lambda/\mu_{IG}^2`,
        :math:`b = \lambda`), this means :math:`\mu_{IG} \to 1`.
        """
        scale = 1.0 / self.mu_ig
        return self._rescale(scale)

    @classmethod
    def _from_init_params(cls, mu, gamma, F, D):
        return cls.from_classical(
            mu=mu, gamma=gamma, F=F, D=D, mu_ig=1.0, lam=1.0)
