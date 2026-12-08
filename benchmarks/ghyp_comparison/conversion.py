"""Construct normix models from ghyp's three coef() representations."""

import numpy as np

from normix import (
    GeneralizedHyperbolic,
    NormalInverseGamma,
    NormalInverseGaussian,
    UnivariateGeneralizedHyperbolic,
    UnivariateNormalInverseGamma,
    UnivariateNormalInverseGaussian,
    UnivariateVarianceGamma,
    VarianceGamma,
    log_kv,
)


def from_ghyp(family, coef):
    p, mu = coef["lambda"], coef["mu"]
    scalar = np.ndim(mu) == 0
    if "delta" in coef:
        sigma = np.asarray(coef.get("Delta", 1.0))
        beta = np.asarray(coef["beta"])
        gamma = sigma * beta if scalar else sigma @ beta
        a = coef["alpha"] ** 2 - np.sum(beta * gamma)
        b = coef["delta"] ** 2
    else:
        gamma = coef["gamma"]
        sigma = coef["sigma"] ** 2 if scalar else coef["sigma"]
        if "chi" in coef:
            a, b = coef["psi"], coef["chi"]
        elif (z := coef["alpha.bar"]) > 0:
            a = z * np.exp(float(log_kv(p + 1, z) - log_kv(p, z)))
            b = z**2 / a
        elif p > 0:
            a, b = 2 * p, 0.0
        else:
            a, b = 0.0, -2 * (p + 1)

    normal = dict(mu=mu, gamma=gamma, sigma=sigma)
    if family == "NIG":
        cls = UnivariateNormalInverseGaussian if scalar else NormalInverseGaussian
        return cls.from_classical(**normal, mu_ig=np.sqrt(b / a), lam=b)
    if family == "VG":
        cls = UnivariateVarianceGamma if scalar else VarianceGamma
        return cls.from_classical(**normal, alpha=p, beta=a / 2)
    if family == "t":
        cls = UnivariateNormalInverseGamma if scalar else NormalInverseGamma
        return cls.from_classical(**normal, alpha=-p, beta=b / 2)
    if family not in ("GH", "hyp"):
        raise ValueError(f"Unknown ghyp family: {family}")
    cls = UnivariateGeneralizedHyperbolic if scalar else GeneralizedHyperbolic
    return cls.from_classical(**normal, p=p, a=a, b=b)
