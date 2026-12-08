"""Cross-check the ghyp comparison page against the R-generated density grid."""

import json
from pathlib import Path

import jax
import numpy as np
import pytest
from scipy.stats import multivariate_t

from benchmarks.ghyp_comparison.conversion import from_ghyp

CASES = json.loads((Path(__file__).parent / "data" / "ghyp_logpdf.json").read_text())


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("parametrization", ["chi.psi", "alpha.bar", "alpha.delta"])
def test_ghyp_logpdf(name, parametrization):
    case = CASES[name]
    model = from_ghyp(name[:-1], case[parametrization])
    actual = jax.vmap(model.log_prob)(np.array(case["x"]))
    np.testing.assert_allclose(
        actual, case["logpdf"], rtol=1e-10, atol=0.0, equal_nan=False
    )


def test_symmetric_student_t_unit_mean_scale():
    nu = 7
    sigma = np.array([[1.5, 0.3], [0.3, 2.0]])
    mu = [0.2, -0.7]
    model = from_ghyp(
        "t",
        {"lambda": -nu / 2, "alpha.bar": 0, "mu": mu, "gamma": [0, 0], "sigma": sigma},
    )
    reference = multivariate_t(loc=mu, shape=sigma * (nu - 2) / nu, df=nu)
    x = np.array(CASES["t2"]["x"])
    np.testing.assert_allclose(
        jax.vmap(model.log_prob)(x),
        reference.logpdf(x),
        rtol=1e-10,
        atol=1e-12,
        equal_nan=False,
    )
