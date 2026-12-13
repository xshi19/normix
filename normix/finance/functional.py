r"""
Risk measures as JIT-able functions of portfolio weights.

:class:`WeightFunctional` evaluates risk, its gradient and its Hessian
for a fixed model and optional scenarios.
"""
from __future__ import annotations

import equinox as eqx
import jax

from normix.distributions.student_t import StudentT
from normix.finance._conditional import scenario_measure
from normix.finance.risk import RiskMeasure
from normix.mixtures.marginal import NormalMixture
from normix.utils.quadrature import DiscreteMeasure


class WeightFunctional(eqx.Module):
    """Evaluate a risk measure as a function of portfolio weights.

    Without explicit scenarios, CVaR uses the analytical Student-t
    tail mean or a fixed quadrature rule for other mixtures.
    """

    risk: RiskMeasure
    model: NormalMixture | StudentT
    scenarios: DiscreteMeasure | None

    def __init__(self, risk: RiskMeasure, model: NormalMixture | StudentT,
                 scenarios: DiscreteMeasure | jax.Array | None = None) -> None:
        self.risk = risk
        self.model = model
        self.scenarios = scenario_measure(model, scenarios)

    @eqx.filter_jit
    def __call__(self, w: jax.Array) -> jax.Array:
        return self.risk.value_w(self.model, w, self.scenarios)

    @eqx.filter_jit
    def grad(self, w: jax.Array) -> jax.Array:
        return self.risk.gradient_w(self.model, w, self.scenarios)

    @eqx.filter_jit
    def hess(self, w: jax.Array) -> jax.Array:
        return self.risk.hessian_w(self.model, w, self.scenarios)
