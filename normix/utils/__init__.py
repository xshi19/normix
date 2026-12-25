"""
Utilities for normix.

Bessel functions in ``bessel``, shared constants in ``constants``,
RVS generation in ``rvs``, plotting helpers in ``plotting``,
validation/EM helpers in ``validation``.
"""
import warnings
from importlib import import_module

from normix.utils.bessel import log_kv
from normix.utils.constants import SOLVER_LOG_MIN as _SOLVER_LOG_MIN
from normix.utils.gammainc import gammaincinv
from normix.utils.rvs import QuantileTable, build_pinv_table, rvs_pinv
from normix.utils.validation import (
    validate_moments,
    print_moment_validation,
    print_exp_family_params,
)

_PLOTTING_EXPORTS = {
    "plot_pdf_cdf_comparison",
    "plot_sample_histograms",
    "plot_mle_fit",
    "plot_joint_1d",
    "plot_marginal_2d",
    "plot_em_convergence",
    "PHI",
    "FIG_W",
    "FIG_H",
}


def __getattr__(name: str):
    """Warn on LOG_EPS access and load plotting helpers lazily so matplotlib remains optional."""
    if name == "LOG_EPS":
        warnings.warn(
            "normix.utils.LOG_EPS is deprecated and will be removed in a future minor release.",
            DeprecationWarning,
            stacklevel=2,
        )
        return _SOLVER_LOG_MIN
    if name == "plotting":
        module = import_module("normix.utils.plotting")
        globals()[name] = module
        return module
    if name in _PLOTTING_EXPORTS:
        plotting = import_module("normix.utils.plotting")
        value = getattr(plotting, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)

__all__ = [
    "log_kv",
    "LOG_EPS",
    "gammaincinv",
    "QuantileTable",
    "build_pinv_table",
    "rvs_pinv",
    "plot_pdf_cdf_comparison",
    "plot_sample_histograms",
    "plot_mle_fit",
    "plot_joint_1d",
    "plot_marginal_2d",
    "plot_em_convergence",
    "PHI",
    "FIG_W",
    "FIG_H",
    "validate_moments",
    "print_moment_validation",
    "print_exp_family_params",
]
