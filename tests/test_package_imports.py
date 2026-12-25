"""Release smoke tests for package imports and optional dependencies."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.smoke

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_import_normix_without_matplotlib():
    """Importing normix should not require the optional plotting extra."""
    code = """
import builtins
import sys
import warnings

original_import = builtins.__import__

def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "matplotlib" or name.startswith("matplotlib."):
        raise ImportError("matplotlib blocked for smoke test")
    return original_import(name, globals, locals, fromlist, level)

builtins.__import__ = guarded_import
warnings.filterwarnings("error", message=".*LOG_EPS", category=DeprecationWarning)

import normix

assert "normix.utils.plotting" not in sys.modules
assert callable(normix.log_kv)
assert normix.StudentT is normix.distributions.StudentT
assert normix.UnivariateStudentT is normix.distributions.UnivariateStudentT
assert normix.JointStudentT is normix.distributions.JointStudentT
assert normix.StudentTEta is normix.fitting.StudentTEta
assert {"StudentT", "UnivariateStudentT", "JointStudentT", "StudentTEta"} <= set(normix.__all__)
assert {"StudentT", "UnivariateStudentT", "JointStudentT"} <= set(normix.distributions.__all__)
assert "StudentTEta" in normix.fitting.__all__
print("ok")
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout


def test_log_eps_deprecation():
    """The public export warns on import and attribute access throughout the cycle."""
    import normix.utils

    assert not hasattr(normix.utils.constants, "TINY")
    assert not hasattr(normix.utils.constants, "LOG_EPS")
    assert "LOG_EPS" in normix.utils.__all__
    assert "LOG_EPS" in dir(normix.utils)
    with pytest.warns(DeprecationWarning, match=r"normix\.utils\.LOG_EPS"):
        from normix.utils import LOG_EPS
    assert LOG_EPS == 1e-30
    with pytest.warns(DeprecationWarning, match=r"normix\.utils\.LOG_EPS"):
        assert normix.utils.LOG_EPS == LOG_EPS


def test_plotting_exports_remain_available():
    """The public plotting re-exports remain available lazily."""
    pytest.importorskip("matplotlib")
    from normix.utils import FIG_H, FIG_W, PHI, plot_pdf_cdf_comparison

    assert PHI > 1.0
    assert FIG_W > 0
    assert FIG_H > 0
    assert callable(plot_pdf_cdf_comparison)

def test_plotting_module_remains_importable():
    """Notebook-style submodule imports still work."""
    pytest.importorskip("matplotlib")
    from normix.utils import plotting

    assert hasattr(plotting, "plot_pdf_cdf_comparison")
