"""Run the quickstarts and distribution examples in page order."""
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
GALLERIES = [
    f"docs/distributions/{name}.md"
    for name in (
        "generalized_hyperbolic", "normal_inverse_gaussian", "variance_gamma",
        "normal_inverse_gamma", "gig", "gamma", "inverse_gamma", "inverse_gaussian",
        "multivariate_normal",
    )
]
PAGES = [
    "README.md", "docs/index.md", "docs/getting_started/quickstart.md",
    "docs/distributions/student_t.md", *GALLERIES,
]
PYTHON_BLOCK = re.compile(
    r"^```(?:\{code-cell\} )?python[ \t]*\n(?:^:[^\n]*\n)*(.*?)^```[ \t]*$",
    re.MULTILINE | re.DOTALL,
)


def _run_blocks(page, *, plotting=False):
    source = (ROOT / page).read_text(encoding="utf-8")
    namespace = {}
    executed = 0
    for match in PYTHON_BLOCK.finditer(source):
        code = match.group(1)
        if ("import matplotlib" in code) != plotting:
            continue
        if re.search(r"^\s*X\s*=\s*\.\.\.\s*(?:#.*)?$", code, re.MULTILINE):
            continue
        line = source.count("\n", 0, match.start(1))
        exec(compile("\n" * line + code, page, "exec"), namespace)
        executed += 1
    assert executed, f"No runnable Python examples in {page}"


@pytest.mark.parametrize("page", PAGES)
def test_doc_examples(page):
    _run_blocks(page)


@pytest.mark.parametrize("page", GALLERIES)
def test_density_gallery(page, monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    plt = pytest.importorskip("matplotlib.pyplot")
    monkeypatch.setattr(plt, "show", lambda: plt.gcf().canvas.draw())
    with plt.rc_context(), np.printoptions():
        try:
            _run_blocks(page, plotting=True)
        finally:
            plt.close("all")
