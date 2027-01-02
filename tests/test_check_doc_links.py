"""Regression tests for scripts/check_doc_links.sh on a PATH without ripgrep."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/check_doc_links.sh"
BASH = shutil.which("bash")

pytestmark = pytest.mark.skipif(BASH is None or os.name == "nt", reason="requires bash")


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    for name in ("docs/index.md", "normix/core.py", "README.md", "AGENTS.md"):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("clean\n")
    (root / "scripts").mkdir()
    shutil.copy(SCRIPT, root / "scripts")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in ("dirname", "find", "grep"):
        (bin_dir / tool).symlink_to(shutil.which(tool))
    return root


def _check(repo):
    return subprocess.run(
        [BASH, str(repo / "scripts/check_doc_links.sh")],
        env={"PATH": str(repo.parent / "bin")}, capture_output=True, text=True,
    )


def test_clean_tree_passes(repo):
    (repo / "docs/_build").mkdir()
    (repo / "docs/_build/stale.md").write_text("dev-notes/design/design.md\n")
    result = _check(repo)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("name, text", [
    ("docs/design/page.md", "dev-notes/design/design.md"),
    ("docs/api/page.rst", "dev-notes/design/design.md"),
    ("normix/core.py", "dev-notes/design/design.md"),
    ("README.md", "dev-notes/design/design.md"),
    ("AGENTS.md", "docs/plans/roadmap.md"),
])
def test_forbidden_reference_fails(repo, name, text):
    path = repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"see {text}\n")
    result = _check(repo)
    assert result.returncode == 1, result.stdout + result.stderr
    assert text in result.stdout


@pytest.mark.parametrize("tool", ["grep", "find"])
@pytest.mark.parametrize("missing", [True, False])
def test_search_error_fails(repo, tool, missing):
    path = repo.parent / "bin" / tool
    path.unlink()
    if not missing:
        path.write_text("#!/bin/sh\nexit 2\n")
        path.chmod(0o755)
    result = _check(repo)
    assert result.returncode != 0
    assert "Cross-link checks: OK" not in result.stdout
