"""Regression tests for the test-guard script and its sticky PR comment."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("test_guard_script", ROOT / "scripts" / "test-guard.py")
guard = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = guard
_SPEC.loader.exec_module(guard)

_GH = """#!/usr/bin/env python3
import json, os, subprocess, sys
args = sys.argv[1:]
with open(os.environ["GH_LOG"], "a", encoding="utf-8") as fh:
    fh.write(json.dumps(args) + "\\n")
if args[:2] == ["api", "--paginate"]:
    filt = args[args.index("--jq") + 1]
    raise SystemExit(subprocess.run(["jq", "-r", filt, os.environ["COMMENTS_JSON"]]).returncode)
if args[:2] == ["api", "--method"]:
    raise SystemExit(0)
raise SystemExit(2)
"""


def _src(text: str) -> str:
    return textwrap.dedent(text).lstrip("\n")


def _line(src: str, text: str) -> tuple[int, str]:
    for i, line in enumerate(src.splitlines(), 1):
        if line == text:
            return i, line
    raise AssertionError(text)


class _Repo:
    def __init__(self, base_files, head_files, hunks, changes):
        self.base = "base"
        self.head = "head"
        self._files = {"base": base_files, "head": head_files}
        self._hunks = hunks
        self._changes = changes

    def changes(self):
        return self._changes

    def read(self, rev, path):
        if path is None:
            return None
        return self._files[rev].get(path)

    def hunks(self, old, new):
        return self._hunks.get((old, new), [])


def _findings(base: str, head: str, hunks, status="M"):
    path = "tests/test_sample.py"
    repo = _Repo({path: base}, {path: head}, {(path, path): hunks}, [(status, path, path)])
    cfg = guard.load_config(str(ROOT / ".test-guard.toml"))
    return guard.analyse(repo, cfg)


def _rules(findings, rule):
    return [f for f in findings if f.rule == rule]


def _cases(*lines: str) -> int | None:
    body = "\n".join(lines)
    src = f"import pytest\n\n{body}\ndef test_one(x):\n    assert x\n"
    return guard.py_stats(src)["test_one"][1]


def test_empty_parametrize_counts_as_zero_cases():
    assert _cases("@pytest.mark.parametrize('x', [])") == 0
    assert _cases('@pytest.mark.parametrize("x", ())') == 0
    assert _cases('@pytest.mark.parametrize("x", argvalues=[])') == 0
    assert _cases("VALUES = []", "@pytest.mark.parametrize('x', VALUES)") == 0
    assert _cases("@pytest.mark.parametrize('a', [1, 2])", "@pytest.mark.parametrize('b', [])") == 0
    assert _cases("@pytest.mark.parametrize('x', [1])") == 1
    assert _cases("@pytest.mark.parametrize('x', [1, 2, 3])") == 3


def test_clearing_parametrize_cases_is_flagged():
    base = _src("""
        import pytest

        @pytest.mark.parametrize("a", [1, 2])
        @pytest.mark.parametrize("b", [3])
        def test_grid(a, b):
            assert a
    """)
    head = _src("""
        import pytest

        @pytest.mark.parametrize("a", [1, 2])
        @pytest.mark.parametrize("b", [])
        def test_grid(a, b):
            assert a
    """)
    lost = _rules(_findings(base, head, []), "param-cases-decrease")
    assert len(lost) == 1
    assert "2 parametrized case(s) removed" in lost[0].message

    base_one = _src("""
        import pytest

        @pytest.mark.parametrize("x", [1])
        def test_one(x):
            assert x
    """)
    head_one = _src("""
        import pytest

        @pytest.mark.parametrize("x", [])
        def test_one(x):
            assert x
    """)
    lost_one = _rules(_findings(base_one, head_one, []), "param-cases-decrease")
    assert len(lost_one) == 1
    assert "1 parametrized case(s) removed" in lost_one[0].message


def test_edited_deselected_marker_is_not_a_new_exclusion():
    base = _src("""
        import pytest

        @pytest.mark.slow
        def test_kept():
            assert True
    """)
    head = _src("""
        import pytest

        @pytest.mark.slow(reason="nightly")
        @pytest.mark.gpu
        def test_kept():
            assert True
    """)
    hunks = [([
        "@pytest.mark.slow",
    ], [
        _line(head, '@pytest.mark.slow(reason="nightly")'),
        _line(head, "@pytest.mark.gpu"),
    ])]
    messages = [f.message for f in _rules(_findings(base, head, hunks), "deselected-marker-added")]
    assert messages == ["existing test test_kept now carries `gpu`, which the default run excludes"]


def test_new_deselected_marker_on_existing_test_is_flagged():
    base = _src("""
        import pytest

        def test_kept():
            assert True
    """)
    head = _src("""
        import pytest

        @pytest.mark.stress
        def test_kept():
            assert True
    """)
    hunks = [([], [_line(head, "@pytest.mark.stress")])]
    messages = [f.message for f in _rules(_findings(base, head, hunks), "deselected-marker-added")]
    assert messages == ["existing test test_kept now carries `stress`, which the default run excludes"]


def test_marker_edit_does_not_hide_a_new_marker_in_another_hunk():
    base = _src("""
        import pytest

        @pytest.mark.slow
        def test_kept():
            assert True

        def test_other():
            assert True
    """)
    head = _src("""
        import pytest

        @pytest.mark.slow(reason="nightly")
        def test_kept():
            assert True

        @pytest.mark.slow
        def test_other():
            assert True
    """)
    hunks = [
        (["@pytest.mark.slow"], [_line(head, '@pytest.mark.slow(reason="nightly")')]),
        ([], [_line(head, "@pytest.mark.slow")]),
    ]
    messages = [f.message for f in _rules(_findings(base, head, hunks), "deselected-marker-added")]
    assert messages == ["existing test test_other now carries `slow`, which the default run excludes"]


def test_new_marked_test_does_not_spend_an_edit_offset():
    base = _src("""
        import pytest

        @pytest.mark.slow
        def test_kept():
            assert True
    """)
    head = _src("""
        import pytest

        @pytest.mark.slow
        def test_new():
            assert True

        @pytest.mark.slow(reason="nightly")
        def test_kept():
            assert True
    """)
    hunks = [([
        "@pytest.mark.slow",
    ], [
        _line(head, "@pytest.mark.slow"),
        _line(head, '@pytest.mark.slow(reason="nightly")'),
    ])]
    assert _rules(_findings(base, head, hunks), "deselected-marker-added") == []


def test_removed_marker_comment_does_not_offset_a_new_decorator():
    base = _src("""
        import pytest

        def test_kept():
            assert True
    """)
    head = _src("""
        import pytest

        @pytest.mark.integration
        def test_kept():
            assert True
    """)
    hunks = [(["# pytest.mark.integration"], [_line(head, "@pytest.mark.integration")])]
    assert _rules(_findings(base, head, hunks), "deselected-marker-added")


def test_edited_pytestmark_is_not_a_new_exclusion():
    base = _src("""
        import pytest
        pytestmark = pytest.mark.slow

        def test_kept():
            assert True
    """)
    head = _src("""
        import pytest
        pytestmark = [pytest.mark.slow]

        def test_kept():
            assert True
    """)
    hunks = [(
        ["pytestmark = pytest.mark.slow"],
        [_line(head, "pytestmark = [pytest.mark.slow]")],
    )]
    assert _rules(_findings(base, head, hunks), "deselected-marker-added") == []


def _comment_step_script() -> str:
    lines = (ROOT / ".github/workflows/test-guard.yml").read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip() == "- name: Comment on the pull request")
    run = next(i for i, line in enumerate(lines[start:], start) if line.strip() == "run: |")
    body = []
    for line in lines[run + 1:]:
        if line.startswith("          "):
            body.append(line[10:])
        elif not line.strip():
            body.append("")
        else:
            break
    script = "\n".join(body) + "\n"
    assert script.startswith("set -euo pipefail\n")
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    return script


def _comment(cid, login, body):
    return {"id": cid, "user": {"login": login}, "body": body}


def _run_comment_step(tmp_path, comments):
    script = tmp_path / "comment.sh"
    script.write_text(_comment_step_script())
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gh = bin_dir / "gh"
    gh.write_text(_GH)
    gh.chmod(0o755)
    (tmp_path / "comments.json").write_text(json.dumps(comments))
    (tmp_path / "report.md").write_text("ok\n")
    env = os.environ.copy()
    env.update({
        "PATH": f"{bin_dir}{os.pathsep}{env.get('PATH', '')}",
        "GH_TOKEN": "x",
        "REPO": "xshi19/normix",
        "PR": "178",
        "REPORT": str(tmp_path / "report.md"),
        "GH_LOG": str(tmp_path / "gh.log"),
        "COMMENTS_JSON": str(tmp_path / "comments.json"),
    })
    proc = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    calls = [json.loads(line) for line in (tmp_path / "gh.log").read_text().splitlines()]
    methods = [c for c in calls if c[:2] == ["api", "--method"]]
    assert len(methods) == 1
    return methods[0]


def test_sticky_comment_updates_the_bot_report_not_a_later_quote(tmp_path):
    call = _run_comment_step(tmp_path, [
        _comment(10, "github-actions[bot]", "<!-- test-guard-report -->\n## test-guard\n"),
        _comment(13, "github-actions[bot]", "unrelated\n<!-- test-guard-report -->\n"),
        _comment(12, "xshi19", "<!-- test-guard-report -->\npasted the report"),
        _comment(11, "xshi19", "See above:\n\n<!-- test-guard-report -->\n## test-guard\n"),
    ])
    assert call[2] == "PATCH"
    assert call[3] == "repos/xshi19/normix/issues/comments/10"


def test_sticky_comment_updates_the_latest_bot_report(tmp_path):
    call = _run_comment_step(tmp_path, [
        _comment(10, "github-actions[bot]", "<!-- test-guard-report -->\nfirst\n"),
        _comment(11, "xshi19", "See above:\n\n<!-- test-guard-report -->\n## test-guard\n"),
        _comment(14, "github-actions[bot]", "<!-- test-guard-report -->\nsecond\n"),
    ])
    assert call[2] == "PATCH"
    assert call[3] == "repos/xshi19/normix/issues/comments/14"


def test_sticky_comment_posts_when_no_bot_report_starts_with_the_marker(tmp_path):
    call = _run_comment_step(tmp_path, [
        _comment(13, "github-actions[bot]", "unrelated\n<!-- test-guard-report -->\n"),
        _comment(12, "xshi19", "<!-- test-guard-report -->\npasted the report"),
        _comment(11, "xshi19", "See above:\n\n<!-- test-guard-report -->\n## test-guard\n"),
    ])
    assert call[2] == "POST"
    assert call[3] == "repos/xshi19/normix/issues/178/comments"
