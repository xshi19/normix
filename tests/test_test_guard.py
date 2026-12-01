"""Regression tests for the test-guard script and its sticky PR comment."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _clear_ci_env(monkeypatch):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.delenv("PR_BODY", raising=False)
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
    if os.environ.get("GH_FAIL") == "1":
        raise SystemExit(1)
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

        # pytest.mark.integration
        def test_kept():
            assert True
    """)
    head = _src("""
        import pytest

        @pytest.mark.integration
        def test_kept():
            assert True
    """)
    assert "# pytest.mark.integration" in base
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
        "ADVISORY": "true",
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


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[bytes]:
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True)
    if check and proc.returncode != 0:
        raise AssertionError(proc.stderr.decode("utf-8", "replace"))
    return proc


def _init_repo(path: Path) -> Path:
    repo = path / "repo"
    repo.mkdir(parents=True)
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "test")
    _git(repo, "config", "gc.auto", "0")
    return repo


def _write(repo: Path, rel: str, text: str) -> None:
    _write_bytes(repo, rel, text.encode())


def _write_bytes(repo: Path, rel: str, data: bytes) -> None:
    dest = os.path.join(os.fsencode(repo), os.fsencode(rel))
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "wb") as fh:
        fh.write(data)


def _commit_all(repo: Path, message: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD").stdout.decode().strip()


def _guard(repo: Path, base: str, head: str, json_out: Path | None = None) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, str(ROOT / "scripts" / "test-guard.py"),
           "--base", base, "--head", head, "--config", str(ROOT / ".test-guard.toml")]
    if json_out is not None:
        cmd.extend(["--json", str(json_out)])
    return subprocess.run(cmd, cwd=repo, capture_output=True, text=True)


def _assert_exit_matches_json(proc: subprocess.CompletedProcess[str], json_out: Path) -> list[dict]:
    if proc.returncode == 2:
        assert not json_out.exists()
        return []
    findings = json.loads(json_out.read_text(encoding="utf-8"))
    blocked = [f for f in findings if f["severity"] == "block" and not f["acked_by"]]
    assert proc.returncode == (1 if blocked else 0)
    for finding in findings:
        assert set(finding) == {"rule", "severity", "path", "message", "line", "acked_by"}
    return findings


def test_failed_blob_read_exits_2(tmp_path):
    repo = _init_repo(tmp_path)
    rel = "tests/test_sample.py"
    _write(repo, rel, "def test_kept():\n    assert True\n")
    base = _commit_all(repo, "base")
    blob = _git(repo, "rev-parse", f"{base}:{rel}").stdout.decode().strip()
    _git(repo, "rm", rel)
    head = _commit_all(repo, "delete")
    obj = repo / ".git" / "objects" / blob[:2] / blob[2:]
    assert obj.is_file()
    obj.unlink()
    proc = _guard(repo, base, head)
    assert proc.returncode == 2, proc.stderr


def test_added_and_deleted_files_skip_the_missing_side(tmp_path):
    deleted = _init_repo(tmp_path / "deleted")
    _write(deleted, "tests/test_old.py", "def test_old():\n    assert True\n")
    base = _commit_all(deleted, "base")
    _git(deleted, "rm", "tests/test_old.py")
    head = _commit_all(deleted, "delete")
    proc = _guard(deleted, base, head)
    assert proc.returncode == 1, proc.stderr
    assert "test-count-decrease" in proc.stdout
    assert "tests/test_old.py" in proc.stdout

    added = _init_repo(tmp_path / "added")
    _write(added, "tests/test_keep.py", "def test_kept():\n    assert True\n")
    base = _commit_all(added, "base")
    _write(added, "tests/test_new.py", "def test_new():\n    assert True\n")
    head = _commit_all(added, "add")
    proc = _guard(added, base, head)
    assert proc.returncode == 0, proc.stderr
    assert "error:" not in proc.stderr


def test_changed_test_path_with_newline_or_non_utf8_is_decoded(tmp_path, monkeypatch):
    repo = _init_repo(tmp_path)
    newline_path = "tests/test_a\nb.py"
    raw_path = os.fsdecode(b"tests/test_\xff.py")
    lean_newline = "Thm\nName.lean"
    lean_raw = os.fsdecode(b"Bad\xff.lean")
    body = "def test_one():\n    assert True\n\ndef test_two():\n    assert True\n"
    _write(repo, newline_path, body)
    _write(repo, raw_path, body)
    _write(repo, lean_newline, "theorem foo : True := by trivial\n")
    _write(repo, lean_raw, "theorem bar : True := by trivial\n")
    base = _commit_all(repo, "base")
    shorter = "def test_one():\n    assert True\n"
    _write(repo, newline_path, shorter)
    _write(repo, raw_path, shorter)
    head = _commit_all(repo, "head")
    monkeypatch.chdir(repo)
    out = tmp_path / "findings.json"
    code = guard.main(["--base", base, "--head", head, "--config", str(ROOT / ".test-guard.toml"),
                       "--json", str(out)])
    assert code == 1
    found = {item["path"] for item in json.loads(out.read_text(encoding="utf-8"))
             if item["rule"] == "test-count-decrease"}
    assert newline_path in found
    assert raw_path in found
    scanned = guard.Repo(base, head)
    cfg = guard.load_config(str(ROOT / ".test-guard.toml"))
    listed = set(scanned.head_lean_files(cfg))
    assert lean_newline in listed
    assert lean_raw in listed


def test_unrelated_histories_exit_2(tmp_path):
    repo = _init_repo(tmp_path)
    _write(repo, "tests/test_a.py", "def test_a():\n    assert True\n")
    base = _commit_all(repo, "base")
    _git(repo, "checkout", "--orphan", "other")
    _git(repo, "commit", "-m", "other")
    head = _git(repo, "rev-parse", "HEAD").stdout.decode().strip()
    out = tmp_path / "findings.json"
    proc = _guard(repo, base, head, out)
    assert proc.returncode == 2, proc.stderr
    assert "merge-base" in proc.stderr
    _assert_exit_matches_json(proc, out)


def test_newline_in_a_directory_is_scanned(tmp_path):
    repo = _init_repo(tmp_path)
    py_path = "tests/a\nb/test_x.py"
    lean_path = "A\nB/C.lean"
    _write(repo, py_path, "def test_one():\n    assert True\n\ndef test_two():\n    assert True\n")
    _write(repo, lean_path, "theorem foo : True := by\n  trivial\n")
    base = _commit_all(repo, "base")
    _write(repo, py_path, "def test_one():\n    assert True\n")
    _write(repo, lean_path, "theorem foo : True := by\n  sorry\n")
    head = _commit_all(repo, "head")
    out = tmp_path / "findings.json"
    proc = _guard(repo, base, head, out)
    findings = _assert_exit_matches_json(proc, out)
    rules = {(f["rule"], f["path"]) for f in findings}
    assert ("test-count-decrease", py_path) in rules
    assert ("lean-sorry-added", lean_path) in rules
    cfg = guard.load_config(str(ROOT / ".test-guard.toml"))
    assert guard.matches(".github/workflows/ci.yml", cfg.get("gate_files"))
    assert not guard.matches(".github/workflows/ci.yml\n", cfg.get("gate_files"))


def test_moving_a_marker_to_pytestmark_is_a_new_exclusion(tmp_path):
    repo = _init_repo(tmp_path)
    base_src = _src("""
        import pytest

        @pytest.mark.slow
        def test_first():
            assert True

        def test_second():
            assert True
    """)
    _write(repo, "tests/test_sample.py", base_src)
    base = _commit_all(repo, "base")
    _write(repo, "tests/test_sample.py", base_src.replace("@pytest.mark.slow\n", "pytestmark = pytest.mark.slow\n", 1))
    head = _commit_all(repo, "head")
    out = tmp_path / "findings.json"
    proc = _guard(repo, base, head, out)
    findings = _assert_exit_matches_json(proc, out)
    messages = [f["message"] for f in findings if f["rule"] == "deselected-marker-added"]
    assert messages == ["existing test (whole module) now carries `slow`, which the default run excludes"]


def test_exit_code_matches_json(tmp_path):
    added_repo = _init_repo(tmp_path / "added")
    _write(added_repo, "tests/test_sample.py", "def test_one():\n    assert True\n")
    base = _commit_all(added_repo, "base")
    _write(added_repo, "tests/test_new.py", "def test_new():\n    assert True\n")
    head = _commit_all(added_repo, "add")
    added = tmp_path / "added.json"
    proc = _guard(added_repo, base, head, added)
    findings = _assert_exit_matches_json(proc, added)
    assert proc.returncode == 0
    assert not any(f["severity"] == "block" and not f["acked_by"] for f in findings)

    deleted_repo = _init_repo(tmp_path / "deleted")
    _write(deleted_repo, "tests/test_sample.py", "def test_one():\n    assert True\n")
    base = _commit_all(deleted_repo, "base")
    _git(deleted_repo, "rm", "tests/test_sample.py")
    head = _commit_all(deleted_repo, "delete")
    deleted = tmp_path / "deleted.json"
    proc = _guard(deleted_repo, base, head, deleted)
    findings = _assert_exit_matches_json(proc, deleted)
    assert proc.returncode == 1
    assert any(f["rule"] == "test-count-decrease" and f["severity"] == "block" for f in findings)


def test_ts_comment_keeps_a_token_boundary():
    assert guard.ts_stats("return/**/expect(1).toBe(1)") == (0, 1)
    assert guard.ts_stats("x;/* a\n*/test('b',()=>{})") == (1, 0)


def test_clean_keeps_distinct_non_utf8_names():
    assert guard.clean(os.fsdecode(b"x\xff")) == "x\\xff"
    assert guard.clean(os.fsdecode(b"x\xfe")) == "x\\xfe"
    assert guard.clean("x?") == "x?"


def test_explicit_bad_config_exits_2(tmp_path):
    script = [sys.executable, str(ROOT / "scripts" / "test-guard.py"), "--base", "HEAD"]

    missing = subprocess.run([*script, "--config", str(tmp_path / "absent.toml")], capture_output=True, text=True)
    assert missing.returncode == 2
    assert "cannot be read" in missing.stderr

    bad = tmp_path / "bad.toml"
    bad.write_text("[python\n")
    malformed = subprocess.run([*script, "--config", str(bad)], capture_output=True, text=True)
    assert malformed.returncode == 2
    assert "cannot be read" in malformed.stderr

    wrong = tmp_path / "wrong.toml"
    wrong.write_text('[python]\ndeselected_markers = "slow"\n')
    typed = subprocess.run([*script, "--config", str(wrong)], capture_output=True, text=True)
    assert typed.returncode == 2
    assert "list of strings" in typed.stderr


def test_class_pytestmark_moved_to_module_is_a_new_exclusion(tmp_path):
    repo = _init_repo(tmp_path)
    base_src = _src("""
        import pytest

        def test_outside():
            assert True

        class TestGroup:
            def test_inside(self):
                assert True
            pytestmark = pytest.mark.slow
    """)
    _write(repo, "tests/test_sample.py", base_src)
    base = _commit_all(repo, "base")
    _write(repo, "tests/test_sample.py", base_src.replace("    pytestmark = pytest.mark.slow\n", "pytestmark = pytest.mark.slow\n", 1))
    head = _commit_all(repo, "head")
    out = tmp_path / "findings.json"
    proc = _guard(repo, base, head, out)
    findings = _assert_exit_matches_json(proc, out)
    messages = [f["message"] for f in findings if f["rule"] == "deselected-marker-added"]
    assert messages == ["existing test (whole module) now carries `slow`, which the default run excludes"]


def test_same_method_name_does_not_transfer_marker_credit(tmp_path):
    repo = _init_repo(tmp_path)
    _write(repo, "tests/test_sample.py", _src("""
        import pytest

        class TestA:
            @pytest.mark.slow
            def test_case(self):  # A
                assert True  # A
        class TestB:  # base
            def test_case(self):  # B
                assert True  # B
    """))
    base = _commit_all(repo, "base")
    _write(repo, "tests/test_sample.py", _src("""
        import pytest

        class TestA:
            def test_case(self):  # A2
                assert True  # A2
        class TestB:  # head
            @pytest.mark.slow()
            def test_case(self):  # B2
                assert True  # B2
    """))
    head = _commit_all(repo, "head")
    diff = _git(repo, "diff", "-U0", base, head, "--", "tests/test_sample.py").stdout.decode()
    assert diff.count("\n@@") == 1
    assert "\n-    @pytest.mark.slow\n" in diff
    assert "\n+    @pytest.mark.slow()\n" in diff
    out = tmp_path / "findings.json"
    proc = _guard(repo, base, head, out)
    findings = _assert_exit_matches_json(proc, out)
    messages = [f["message"] for f in findings if f["rule"] == "deselected-marker-added"]
    assert messages == ["existing test TestB.test_case now carries `slow`, which the default run excludes"]


def test_editing_the_second_identical_decorator_is_not_a_new_exclusion(tmp_path):
    repo = _init_repo(tmp_path)
    _write(repo, "tests/test_sample.py", _src("""
        import pytest

        @pytest.mark.slow
        def test_first():
            assert True

        @pytest.mark.slow
        def test_second():
            assert True
    """))
    base = _commit_all(repo, "base")
    _write(repo, "tests/test_sample.py", _src("""
        import pytest

        @pytest.mark.slow
        def test_first():
            assert True

        @pytest.mark.slow()
        def test_second():
            assert True
    """))
    head = _commit_all(repo, "head")
    out = tmp_path / "findings.json"
    proc = _guard(repo, base, head, out)
    assert proc.returncode == 0, proc.stderr
    assert out.is_file()
    findings = json.loads(out.read_text(encoding="utf-8"))
    assert [f for f in findings if f["rule"] == "deselected-marker-added"] == []


def test_empty_axis_zeroes_a_non_literal_parametrize(tmp_path):
    repo = _init_repo(tmp_path)
    _write(repo, "tests/test_sample.py", _src("""
        import pytest

        @pytest.mark.parametrize("a", [1])
        @pytest.mark.parametrize("b", [0, 1])
        def test_grid(a, b):
            assert a
    """))
    base = _commit_all(repo, "base")
    _write(repo, "tests/test_sample.py", _src("""
        import pytest

        @pytest.mark.parametrize("a", [])
        @pytest.mark.parametrize("b", range(2))
        def test_grid(a, b):
            assert a
    """))
    head = _commit_all(repo, "head")
    out = tmp_path / "findings.json"
    proc = _guard(repo, base, head, out)
    findings = _assert_exit_matches_json(proc, out)
    lost = [f for f in findings if f["rule"] == "param-cases-decrease"]
    assert len(lost) == 1
    assert "2 parametrized case(s) removed" in lost[0]["message"]


def test_bad_explicit_paths_exit_2(tmp_path):
    repo = _init_repo(tmp_path / "repo")
    _write(repo, "tests/test_sample.py", "def test_one():\n    assert True\n")
    (repo / ".test-guard.toml").write_text("[python]\ndeselected_markers = []\n")
    sha = _commit_all(repo, "base")
    script = [sys.executable, str(ROOT / "scripts" / "test-guard.py"), "--base", sha, "--head", sha]

    empty = subprocess.run([*script, "--config", ""], cwd=repo, capture_output=True, text=True)
    assert empty.returncode == 2, empty.stderr
    assert "config" in empty.stderr

    missing = subprocess.run([*script, "--config", str(ROOT / ".test-guard.toml"),
                              "--pr-body-file", str(tmp_path / "absent-body")],
                             cwd=repo, capture_output=True, text=True)
    assert missing.returncode == 2, missing.stderr
    assert "pr body" in missing.stderr

    raw = tmp_path / "body.bin"
    raw.write_bytes(b"\xff")
    undecodable = subprocess.run([*script, "--config", str(ROOT / ".test-guard.toml"),
                                  "--pr-body-file", str(raw)],
                                 cwd=repo, capture_output=True, text=True)
    assert undecodable.returncode == 2, undecodable.stderr
    assert "pr body" in undecodable.stderr

    as_dir = tmp_path / "out"
    as_dir.mkdir()
    js = subprocess.run([*script, "--config", str(ROOT / ".test-guard.toml"), "--json", str(as_dir)],
                        cwd=repo, capture_output=True, text=True)
    assert js.returncode == 2, js.stderr
    md = subprocess.run([*script, "--config", str(ROOT / ".test-guard.toml"), "--markdown", str(as_dir)],
                        cwd=repo, capture_output=True, text=True)
    assert md.returncode == 2, md.stderr

    empty_json = subprocess.run([*script, "--config", str(ROOT / ".test-guard.toml"), "--json", ""],
                                cwd=repo, capture_output=True, text=True)
    assert empty_json.returncode == 2, empty_json.stderr
    assert "json" in empty_json.stderr
    empty_md = subprocess.run([*script, "--config", str(ROOT / ".test-guard.toml"), "--markdown", ""],
                              cwd=repo, capture_output=True, text=True)
    assert empty_md.returncode == 2, empty_md.stderr
    assert "markdown" in empty_md.stderr


def test_skip_call_compares_the_whole_condition(tmp_path):
    def run(name: str, base_src: str, head_src: str) -> list[dict]:
        repo = _init_repo(tmp_path / name)
        _write(repo, "tests/test_sample.py", base_src)
        base = _commit_all(repo, "base")
        _write(repo, "tests/test_sample.py", head_src)
        head = _commit_all(repo, "head")
        out = repo / "findings.json"
        proc = _guard(repo, base, head, out)
        assert proc.returncode == 0, proc.stderr
        assert out.is_file()
        return json.loads(out.read_text(encoding="utf-8"))

    keyword = run("keyword",
        _src("""
            import pytest

            @pytest.mark.skipif(condition=False, reason="optional")
            def test_kept():
                assert True
        """),
        _src("""
            import pytest

            @pytest.mark.skipif(condition=True, reason="optional")
            def test_kept():
                assert True
        """),
    )
    assert any(f["rule"] == "skip-conditional-added" for f in keyword)

    versions = run("versions",
        _src("""
            import pytest
            import sys

            @pytest.mark.skipif(sys.version_info < (3, 10), reason="old")
            def test_kept():
                assert True
        """),
        _src("""
            import pytest
            import sys

            @pytest.mark.skipif(sys.version_info < (3, 12), reason="old")
            def test_kept():
                assert True
        """),
    )
    assert any(f["rule"] == "skip-conditional-added" for f in versions)

    reason = run("reason",
        _src("""
            import pytest

            def test_kept():
                pytest.xfail("first reason")
                assert True
        """),
        _src("""
            import pytest

            def test_kept():
                pytest.xfail("second reason")
                assert True
        """),
    )
    assert not any(f["rule"] in {"skip-added", "skip-conditional-added"} for f in reason)


def test_non_python_invalid_bytes_exit_2(tmp_path):
    repo = _init_repo(tmp_path)
    path = repo / "Proof.lean"
    path.write_bytes(b"theorem foo : True := by\n  trivial\n")
    base = _commit_all(repo, "base")
    path.write_bytes(b"\xff\n")
    head = _commit_all(repo, "head")
    proc = _guard(repo, base, head)
    assert proc.returncode == 2, proc.stderr
    assert "decode" in proc.stderr


def test_failed_comment_lookup_does_not_post(tmp_path):
    script = tmp_path / "comment.sh"
    script.write_text(_comment_step_script())
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gh = bin_dir / "gh"
    gh.write_text(_GH)
    gh.chmod(0o755)
    (tmp_path / "comments.json").write_text("[]")
    (tmp_path / "report.md").write_text("ok\n")
    env = os.environ.copy()
    env.update({
        "PATH": f"{bin_dir}{os.pathsep}{env.get('PATH', '')}",
        "GH_TOKEN": "x",
        "ADVISORY": "true",
        "REPO": "xshi19/normix",
        "PR": "178",
        "REPORT": str(tmp_path / "report.md"),
        "GH_LOG": str(tmp_path / "gh.log"),
        "COMMENTS_JSON": str(tmp_path / "comments.json"),
        "GH_FAIL": "1",
    })
    proc = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert "warning" in proc.stderr
    calls = [json.loads(line) for line in (tmp_path / "gh.log").read_text().splitlines()]
    assert not any(c[:2] == ["api", "--method"] for c in calls)


def test_fork_fetch_requests_the_base_sha():
    text = (ROOT / ".github/workflows/test-guard.yml").read_text()
    assert 'git fetch --quiet trusted-base "$BASE_SHA"' in text


def test_skipif_condition_change_and_module_skip_are_reported():
    base = _src("""
        import pytest

        @pytest.mark.skipif(False, reason="off")
        def test_kept():
            assert True
    """)
    head = _src("""
        import pytest

        @pytest.mark.skipif(True, reason="off")
        def test_kept():
            assert True
    """)
    hunks = [(
        ['@pytest.mark.skipif(False, reason="off")'],
        [_line(head, '@pytest.mark.skipif(True, reason="off")')],
    )]
    assert _rules(_findings(base, head, hunks), "skip-conditional-added")

    head_reason = _src("""
        import pytest

        @pytest.mark.skipif(False, reason="still off")
        def test_kept():
            assert True
    """)
    reason_hunks = [(
        ['@pytest.mark.skipif(False, reason="off")'],
        [_line(head_reason, '@pytest.mark.skipif(False, reason="still off")')],
    )]
    assert _rules(_findings(base, head_reason, reason_hunks), "skip-conditional-added") == []

    base_mark = _src("""
        import pytest

        @pytest.mark.skip(reason="later")
        def test_kept():
            assert True
    """)
    head_mark = _src("""
        import pytest
        pytestmark = pytest.mark.skip(reason="later")

        def test_kept():
            assert True
    """)
    mark_hunks = [(
        ['@pytest.mark.skip(reason="later")'],
        [_line(head_mark, 'pytestmark = pytest.mark.skip(reason="later")')],
    )]
    found = _rules(_findings(base_mark, head_mark, mark_hunks), "skip-added")
    assert len(found) == 1
    assert "pytestmark" in found[0].message


def test_class_decorator_and_conditional_pytestmark_are_exclusions(tmp_path):
    def run(name: str, base_src: str, head_src: str) -> list[dict]:
        repo = _init_repo(tmp_path / name)
        _write(repo, "tests/test_sample.py", base_src)
        base = _commit_all(repo, "base")
        _write(repo, "tests/test_sample.py", head_src)
        head = _commit_all(repo, "head")
        out = repo / "findings.json"
        proc = _guard(repo, base, head, out)
        return _assert_exit_matches_json(proc, out)

    klass = run(
        "class",
        _src("""
            import pytest

            class TestGroup:
                def test_one(self):
                    assert True

                def test_two(self):
                    assert True
        """),
        _src("""
            import pytest

            @pytest.mark.slow
            class TestGroup:
                def test_one(self):
                    assert True

                def test_two(self):
                    assert True
        """),
    )
    assert [f["message"] for f in klass if f["rule"] == "deselected-marker-added"] == [
        "existing test TestGroup now carries `slow`, which the default run excludes",
    ]

    conditional = run(
        "conditional",
        _src("""
            import pytest
            import sys

            def test_kept():
                assert True
        """),
        _src("""
            import pytest
            import sys

            if sys.platform.startswith("linux"):
                pytestmark = pytest.mark.slow

            def test_kept():
                assert True
        """),
    )
    assert [f["message"] for f in conditional if f["rule"] == "deselected-marker-added"] == [
        "existing test (whole module) now carries `slow`, which the default run excludes",
    ]


def test_parametrize_marks_are_deselected_markers():
    base = _src("""
        import pytest

        @pytest.mark.parametrize(
            "x",
            [1, 2],
        )
        def test_kept(x):
            assert x
    """)
    head = _src("""
        import pytest

        @pytest.mark.parametrize(
            "x",
            [1, 2],
            marks=[pytest.mark.slow, pytest.mark.integration],
        )
        def test_kept(x):
            assert x
    """)
    hunks = [([], [
        _line(head, "    marks=[pytest.mark.slow, pytest.mark.integration],"),
    ])]
    messages = [f.message for f in _rules(_findings(base, head, hunks), "deselected-marker-added")]
    assert messages == [
        "existing test test_kept now carries `slow`, which the default run excludes",
        "existing test test_kept now carries `integration`, which the default run excludes",
    ]

    module_base = _src("""
        import pytest

        def test_kept():
            assert True
    """)
    module_head = _src("""
        import pytest
        pytestmark = pytest.mark.parametrize("x", [1], marks=pytest.mark.gpu)

        def test_kept():
            assert True
    """)
    module_hunks = [([], [
        _line(module_head, 'pytestmark = pytest.mark.parametrize("x", [1], marks=pytest.mark.gpu)'),
    ])]
    module_messages = [f.message for f in _rules(
        _findings(module_base, module_head, module_hunks), "deselected-marker-added")]
    assert module_messages == [
        "existing test (whole module) now carries `gpu`, which the default run excludes",
    ]

    param_base = _src("""
        import pytest

        @pytest.mark.parametrize("x", [1, 2])
        def test_kept(x):
            assert x
    """)
    param_head = _src("""
        import pytest

        @pytest.mark.parametrize("x", [1, pytest.param(2, marks=pytest.mark.slow)])
        def test_kept(x):
            assert x
    """)
    param_hunks = [(
        ['@pytest.mark.parametrize("x", [1, 2])'],
        [_line(param_head, '@pytest.mark.parametrize("x", [1, pytest.param(2, marks=pytest.mark.slow)])')],
    )]
    assert _rules(_findings(param_base, param_head, param_hunks), "deselected-marker-added") == []

    moved_base = _src("""
        import pytest

        @pytest.mark.parametrize("x", [1, 2], marks=pytest.mark.slow)
        def test_kept(x):
            assert x
    """)
    moved_head = _src("""
        import pytest

        @pytest.mark.slow
        @pytest.mark.parametrize("x", [1, 2])
        def test_kept(x):
            assert x
    """)
    moved_hunks = [(
        ['@pytest.mark.parametrize("x", [1, 2], marks=pytest.mark.slow)'],
        [
            _line(moved_head, "@pytest.mark.slow"),
            _line(moved_head, '@pytest.mark.parametrize("x", [1, 2])'),
        ],
    )]
    assert _rules(_findings(moved_base, moved_head, moved_hunks), "deselected-marker-added") == []


def test_unqualified_skip_call_is_not_an_unconditional_skip():
    helper_base = _src("""
        def test_kept():
            assert True
    """)
    helper_head = _src("""
        def skip(reason):
            return reason

        def test_kept():
            skip("not a pytest skip")
            assert True
    """)
    helper = _findings(helper_base, helper_head, [([], [
        _line(helper_head, '    skip("not a pytest skip")'),
    ])])
    assert not any(f.rule in {"skip-added", "skip-conditional-added"} for f in helper)

    imported_base = _src("""
        def test_kept():
            assert True
    """)
    imported_head = _src("""
        from pytest import skip

        def test_kept():
            skip("later")
            assert True
    """)
    imported = _findings(imported_base, imported_head, [([], [
        _line(imported_head, '    skip("later")'),
    ])])
    imported_rules = [f.rule for f in imported if f.rule in {"skip-added", "skip-conditional-added"}]
    assert imported_rules == ["skip-conditional-added"]

    starred_head = _src("""
        from pytest import *

        def test_kept():
            skip("later")
            assert True
    """)
    starred = _findings(imported_base, starred_head, [([], [
        _line(starred_head, '    skip("later")'),
    ])])
    starred_rules = [f.rule for f in starred if f.rule in {"skip-added", "skip-conditional-added"}]
    assert starred_rules == ["skip-conditional-added"]

    qualified_head = _src("""
        import pytest

        def test_kept():
            pytest.skip("later")
            assert True
    """)
    qualified = _findings(imported_base, qualified_head, [([], [
        _line(qualified_head, '    pytest.skip("later")'),
    ])])
    qualified_rules = [f.rule for f in qualified if f.rule in {"skip-added", "skip-conditional-added"}]
    assert qualified_rules == ["skip-conditional-added"]

    mark_head = _src("""
        def skip(reason):
            return reason

        pytestmark = skip("not a pytest skip")

        def test_kept():
            assert True
    """)
    mark = _findings(imported_base, mark_head, [([], [
        _line(mark_head, 'pytestmark = skip("not a pytest skip")'),
    ])])
    assert not any(f.rule in {"skip-added", "skip-conditional-added"} for f in mark)

    imported_mark_head = _src("""
        from pytest import skip

        pytestmark = skip("later")

        def test_kept():
            assert True
    """)
    imported_mark = _findings(imported_base, imported_mark_head, [([], [
        _line(imported_mark_head, 'pytestmark = skip("later")'),
    ])])
    imported_mark_rules = [f.rule for f in imported_mark if f.rule in {"skip-added", "skip-conditional-added"}]
    assert imported_mark_rules == ["skip-conditional-added"]

    decorator_head = _src("""
        from unittest import skip

        @skip("reason")
        def test_kept():
            assert True
    """)
    decorator = _findings(imported_base, decorator_head, [([], [
        _line(decorator_head, '@skip("reason")'),
    ])])
    decorator_rules = [f.rule for f in decorator if f.rule in {"skip-added", "skip-conditional-added"}]
    assert decorator_rules == ["skip-added"]


def test_param_mark_and_comment_do_not_offset_a_real_marker(tmp_path):
    def run(name: str, base_src: str, head_src: str) -> list[dict]:
        repo = _init_repo(tmp_path / name)
        _write(repo, "tests/test_sample.py", base_src)
        base = _commit_all(repo, "base")
        _write(repo, "tests/test_sample.py", head_src)
        head = _commit_all(repo, "head")
        out = repo / "findings.json"
        proc = _guard(repo, base, head, out)
        return _assert_exit_matches_json(proc, out)

    param = run(
        "param",
        _src("""
            import pytest

            @pytest.mark.parametrize("x", [1, pytest.param(2, marks=pytest.mark.slow)])
            def test_one(x):
                assert x
        """),
        _src("""
            import pytest

            @pytest.mark.slow
            @pytest.mark.parametrize("x", [1, 2])
            def test_one(x):
                assert x
        """),
    )
    assert [f["message"] for f in param if f["rule"] == "deselected-marker-added"] == [
        "existing test test_one now carries `slow`, which the default run excludes",
    ]

    comment = run(
        "comment",
        _src("""
            import pytest

            pytestmark = []  # pytest.mark.slow used to be the default

            def test_kept():
                assert True
        """),
        _src("""
            import pytest

            pytestmark = pytest.mark.slow

            def test_kept():
                assert True
        """),
    )
    assert [f["message"] for f in comment if f["rule"] == "deselected-marker-added"] == [
        "existing test (whole module) now carries `slow`, which the default run excludes",
    ]


def test_multiline_skipif_condition_change_is_reported(tmp_path):
    repo = _init_repo(tmp_path)
    _write(repo, "tests/test_sample.py", _src("""
        import pytest

        @pytest.mark.skipif(
            condition=False,
            reason="optional",
        )
        def test_kept():
            assert True
    """))
    base = _commit_all(repo, "base")
    _write(repo, "tests/test_sample.py", _src("""
        import pytest

        @pytest.mark.skipif(
            condition=True,
            reason="optional",
        )
        def test_kept():
            assert True
    """))
    head = _commit_all(repo, "head")
    out = repo / "findings.json"
    proc = _guard(repo, base, head, out)
    findings = _assert_exit_matches_json(proc, out)
    assert any(f["rule"] == "skip-conditional-added" for f in findings)


def test_latin1_python_skip_is_reported(tmp_path):
    repo = _init_repo(tmp_path)
    rel = "tests/test_sample.py"
    _write_bytes(repo, rel, b"# coding: latin-1\nimport pytest\n\ndef test_kept():\n    assert True\n")
    base = _commit_all(repo, "base")
    _write_bytes(
        repo, rel,
        b"# coding: latin-1\nimport pytest\n\n"
        b"@pytest.mark.skip(reason=\"caf\xe9\")\n"
        b"def test_kept():\n    assert True\n",
    )
    head = _commit_all(repo, "head")
    out = repo / "findings.json"
    proc = _guard(repo, base, head, out)
    assert "Traceback" not in proc.stderr
    findings = _assert_exit_matches_json(proc, out)
    assert any(f["rule"] == "skip-added" and "café" in f["message"] for f in findings)


def test_reason_or_title_edits_are_not_new_skips(tmp_path):
    def run(name: str, rel: str, base_src: str, head_src: str) -> list[dict]:
        repo = _init_repo(tmp_path / name)
        _write(repo, rel, base_src)
        base = _commit_all(repo, "base")
        _write(repo, rel, head_src)
        head = _commit_all(repo, "head")
        out = repo / "findings.json"
        proc = _guard(repo, base, head, out)
        assert proc.returncode == 0, proc.stderr
        assert out.is_file()
        return json.loads(out.read_text(encoding="utf-8"))

    positional = run(
        "positional",
        "tests/test_sample.py",
        _src("""
            import pytest

            @pytest.mark.skip("old reason")
            def test_kept():
                assert True
        """),
        _src("""
            import pytest

            @pytest.mark.skip("new reason")
            def test_kept():
                assert True
        """),
    )
    assert not any(f["rule"] in {"skip-added", "skip-conditional-added"} for f in positional)

    bare = run(
        "bare",
        "tests/test_sample.py",
        _src("""
            import pytest

            @pytest.mark.skip
            def test_kept():
                assert True
        """),
        _src("""
            import pytest

            @pytest.mark.skip("only a reason")
            def test_kept():
                assert True
        """),
    )
    assert not any(f["rule"] in {"skip-added", "skip-conditional-added"} for f in bare)

    title = run(
        "title",
        "tests/sample.test.ts",
        "test.skip('a', () => { expect(1).toBe(1); });\n",
        "test.skip('b', () => { expect(1).toBe(1); });\n",
    )
    assert not any(f["rule"] in {"skip-added", "skip-conditional-added"} for f in title)
