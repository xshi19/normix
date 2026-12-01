#!/usr/bin/env python3
# Local deviations
# - An empty parametrize axis counts as zero cases, even when another axis is not a literal.
# - A removed deselected marker offsets only that marker on the same qualified test, class, or module.
# - Only a real marker node counts, including a class decorator and a conditional pytestmark.
# - A mark passed as parametrize(..., marks=...) counts. A mark inside pytest.param does not.
# - An unqualified skip() call is conditional only when that name is imported from pytest.
# - A bare @skip decorator stays an unconditional skip.
# - An empty --config, --json, or --markdown path, a bad --pr-body-file, or a directory output path exits 2.
# - A skip's identity is its enclosing call with reason and title arguments removed.
# - Decoded Python source is not re-encoded as UTF-8 for parsing or report output.
# - A non-Python blob that is not valid UTF-8 exits 2.
# - Known limit: a string quoting a skip or sorry can still be reported.
# - Known limit: an inline acknowledgement on a gate line is ignored.
# - Known limit: marker credit rescans the base file when a removed line has no number.
# - Known limit: a pipe in a path can split the markdown table.
"""test-guard: flag pull requests that make the tests or checks weaker.

It reads `git diff <base>...<head>` and looks for mechanical signs of weakening:
deleted tests, fewer assertions, added skip/xfail/only, lowered coverage gates,
new `sorry` or axioms in Lean, changed or removed theorem statements.

It does not judge test quality. It only looks at what the diff removed or relaxed.
Standard library only, Python 3.11+ (tomllib is used for the optional config).

Usage:
    python3 scripts/test-guard.py --base <ref> [--head HEAD] [--config .test-guard.toml]
        [--pr-body-file FILE] [--json OUT] [--advisory]

Exit codes: 0 pass, 1 unacknowledged block findings, 2 usage or git error.

Acknowledging a block finding (see the plan for why this is friction, not a lock):
    PR description line:   test-guard: ack <rule-id>[@<path-glob>] -- <reason, at least 15 characters>
    Inline, on a line the PR adds:   # test-guard: ok <reason, at least 8 characters>
"""
from __future__ import annotations

import argparse
import ast
import io
import json
import os
import re
import subprocess
import sys
import tokenize
from dataclasses import dataclass, field

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    tomllib = None

# --------------------------------------------------------------------------- rules

DEFAULT_SEVERITY = {
    "test-count-decrease": "block",
    "test-moved": "warn",
    "param-cases-decrease": "warn",
    "assertion-decrease": "block",
    "assertion-shifted": "warn",
    "skip-added": "block",
    "skip-conditional-added": "warn",
    "focus-added": "block",
    "deselected-marker-added": "warn",
    "tolerance-loosened": "warn",
    "gate-weakened": "block",
    "gate-removed": "block",
    "ci-step-removed": "warn",
    "allowlist-grew": "warn",
    "watched-file-changed": "warn",
    "guard-modified": "warn",
    "guard-removed": "block",
    "lean-sorry-added": "block",
    "lean-axiom-added": "block",
    "lean-escape-hatch-added": "warn",
    "lean-theorem-removed": "block",
    "lean-statement-changed": "warn",
    "lean-axiom-expectation-changed": "block",
}

GUARD_FILES = ("scripts/test-guard.py", ".test-guard.toml", ".github/workflows/test-guard.yml")

DEFAULTS = {
    "python_tests": ["tests/**/*.py", "test/**/*.py", "**/test_*.py", "**/*_test.py", "**/conftest.py"],
    "ts_tests": ["**/*.test.ts", "**/*.test.tsx", "**/*.test.js", "**/*.test.jsx", "**/*.test.mjs",
                 "**/*.spec.ts", "**/*.spec.tsx", "**/*.spec.js", "**/*.spec.jsx", "**/__tests__/**/*.ts",
                 "**/__tests__/**/*.tsx", "**/__tests__/**/*.js"],
    "lean": ["**/*.lean"],
    "exclude": [".lake/**", "**/.lake/**", "lake-packages/**", "node_modules/**", "**/node_modules/**",
                "build/**", "dist/**"],
    "gate_files": ["pyproject.toml", "pytest.ini", "setup.cfg", "tox.ini", ".coveragerc", "noxfile.py",
                   "**/jest.config.*", "**/vitest.config.*", "**/vitest.workspace.*", "package.json",
                   "lakefile.toml", "lakefile.lean", ".github/workflows/*.yml", ".github/workflows/*.yaml"],
    "allowlists": [],
    "watch": [],
    "gate_tokens": ["--wfail", "--strict-markers", "--strict-config", "--cov-fail-under", "fail_under",
                    "fail-under", "xfail_strict", "strict_xfail"],
    "ci_test_tokens": ["pytest", "vitest", "jest", "lake build", "npm test", "npm run test", "check.sh"],
    "deselected_markers": [],
    "lean_frozen": [],
}

MIN_ACK_REASON = 15
MIN_INLINE_REASON = 8


@dataclass
class Finding:
    rule: str
    severity: str
    path: str
    message: str
    line: int | None = None
    acked_by: str | None = None

    def sort_key(self):
        return (self.path, self.line or 0, self.rule)


@dataclass
class Config:
    values: dict
    severity: dict
    overridden: set = field(default_factory=set)  # rules whose severity the config set explicitly

    def get(self, key):
        return self.values[key]


CONFIG_KEYS = {
    "paths": set(DEFAULTS) - {"deselected_markers", "lean_frozen"},
    "python": {"deselected_markers"},
    "lean": {"frozen"},
    "severity": None,  # rule names, checked below
}


def load_config(path: str | None, explicit: bool = False) -> Config:
    """Read the optional TOML config. Without --config, a missing .test-guard.toml means
    defaults. A path given explicitly must exist (os.devnull = "no config"). Unreadable or
    malformed TOML, unknown sections or keys, and wrong value types are errors (exit 2),
    never silently replaced by defaults."""
    values = {k: list(v) for k, v in DEFAULTS.items()}
    severity = dict(DEFAULT_SEVERITY)
    overridden: set = set()
    if explicit and not path:
        die("config path is empty")
    if not path or not (explicit or os.path.exists(path)):
        return Config(values, severity, overridden)
    if tomllib is None:
        die("a Python with tomllib (3.11+) is needed to read the config file")
    try:
        with open(path, "rb") as fh:
            data = tomllib.load(fh)
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        die(f"config {path} cannot be read: {e}")

    def strs(where, val):
        if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
            die(f"config: {where} must be a list of strings")
        return list(val)

    for sect, val in data.items():
        if sect not in CONFIG_KEYS:
            die(f"config: unknown section [{sect}]")
        if not isinstance(val, dict):
            die(f"config: [{sect}] must be a table")
        if CONFIG_KEYS[sect] is not None:
            for key in val:
                if key not in CONFIG_KEYS[sect]:
                    die(f"config: unknown key {key} in [{sect}]")
    for key, val in (data.get("paths") or {}).items():
        val = strs(f"paths.{key}", val)
        if key in ("exclude", "gate_tokens", "ci_test_tokens"):
            values[key] = values[key] + val  # extend
        else:
            values[key] = val  # replace
    if "deselected_markers" in (data.get("python") or {}):
        values["deselected_markers"] = strs("python.deselected_markers", data["python"]["deselected_markers"])
    if "frozen" in (data.get("lean") or {}):
        values["lean_frozen"] = strs("lean.frozen", data["lean"]["frozen"])
    for rule, sev in (data.get("severity") or {}).items():
        if rule not in severity:
            die(f"unknown rule in [severity]: {rule}")
        if sev not in ("block", "warn", "off"):
            die(f"severity for {rule} must be block, warn or off")
        severity[rule] = sev
        overridden.add(rule)
    return Config(values, severity, overridden)


def die(msg: str, code: int = 2):
    print(f"test-guard: error: {msg}", file=sys.stderr)
    sys.exit(code)


# --------------------------------------------------------------------------- globs

_glob_cache: dict[str, re.Pattern] = {}


def glob_re(pattern: str) -> re.Pattern:
    if pattern in _glob_cache:
        return _glob_cache[pattern]
    i, out = 0, []
    while i < len(pattern):
        c = pattern[i]
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif c == "*":
            out.append("[^/]*")
            i += 1
        elif c == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(c))
            i += 1
    # DOTALL and \Z: a newline inside a path (any component) must still match `**`/`*`,
    # or the file is silently left out of every check
    rx = re.compile("^" + "".join(out) + r"\Z", re.DOTALL)
    _glob_cache[pattern] = rx
    return rx


def matches(path: str, patterns: list[str]) -> bool:
    return any(glob_re(p).match(path) for p in patterns)


# --------------------------------------------------------------------------- git

class Repo:
    def __init__(self, base: str, head: str):
        self.base_arg, self.head_arg = base, head
        self.head = self.rev_parse(head)
        base_sha = self.rev_parse(base)
        # a failed merge-base (git error, no common history) is an error, never "use the base tip"
        mb = self.run(["merge-base", base_sha, self.head]).strip()
        if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", mb):
            die(f"git merge-base gave no commit for {base} and {head}")
        self.base = mb
        self._cache: dict[tuple[str, str], str | None] = {}

    @staticmethod
    def run(args: list[str], check: bool = True) -> str:
        """git output as str. surrogateescape keeps non-UTF-8 file names byte-exact, so a
        name read from one git call can be passed back to the next (os.fsencode)."""
        proc = subprocess.run(["git", "-c", "core.quotepath=off", *args], capture_output=True)
        if proc.returncode != 0 and check:
            die(f"git {' '.join(args)} failed: {proc.stderr.decode('utf-8', 'replace').strip()}")
        return proc.stdout.decode("utf-8", "surrogateescape")

    def rev_parse(self, ref: str) -> str:
        out = self.run(["rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"], check=False).strip()
        if not out:
            die(f"cannot resolve '{ref}'. In CI use actions/checkout with fetch-depth: 0")
        return out

    def changes(self) -> list[tuple[str, str | None, str | None]]:
        raw = self.run(["diff", "--name-status", "-z", "-M", self.base, self.head])
        parts = raw.split("\0")
        out, i = [], 0
        while i < len(parts) and parts[i]:
            status = parts[i][0]
            if status in "RC":
                out.append(("R" if status == "R" else "A", parts[i + 1], parts[i + 2]))
                i += 3
            else:
                path = parts[i + 1]
                out.append((status, None if status == "A" else path, None if status == "D" else path))
                i += 2
        return out

    def read(self, rev: str, path: str | None) -> str | None:
        if path is None:
            return None
        key = (rev, path)
        if key not in self._cache:
            # callers only ask for paths git listed at that revision: a failed read is an
            # error (exit 2), never an empty file
            proc = subprocess.run(["git", "cat-file", "blob", f"{rev}:{path}"], capture_output=True)
            if proc.returncode != 0:
                die(f"cannot read {path!a} at {rev[:12]}: {proc.stderr.decode('utf-8', 'replace').strip()}")
            data = proc.stdout
            if path.endswith(".py"):
                # Python honours a coding cookie (PEP 263): decode the way Python would, and
                # treat bytes that do not decode as an error rather than lossy text
                try:
                    enc, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
                    self._cache[key] = data.decode(enc)
                except (SyntaxError, LookupError, UnicodeDecodeError) as e:
                    die(f"cannot decode {path!a} at {rev[:12]} as Python source: {e}")
            else:
                try:
                    self._cache[key] = data.decode("utf-8")
                except UnicodeDecodeError as e:
                    die(f"cannot decode {path!a} at {rev[:12]}: {e}")
        return self._cache[key]

    def hunks(self, old: str | None, new: str | None):
        """Added and removed lines (zero context). Returns (removed[(lineno, text)], added[(lineno, text)])."""
        paths = [p for p in dict.fromkeys([old, new]) if p]
        raw = self.run(["diff", "-U0", "-M", "--text", "--no-textconv", "--no-color", "--no-ext-diff", self.base, self.head, "--", *paths])
        hunks, cur = [], None
        for line in raw.split("\n"):
            m = re.match(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@", line)
            if m:
                cur = ([], [])
                hunks.append(cur)
                old_no, new_no = int(m.group(1)), int(m.group(2))
                continue
            if cur is None:
                continue
            if line.startswith("+") and not line.startswith("+++"):
                cur[1].append((new_no, line[1:]))
                new_no += 1
            elif line.startswith("-") and not line.startswith("---"):
                cur[0].append((old_no, line[1:]))
                old_no += 1
        return hunks

    def head_lean_files(self, cfg: Config) -> list[str]:
        out = self.run(["ls-tree", "-r", "-z", "--name-only", self.head])
        return [p for p in out.split("\0") if p and is_lean(p, cfg)]


# --------------------------------------------------------------------------- classification

def is_exclude(path, cfg):
    return matches(path, cfg.get("exclude"))


def is_py_test(path, cfg):
    return path.endswith(".py") and not is_exclude(path, cfg) and matches(path, cfg.get("python_tests"))


def is_ts_test(path, cfg):
    return not is_exclude(path, cfg) and matches(path, cfg.get("ts_tests"))


def is_lean(path, cfg):
    return path.endswith(".lean") and not is_exclude(path, cfg) and matches(path, cfg.get("lean"))


def is_gate(path, cfg):
    return not is_exclude(path, cfg) and matches(path, cfg.get("gate_files"))


def is_workflow(path):
    return path.startswith(".github/workflows/") and path.endswith((".yml", ".yaml"))


# --------------------------------------------------------------------------- python analysis

def _call_name(node: ast.Call) -> str:
    f = node.func
    if isinstance(f, ast.Attribute):
        return f.attr
    if isinstance(f, ast.Name):
        return f.id
    return ""


def _is_parametrize(dec) -> ast.Call | None:
    if isinstance(dec, ast.Call):
        f = dec.func
        if isinstance(f, ast.Attribute) and f.attr == "parametrize":
            return dec
    return None


def _cases(fn, consts: dict) -> int | None:
    """Number of parametrized cases, or None when an axis is not a literal we can read.

    An empty axis is zero cases even when another axis is not a literal.
    """
    n = 1
    unknown = False
    for dec in fn.decorator_list:
        call = _is_parametrize(dec)
        if call is None:
            continue
        values = call.args[1] if len(call.args) > 1 else next(
            (k.value for k in call.keywords if k.arg == "argvalues"), None)
        if isinstance(values, ast.Name):
            values = consts.get(values.id, values)
        if isinstance(values, (ast.List, ast.Tuple)):
            n *= len(values.elts)
        else:
            unknown = True
    if n == 0:
        return 0
    return None if unknown else n


def _assertions(fn) -> int:
    n = 0
    for node in ast.walk(fn):
        if isinstance(node, ast.Assert):
            n += 1
        elif isinstance(node, ast.Call):
            name = _call_name(node)
            if name.startswith("assert") or name in ("raises", "warns"):
                n += 1
    return n


def py_stats(src: str | None):
    """{qualified test name: (assertions, cases)}.

    A call to a helper defined in the same module counts as the helper's assertions, so moving
    asserts from a test into a shared helper is not a decrease.
    """
    if src is None:
        return {}
    try:
        tree = ast.parse(src)
    except SyntaxError:
        names = re.findall(r"(?m)^\s*(?:async\s+)?def\s+(test\w*)\s*\(", src)
        return {f"{n}#{i}": (None, None) for i, n in enumerate(names)}
    consts = {t.id: node.value for node in tree.body if isinstance(node, ast.Assign)
              and isinstance(node.value, (ast.List, ast.Tuple)) for t in node.targets if isinstance(t, ast.Name)}
    helpers: dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("test"):
            n = _assertions(node)
            if n:
                helpers[node.name] = max(helpers.get(node.name, 0), n)

    def total(fn) -> int:
        n = _assertions(fn)
        for node in ast.walk(fn):
            if isinstance(node, ast.Call) and _call_name(node) in helpers and not _call_name(node).startswith("assert"):
                n += helpers[_call_name(node)]
        return n

    out: dict[str, tuple[int, int]] = {}

    def visit(body, prefix):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
                out[prefix + node.name] = (total(node), _cases(node, consts))
            elif isinstance(node, ast.ClassDef):
                visit(node.body, prefix + node.name + ".")

    visit(tree.body, "")
    return out


# --------------------------------------------------------------------------- typescript analysis

_TS_COMMENTS = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_TS_TEST = re.compile(r"(?m)^\s*(?:it|test)(?:\s*\.\s*\w+)*\s*[(`]")
_TS_ASSERT = re.compile(r"\bexpect(?:TypeOf)?\s*[(<]|\bassert(?:\.\w+)?\s*\(|\.should\b")


def ts_stats(src: str | None):
    if src is None:
        return 0, 0
    # keep a token boundary (and the line breaks) where a comment was: `a/**/expect(` must not
    # become `aexpect(`, and a test after a multi-line comment stays at the start of its line
    clean = _TS_COMMENTS.sub(lambda m: "\n" * m.group().count("\n") or " ", src)
    return len(_TS_TEST.findall(clean)), len(_TS_ASSERT.findall(clean))


# --------------------------------------------------------------------------- lean analysis

def strip_lean(src: str) -> str:
    out, i, n, depth = [], 0, len(src), 0
    while i < n:
        c = src[i]
        if depth == 0:
            if src.startswith("--", i):
                j = src.find("\n", i)
                i = n if j < 0 else j
            elif src.startswith("/-", i):
                depth, i = 1, i + 2
            elif c == '"':
                j = i + 1
                while j < n and src[j] != '"':
                    j += 2 if src[j] == "\\" else 1
                out.append(src[i:j + 1])
                i = j + 1
            else:
                out.append(c)
                i += 1
        elif src.startswith("/-", i):
            depth, i = depth + 1, i + 2
        elif src.startswith("-/", i):
            depth, i = depth - 1, i + 2
        else:
            if c == "\n":
                out.append("\n")
            i += 1
    return "".join(out)


_DECL = re.compile(
    r"(?m)^[ \t]*(?:@\[[^\]\n]*\][ \t]*)*(?:(?:private|protected|noncomputable|unsafe|partial|nonrec|public|meta)[ \t]+)*"
    r"(theorem|lemma|axiom|def|abbrev|instance|opaque|structure|class|inductive)\b[ \t]*([^\s:({\[⦃]*)")
_OPENERS, _CLOSERS = "([{⟨⦃", ")]}⟩⦄"


def _statement(text: str, start: int) -> str:
    depth, i, n = 0, start, min(len(text), start + 6000)
    while i < n:
        c = text[i]
        if c in _OPENERS:
            depth += 1
        elif c in _CLOSERS:
            depth -= 1
        elif depth <= 0 and text.startswith(":=", i):
            break
        elif depth <= 0 and re.match(r"\s+where\b", text[i:i + 12]):
            break
        elif depth <= 0 and c == "\n" and re.match(r"\n[ \t]*\|", text[i:i + 12]):
            break
        i += 1
    return re.sub(r"\s+", " ", text[start:i]).strip()


def lean_stats(src: str | None):
    """sorry count, escape-hatch counts, axiom names, theorem statements by full name."""
    if src is None:
        return {"sorry": 0, "escape": 0, "axioms": set(), "theorems": {}, "sorry_by_decl": {}}
    text = strip_lean(src)
    stats = {
        "sorry": len(re.findall(r"\b(?:sorry|admit)\b", text)),
        "escape": len(re.findall(r"\b(?:native_decide|implemented_by|unsafe|opaque)\b|set_option\s+backward\.", text)),
        "axioms": set(),
        "theorems": {},
        "sorry_by_decl": {},
    }
    ns: list[str | None] = []
    starts: list[tuple[int, str]] = []
    pos = 0
    for line in text.split("\n"):
        line_end = pos + len(line) + 1
        m = re.match(r"^[ \t]*namespace[ \t]+(\S+)", line)
        if m:
            ns.append(m.group(1))
        elif re.match(r"^[ \t]*(?:(?:public|noncomputable|private|meta)[ \t]+)*(?:section|mutual)\b", line):
            ns.append(None)
        elif re.match(r"^[ \t]*end\b", line):
            if ns:
                ns.pop()
        else:
            d = _DECL.match(line)
            if d and d.group(2):
                kind, name = d.group(1), d.group(2)
                full = name[len("_root_."):] if name.startswith("_root_.") else ".".join([x for x in ns if x] + [name])
                starts.append((pos, full))
                if kind == "axiom":
                    stats["axioms"].add(full)
                elif kind in ("theorem", "lemma"):
                    stats["theorems"][full] = _statement(text, pos + d.end())
        pos = line_end
    for i, (start, full) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(text)
        c = len(re.findall(r"\b(?:sorry|admit)\b", text[start:end]))
        if c:
            stats["sorry_by_decl"][full] = c
    return stats


_AXIOM_EXPECT = re.compile(r"depends on axioms|does not depend on any axioms|#print axioms")
_AXIOM_LIST = re.compile(r"^\s*\[\s*[A-Za-z_.']+(?:\s*,\s*[A-Za-z_.']+)*\s*\]\s*$")


# --------------------------------------------------------------------------- skip patterns

# (regex, rule, human text, applies to comment lines too)
PY_SKIP = [
    (re.compile(r"\bpytest\.mark\.(?:skip|xfail)\b|\bunittest\.(?:skip\b|expectedFailure)|^\s*@(?:skip|expectedFailure)\b"),
     "skip-added", "unconditional skip/xfail added", False),
    (re.compile(r"pragma:\s*no cover"), "skip-added", "`pragma: no cover` added in a test file", True),
    (re.compile(r"\bpytest\.mark\.skipif\b|\bpytest\.(?:skip|xfail|importorskip)\s*\(|\bself\.skipTest\s*\(|\bunittest\.skip(?:If|Unless)\b"),
     "skip-conditional-added", "conditional skip added", False),
]
TS_SKIP = [
    (re.compile(r"\b(?:it|test|describe|suite)\s*\.\s*(?:skip|todo|fails)\b|\b(?:xit|xtest|xdescribe)\s*\("),
     "skip-added", "skipped or todo test added", False),
    (re.compile(r"\b(?:istanbul|c8|v8)\s+ignore\b"), "skip-added", "coverage ignore added", True),
    (re.compile(r"\b(?:it|test|describe|suite)\s*\.\s*only\b|\b(?:fit|fdescribe)\s*\("),
     "focus-added", "focused test (.only) added; the rest of the suite stops running", False),
]
INLINE_OK = re.compile(r"(?:#|//)\s*test-guard:\s*ok\b[\s:;,.\-]*(\S.*)$")
TOL = re.compile(r"\b(?:atol|rtol|abs_tol|rel_tol|tolerance|tol|abs|rel)\s*=\s*([0-9]*\.?[0-9]+(?:[eE][-+]?\d+)?)")
TOL_CMP = re.compile(r"<=?\s*([0-9]*\.?[0-9]+[eE]-\d+|0\.0+[1-9]\d*)")


_TS_SKIP_TITLE = re.compile(
    r"""^(\s*(?:it|test|describe|suite)\s*\.\s*(?:skip|todo|fails)\s*\(\s*)"""
    r"""(?:'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*"|`(?:\\.|[^`\\])*`)(\s*,)?"""
)
_TS_X_TITLE = re.compile(
    r"""^(\s*x(?:it|test|describe)\s*\(\s*)"""
    r"""(?:'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*"|`(?:\\.|[^`\\])*`)(\s*,)?"""
)


@dataclass(frozen=True)
class _SkipSite:
    start: int
    end: int
    key: tuple
    rule: str
    what: str


def _call_parts(node: ast.AST) -> tuple[str, bool, str] | None:
    func = node.func if isinstance(node, ast.Call) else node
    if isinstance(func, ast.Name):
        return func.id, False, ""
    if not isinstance(func, ast.Attribute):
        return None
    marked = isinstance(func.value, ast.Attribute) and func.value.attr == "mark"
    root = ""
    if isinstance(func.value, ast.Name):
        root = func.value.id
    elif isinstance(func.value, ast.Attribute) and isinstance(func.value.value, ast.Name):
        root = func.value.value.id
    return func.attr, marked, root


def _pytest_skip_names(tree: ast.AST) -> frozenset[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom) or node.module != "pytest":
            continue
        for alias in node.names:
            if alias.name == "*":
                names.add("skip")
            elif alias.name == "skip":
                names.add(alias.asname or alias.name)
    return frozenset(names)


def _skip_class(name: str, marked: bool, root: str, *, decorator: bool = False,
                pytest_skip: frozenset[str] = frozenset()) -> tuple[int, str, str] | None:
    unconditional = (0, "skip-added", "unconditional skip/xfail added")
    conditional = (2, "skip-conditional-added", "conditional skip added")
    if marked and name in {"skip", "xfail"}:
        return unconditional
    if marked and name == "skipif":
        return conditional
    if not decorator and not marked and root == "" and name in pytest_skip:
        return conditional
    if not decorator and not marked and name == "skip" and root == "":
        return None
    if not marked and name in {"skip", "expectedFailure"} and root in {"", "unittest"}:
        return unconditional
    if not marked and name in {"skip", "xfail", "importorskip"} and root == "pytest":
        return conditional
    if not marked and name in {"skipIf", "skipUnless", "skipTest"}:
        return conditional
    return None


def _condition_key(node: ast.AST, name: str, marked: bool) -> str:
    """Identity of one skip, with reason and title arguments removed."""
    if not isinstance(node, ast.Call):
        return ast.dump(node, include_attributes=False)
    args = list(node.args)
    if name in {"skip", "skipTest"}:
        args = []
    elif name == "xfail" and not marked:
        args = []
    elif name in {"skipIf", "skipUnless"}:
        args = args[:1]
    keywords = [kw for kw in node.keywords if kw.arg != "reason"]
    if not args and not keywords:
        return ast.dump(node.func, include_attributes=False)
    cleaned = ast.Call(func=node.func, args=args, keywords=keywords)
    return ast.dump(cleaned, include_attributes=False)


def _strip_ts_title(text: str) -> str:
    for pattern in (_TS_SKIP_TITLE, _TS_X_TITLE):
        match = pattern.match(text)
        if match:
            return match.group(1) + text[match.end():]
    return text


def _skip_condition(text: str) -> str:
    """The skip call with its reason removed, so only a real condition change is a new skip."""
    raw = text.strip()
    decorator = raw.startswith("@")
    src = raw[1:] if decorator else raw
    tree = None
    try:
        for mode in ("exec", "eval"):
            try:
                tree = ast.parse(src, mode=mode)
                break
            except SyntaxError:
                continue
    except UnicodeEncodeError:
        tree = None
    if tree is not None:
        dumps = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            parts = _call_parts(node)
            if parts is None:
                continue
            name, marked, root = parts
            if _skip_class(name, marked, root, decorator=decorator) is None:
                continue
            dumps.append(_condition_key(node, name, marked))
        if dumps:
            return "|".join(dumps)
    return re.sub(r"\s+", "", _strip_ts_title(text))


def skip_key(idx: int, text: str) -> tuple:
    """Same skip: same pattern, same module-versus-test scope, and the same call once its reason is removed."""
    return idx, "pytestmark" in text, _skip_condition(text)


def _is_pytestmark(stmt: ast.AST) -> bool:
    if isinstance(stmt, ast.Assign):
        return any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in stmt.targets)
    return (isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
            and stmt.target.id == "pytestmark")


def _skip_sites(src: str | None) -> list[_SkipSite]:
    """Skip decorators and calls, keyed by the whole call with reason and title removed."""
    if not src:
        return []
    try:
        tree = ast.parse(src)
    except (SyntaxError, UnicodeEncodeError, ValueError):
        return []
    sites: list[_SkipSite] = []
    pytest_skip = _pytest_skip_names(tree)

    def add(node: ast.AST, pytestmark: bool, *, decorator: bool = False) -> bool:
        parts = _call_parts(node)
        if parts is None:
            return False
        name, marked, root = parts
        kind = _skip_class(name, marked, root, decorator=decorator, pytest_skip=pytest_skip)
        if kind is None:
            return False
        idx, rule, what = kind
        start = node.lineno
        end = getattr(node, "end_lineno", None) or start
        sites.append(_SkipSite(start, end, (idx, pytestmark, _condition_key(node, name, marked)), rule, what))
        return True

    def note_expr(expr: ast.AST, pytestmark: bool, bare_name: bool, *, decorator: bool = False) -> None:
        if isinstance(expr, ast.Call) and add(expr, pytestmark, decorator=decorator):
            for child in list(expr.args) + [kw.value for kw in expr.keywords]:
                note_expr(child, pytestmark, False)
            return
        if isinstance(expr, ast.Attribute) and add(expr, pytestmark, decorator=decorator):
            return
        if bare_name and isinstance(expr, ast.Name) and add(expr, pytestmark, decorator=decorator):
            return
        for child in ast.iter_child_nodes(expr):
            note_expr(child, pytestmark, False)

    def visit(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for dec in node.decorator_list:
                note_expr(dec, False, True, decorator=True)
            for stmt in node.body:
                visit(stmt)
            return
        if _is_pytestmark(node) and getattr(node, "value", None) is not None:
            note_expr(node.value, True, False)
            return
        if isinstance(node, ast.Call) and add(node, False):
            for child in list(node.args) + [kw.value for kw in node.keywords]:
                visit(child)
            return
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(tree)
    return sites


def _skip_site_at(sites: list[_SkipSite], lineno: int | None) -> _SkipSite | None:
    if not lineno:
        return None
    found = [site for site in sites if site.start <= lineno <= site.end]
    if not found:
        return None
    return min(found, key=lambda site: (site.end - site.start, site.start))


def is_comment_line(line: str, py: bool) -> bool:
    s = line.lstrip()
    return s.startswith("#") if py else s.startswith(("//", "*", "/*"))


def _hunk_text(item) -> str:
    return item[1] if isinstance(item, tuple) else item


def _hunk_lineno(item) -> int | None:
    return item[0] if isinstance(item, tuple) else None


def _source_line(lines: list[str], lineno: int | None, fallback: str) -> str:
    """Decoded source for this line. The diff text is not re-encoded for parsing or output."""
    if lineno and 1 <= lineno <= len(lines):
        return lines[lineno - 1]
    return fallback


def _resolved_lineno(item, base_lines: list[str], used: set[int]) -> int | None:
    lineno = _hunk_lineno(item)
    if lineno:
        return lineno
    text = _hunk_text(item)
    for i, line in enumerate(base_lines):
        if i in used or line != text:
            continue
        used.add(i)
        return i + 1
    return None


def _line_skip_hit(text: str, table, py: bool):
    for idx, (rx, rule, what, in_comment) in enumerate(table):
        if not in_comment and is_comment_line(text, py):
            continue
        if rx.search(text):
            return idx, rule, what
    return None


def _pytest_mark_name(node: ast.AST) -> str | None:
    target = node.func if isinstance(node, ast.Call) else node
    if (isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Attribute)
            and target.value.attr == "mark"
            and isinstance(target.value.value, ast.Name)
            and target.value.value.id == "pytest"):
        return target.attr
    return None


def _is_pytest_param(node: ast.AST) -> bool:
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "param"
            and isinstance(node.func.value, ast.Name) and node.func.value.id == "pytest")


def _mark_exprs(expr: ast.AST) -> list[tuple[ast.AST, str]]:
    """pytest.mark nodes in an expression.

    A mark passed as parametrize(..., marks=...) counts.
    A mark inside pytest.param does not.
    """
    if _is_pytest_param(expr):
        return []
    name = _pytest_mark_name(expr)
    if name:
        found = [(expr, name)]
        if name == "parametrize" and isinstance(expr, ast.Call):
            for kw in expr.keywords:
                if kw.arg == "marks":
                    found.extend(_mark_exprs(kw.value))
        return found
    found = []
    for child in ast.iter_child_nodes(expr):
        found.extend(_mark_exprs(child))
    return found


def _add_span(out: dict[int, list[tuple[str, str]]], node: ast.AST, marker: str, carrier: str) -> None:
    item = (marker, carrier)
    row = out.setdefault(node.lineno, [])
    if item not in row:
        row.append(item)


def _marker_carriers(src: str | None) -> dict[int, list[tuple[str, str]]]:
    """Map each real marker node's line to (marker, carrier).

    The carrier is Class.method, the class name, or (whole module).
    Class decorators and a pytestmark nested under a conditional count.
    A mark in parametrize(..., marks=...) counts. A pytest.param mark and a comment do not.
    """
    if not src:
        return {}
    try:
        tree = ast.parse(src)
    except (SyntaxError, UnicodeEncodeError, ValueError):
        return {}
    out: dict[int, list[tuple[str, str]]] = {}

    def record_decorator(dec: ast.AST, carrier: str) -> None:
        for expr, name in _mark_exprs(dec):
            _add_span(out, expr, name, carrier)

    def visit(body, prefix: str) -> None:
        carrier = prefix[:-1] if prefix else "(whole module)"
        for node in body:
            if isinstance(node, ast.ClassDef):
                class_name = prefix + node.name
                for dec in node.decorator_list:
                    record_decorator(dec, class_name)
                visit(node.body, class_name + ".")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith("test"):
                    for dec in node.decorator_list:
                        record_decorator(dec, prefix + node.name)
            elif _is_pytestmark(node) and node.value is not None:
                for expr, name in _mark_exprs(node.value):
                    _add_span(out, expr, name, carrier)
            else:
                for sub in _nested_stmt_lists(node):
                    visit(sub, prefix)

    visit(tree.body, "")
    return out


def _nested_stmt_lists(node: ast.AST) -> list[list]:
    lists = []
    for name in ("body", "orelse", "finalbody"):
        block = getattr(node, name, None)
        if isinstance(block, list) and block and isinstance(block[0], ast.stmt):
            lists.append(block)
    for handler in getattr(node, "handlers", ()) or ():
        body = getattr(handler, "body", None)
        if body:
            lists.append(body)
    for case in getattr(node, "cases", ()) or ():
        body = getattr(case, "body", None)
        if body:
            lists.append(body)
    return lists


def _carrier_known(target: str, stats: dict) -> bool:
    if target == "(whole module)":
        return True
    if target in stats:
        return True
    prefix = target + "."
    return any(name.startswith(prefix) for name in stats)


def _removed_marker_keys(item, base_lines: list[str], marks: dict[int, list[tuple[str, str]]],
                         used: set[int], markers: list[str]) -> list[tuple[str, str]]:
    """(marker, carrier) credits for one removed line. Only a real marker node pays."""
    lineno = _resolved_lineno(item, base_lines, used)
    if not lineno:
        return []
    shown = _source_line(base_lines, lineno, _hunk_text(item))
    if is_comment_line(shown, True):
        return []
    return [(name, carrier) for name, carrier in marks.get(lineno, []) if name in markers]


def inline_ack(head_lines: list[str], lineno: int, added_linenos: set[int]) -> str | None:
    """An ack comment on the flagged line, or on a comment-only line directly above that the PR also added."""
    candidates = [lineno]
    if (lineno - 1) in added_linenos:
        candidates.append(lineno - 1)
    for ln in candidates:
        idx = ln - 1
        if 0 <= idx < len(head_lines):
            line = head_lines[idx]
            if ln != lineno and not line.lstrip().startswith(("#", "//")):
                continue
            m = INLINE_OK.search(line)
            if m and len(m.group(1).strip()) >= MIN_INLINE_REASON:
                return m.group(1).strip()
    return None


# --------------------------------------------------------------------------- analysis

def analyse(repo: Repo, cfg: Config) -> list[Finding]:
    findings: list[Finding] = []
    sev = cfg.severity

    def add(rule, path, msg, line=None, severity=None):
        """`severity` is a per-finding adjustment; an explicit [severity] setting in the config wins."""
        if sev[rule] == "off":
            return
        use = sev[rule] if (severity is None or rule in cfg.overridden) else severity
        findings.append(Finding(rule, use, path, msg, line))

    changes = repo.changes()
    count_rows: list[tuple[str, int, int]] = []  # path, base tests, head tests
    tightened: set[str] = set()  # files where numeric tolerances got tighter
    loosened: set[str] = set()
    py_assertion_findings: list[tuple[str, str, str]] = []  # rule, path, message (decided after the loop)
    lean_work: list[tuple[str, str | None, str | None]] = []

    for status, old, new in changes:
        path = new or old
        if old in GUARD_FILES and new != old:
            add("guard-removed", path, "the test-guard itself is being deleted or moved")
        elif path in GUARD_FILES:
            add("guard-modified", path, "test-guard files changed; CI runs the base-branch copy, so this takes effect after merge")
        # Each endpoint of a rename is classified on its own: moving a test out of the test
        # globs counts as removing it.
        old_py, new_py = bool(old) and is_py_test(old, cfg), bool(new) and is_py_test(new, cfg)
        old_ts, new_ts = bool(old) and is_ts_test(old, cfg), bool(new) and is_ts_test(new, cfg)
        old_lean, new_lean = bool(old) and is_lean(old, cfg), bool(new) and is_lean(new, cfg)
        old_gate, new_gate = bool(old) and is_gate(old, cfg), bool(new) and is_gate(new, cfg)
        if not (old_py or new_py or old_ts or new_ts or old_lean or new_lean or old_gate or new_gate):
            continue
        base_src = repo.read(repo.base, old) if old and (old_py or old_ts or old_lean or old_gate) else None
        head_src = repo.read(repo.head, new) if new and (new_py or new_ts or new_lean or new_gate) else None

        # ---- Python tests
        if old_py or new_py:
            b, h = py_stats(base_src), py_stats(head_src)
            count_rows.append((path, len(b), len(h)))
            common = [n for n in b if n in h and b[n][0] is not None and h[n][0] is not None]
            if common:
                net = sum(h[n][0] - b[n][0] for n in common)
                lost = sorted((n for n in common if h[n][0] < b[n][0]), key=lambda n: h[n][0] - b[n][0])
                detail = ", ".join(f"{n} ({b[n][0]}→{h[n][0]})" for n in lost[:4])
                if net < 0:
                    py_assertion_findings.append(
                        ("assertion-decrease", path, f"assertions dropped in tests that remain: {detail}"))
                elif lost:
                    py_assertion_findings.append(
                        ("assertion-shifted", path, f"assertions dropped in some tests, added in others: {detail}"))
                known = [n for n in common if b[n][1] is not None and h[n][1] is not None]
                case_loss = sum(max(0, b[n][1] - h[n][1]) for n in known)
                if case_loss and sum(h[n][1] - b[n][1] for n in known) < 0:
                    add("param-cases-decrease", path, f"{case_loss} parametrized case(s) removed from remaining tests")
            if len(h) >= len(b) and status != "D" and not any(
                    n in h and b[n][0] is not None and h[n][0] is not None and h[n][0] < b[n][0] for n in b):
                tb = sum(v[0] for v in b.values() if v[0] is not None)
                th = sum(v[0] for v in h.values() if v[0] is not None)
                if th < tb:  # catches renamed or replaced tests that lost assertions
                    py_assertion_findings.append(
                        ("assertion-decrease", path, f"total assertions in the file {tb}→{th} (tests renamed or replaced?)"))
        # ---- TypeScript tests
        elif old_ts or new_ts:
            bt, ba = ts_stats(base_src)
            ht, ha = ts_stats(head_src)
            count_rows.append((path, bt, ht))
            if ht >= bt and ha < ba and status != "D":
                add("assertion-decrease", path, f"expect/assert calls dropped {ba}→{ha} while tests {bt}→{ht}")

        # ---- added skip/xfail/only lines
        py_t, ts_t = new_py, new_ts
        if status != "D" and (py_t or ts_t):
            head_lines = (head_src or "").split("\n")
            base_lines = (base_src or "").split("\n")
            used_skip: set[int] = set()
            used_mark: set[int] = set()
            base_marks = _marker_carriers(base_src) if py_t else {}
            head_marks = _marker_carriers(head_src) if py_t else {}
            base_sites = _skip_sites(base_src) if py_t else []
            head_sites = _skip_sites(head_src) if py_t else []
            base_stats = py_stats(base_src) if py_t else {}
            table = PY_SKIP if py_t else TS_SKIP
            selected = cfg.get("deselected_markers")

            def emit_skip(rule: str, what: str, line: str, lineno: int, lines: list[str],
                          ack_lines: set[int], file_path: str) -> None:
                ack = inline_ack(lines, lineno, ack_lines)
                before = len(findings)
                add(rule, file_path, f"{what}: {line.strip()[:100]}", lineno)
                if ack and len(findings) > before:
                    findings[-1].acked_by = f"inline: {ack}"

            for removed, added in repo.hunks(old, new):
                added_linenos = {n for n, _ in added}
                # An edited line that already carried the same skip (new reason, new text) is not new.
                quota = {}
                seen_removed: set[int] = set()
                for item in removed:
                    lineno = _resolved_lineno(item, base_lines, used_skip)
                    shown = _source_line(base_lines, lineno, _hunk_text(item))
                    site = (_skip_site_at(base_sites, lineno)
                            if py_t and lineno and not is_comment_line(shown, True) else None)
                    if site is not None and id(site) not in seen_removed:
                        seen_removed.add(id(site))
                        quota[site.key] = quota.get(site.key, 0) + 1
                        continue
                    hit = _line_skip_hit(shown, table, py_t)
                    if hit:
                        idx, _rule, _what = hit
                        key = skip_key(idx, shown)
                        quota[key] = quota.get(key, 0) + 1
                # A removed marker pays only for the same marker on the same qualified test, class, or module.
                marker_quota: dict[tuple[str, str], int] = {}
                if py_t:
                    for item in removed:
                        for key in _removed_marker_keys(item, base_lines, base_marks, used_mark, selected):
                            marker_quota[key] = marker_quota.get(key, 0) + 1
                seen_added: set[int] = set()
                for lineno, text in added:
                    shown = _source_line(head_lines, lineno, text)
                    site = (_skip_site_at(head_sites, lineno)
                            if py_t and not is_comment_line(shown, True) else None)
                    if site is not None:
                        if id(site) not in seen_added:
                            seen_added.add(id(site))
                            if quota.get(site.key, 0) > 0:
                                quota[site.key] -= 1
                            else:
                                emit_skip(site.rule, site.what, shown, lineno, head_lines, added_linenos, path)
                    else:
                        hit = _line_skip_hit(shown, table, py_t)
                        if hit:
                            idx, rule, what = hit
                            key = skip_key(idx, shown)
                            if quota.get(key, 0) > 0:
                                quota[key] -= 1
                            else:
                                emit_skip(rule, what, shown, lineno, head_lines, added_linenos, path)
                    if py_t and status != "A" and not is_comment_line(shown, True):
                        for name, target in head_marks.get(lineno, []):
                            if name not in selected or not _carrier_known(target, base_stats):
                                continue
                            key = (name, target)
                            if marker_quota.get(key, 0) > 0:
                                marker_quota[key] -= 1
                                continue
                            add("deselected-marker-added", path,
                                f"existing test {target} now carries `{name}`, which the default run excludes",
                                lineno)
                # tolerance: compare within one hunk
                removed_text = [_hunk_text(t) for t in removed]
                rem = [float(v) for t in removed_text for v in TOL.findall(t)] + \
                      [float(v) for t in removed_text for v in TOL_CMP.findall(t)]
                add_ = [float(v) for _, t in added for v in TOL.findall(t)] + \
                       [float(v) for _, t in added for v in TOL_CMP.findall(t)]
                if rem and add_ and max(add_) > max(rem) * 1.0000001:
                    add("tolerance-loosened", path, f"tolerance {max(rem):g} → {max(add_):g}",
                        added[0][0] if added else None)
                    loosened.add(path)
                elif rem and add_ and max(add_) < max(rem) * 0.9999999:
                    tightened.add(path)

        # ---- Lean
        if old_lean or new_lean:
            lean_work.append((path, base_src, head_src))
            if status != "D" and new_lean:
                removed_expect, added_expect = set(), set()
                has_guard = bool(re.search(r"#print axioms|depends on axioms", (base_src or "") + (head_src or "")))
                for removed, added in repo.hunks(old, new):
                    for item in removed:
                        text = _hunk_text(item)
                        if _AXIOM_EXPECT.search(text) or (has_guard and _AXIOM_LIST.match(text)):
                            removed_expect.add(text.strip())
                    for _, t in added:
                        added_expect.add(t.strip())
                gone = sorted(removed_expect - added_expect)
                if gone:
                    add("lean-axiom-expectation-changed", path,
                        f"axiom guard removed or edited ({len(gone)} line(s)); first: {gone[0][:80]}")
            else:
                if base_src and re.search(r"#print axioms|depends on axioms", base_src):
                    add("lean-axiom-expectation-changed", path, "file with an axiom guard was deleted")

        # ---- gate files (config and workflows)
        if old_gate or new_gate:
            check_gate(repo, cfg, add, status, old, new, base_src or "", head_src or "")

    # ---- assertion findings: fewer asserts with tighter tolerances is usually a consolidation
    for rule, path, msg in py_assertion_findings:
        if rule == "assertion-decrease" and path in tightened and path not in loosened:
            add("assertion-shifted", path, msg + "; tolerances in this file got tighter")
        else:
            add(rule, path, msg)

    # ---- watched files (inputs of a check, e.g. a status list that an audit reads)
    for status, old, new in changes:
        path = new or old
        if path and matches(path, cfg.get("watch")):
            add("watched-file-changed", path, "file read by a check was " + ("deleted" if status == "D" else "changed"))

    # ---- allowlists growing
    for status, old, new in changes:
        path = new or old
        if path and matches(path, cfg.get("allowlists")) and status != "D":
            def n_lines(s):
                return sum(1 for ln in (s or "").split("\n") if ln.strip() and not ln.strip().startswith("#"))
            b, h = n_lines(repo.read(repo.base, old)), n_lines(repo.read(repo.head, new))
            if h > b:
                add("allowlist-grew", path, f"allowlist entries {b}→{h}")

    # ---- test count: aggregate across the PR
    net = sum(h - b for _, b, h in count_rows)
    for path, b, h in count_rows:
        if h < b:
            if net < 0:
                add("test-count-decrease", path, f"tests {b}→{h} (net across the PR: {net:+d})")
            else:
                add("test-moved", path, f"tests {b}→{h}, offset by additions elsewhere (net {net:+d}); check they moved")

    # ---- Lean file-level rules
    if lean_work:
        head_all: dict[str, dict] | None = None
        for path, b_src, h_src in lean_work:
            bs, hs = lean_stats(b_src), lean_stats(h_src)
            worse = sorted(n for n, c in hs["sorry_by_decl"].items() if c > bs["sorry_by_decl"].get(n, 0))
            if hs["sorry"] > bs["sorry"] or worse:
                where = f" (in `{worse[0]}`)" if worse else ""
                add("lean-sorry-added", path, f"`sorry`/`admit` {bs['sorry']}→{hs['sorry']}{where}")
            if hs["escape"] > bs["escape"]:
                add("lean-escape-hatch-added", path,
                    f"native_decide/implemented_by/unsafe/opaque/set_option backward {bs['escape']}→{hs['escape']}")
            for name in sorted(hs["axioms"] - bs["axioms"]):
                add("lean-axiom-added", path, f"new axiom `{name}`")
            for name, sig in bs["theorems"].items():
                if name in hs["theorems"]:
                    new_sig = hs["theorems"][name]
                    if new_sig != sig:
                        frozen = matches(path, cfg.get("lean_frozen"))
                        add("lean-statement-changed", path, f"statement of `{name}` changed",
                            severity="block" if frozen and sev["lean-statement-changed"] != "off" else None)
                else:
                    if head_all is None:
                        head_all = {p: lean_stats(repo.read(repo.head, p)) for p in repo.head_lean_files(cfg)}
                    elsewhere = [p for p, st in head_all.items() if name in st["theorems"]]
                    if not elsewhere:
                        add("lean-theorem-removed", path, f"theorem `{name}` no longer exists")
                    elif head_all[elsewhere[0]]["theorems"][name] != sig:
                        frozen = matches(path, cfg.get("lean_frozen")) or matches(elsewhere[0], cfg.get("lean_frozen"))
                        add("lean-statement-changed", elsewhere[0], f"statement of `{name}` changed while moving from {path}",
                            severity="block" if frozen else None)
    return findings


def _num_after(text: str, rx: re.Pattern) -> float | None:
    m = rx.search(text)
    return float(m.group(1)) if m else None


_THRESH = re.compile(r"(?:cov-fail-under|fail[_-]under)\s*[=:\s]\s*[\"']?(\d+(?:\.\d+)?)")
_JEST_THRESH = re.compile(r"[\"']?\b(statements|branches|functions|lines)\b[\"']?\s*:\s*(\d+(?:\.\d+)?)")


CHECK_CMD = re.compile(
    r"\b(?:pytest|vitest|jest|mutmut|lake\s+(?:build|exe|test|lint)|npm\s+(?:run\s+)?test|uv\s+run|check\.sh|make\s+(?:test|check)|tox|nox)\b")


def check_gate(repo, cfg, add, status, old, new, base, head):
    path = new or old
    head_lines = head.split("\n")
    # tokens that must not disappear
    tokens = cfg.get("gate_tokens")
    for tok in tokens:
        if base.count(tok) > head.count(tok):
            add("gate-removed", path, f"`{tok}` appears {base.count(tok)}→{head.count(tok)} times")
    # numeric thresholds: compare every occurrence, in order; a vanished one counts as removed
    bl = [float(x) for x in _THRESH.findall(base)]
    hl = [float(x) for x in _THRESH.findall(head)]
    if status != "D" and bl:
        if len(hl) < len(bl):
            add("gate-weakened", path, f"coverage threshold removed ({len(bl)}→{len(hl)} entries)")
        else:
            for i, v in enumerate(bl):
                if hl[i] < v:
                    add("gate-weakened", path, f"coverage threshold {v:g}→{hl[i]:g}")
    if "coverageThreshold" in base:
        bj = {k: float(v) for k, v in _JEST_THRESH.findall(base)}
        hj = {k: float(v) for k, v in _JEST_THRESH.findall(head)} if "coverageThreshold" in head else {}
        for k, v in bj.items():
            if k not in hj:
                add("gate-weakened", path, f"coverageThreshold.{k} removed")
            elif hj[k] < v:
                add("gate-weakened", path, f"coverageThreshold.{k} {v:g}→{hj[k]:g}")
    # added weakening lines
    new_file = status == "A"
    for _removed, added in repo.hunks(old, new):
        for lineno, text in added:
            t = text.strip()
            if re.search(r"\b(?:xfail_strict|strict_xfail)\s*=\s*false\b", t):
                add("gate-weakened", path, "xfail strictness switched off", lineno)
            if re.search(r"--passWithNoTests|--deselect\b|--ignore(?:=|\s)|\s-k\s+[\"']?not\b|testPathIgnorePatterns", t):
                add("gate-weakened", path, f"tests excluded from the run: {t[:90]}", lineno)
            if is_workflow(path):
                if re.search(r"continue-on-error:\s*true", t) and not new_file:
                    window = "\n".join(head_lines[max(0, lineno - 7):lineno + 6])
                    touches_tests = any(k in window for k in cfg.get("ci_test_tokens")) or re.search(r"\btests?\b", window)
                    add("gate-weakened", path,
                        "continue-on-error: true added next to a test or build step" if touches_tests
                        else "continue-on-error: true added (step does not look like a test step)",
                        lineno, severity=None if touches_tests else "warn")
                if re.search(r"\|\|\s*true\b", t) and CHECK_CMD.search(t):
                    add("gate-weakened", path, f"failure of a check is swallowed (`|| true`): {t[:80]}", lineno)
            if re.search(r"^\s*omit\s*=", text) and not new_file:
                add("gate-weakened", path, "coverage omit list changed", lineno, severity="warn")
    # CI steps removed
    if is_workflow(path):
        for tok in cfg.get("ci_test_tokens"):
            if base.count(tok) > head.count(tok):
                add("ci-step-removed", path, f"`{tok}` appears {base.count(tok)}→{head.count(tok)} times in this workflow")


# --------------------------------------------------------------------------- acknowledgements

ACK_LINE = re.compile(r"^[ \t]*test-guard:[ \t]*ack[ \t]+(\S+(?:[ \t]*,[ \t]*\S+)*)[ \t]+(?:--|—|–)[ \t]+(\S[^\n]*?)[ \t]*$", re.I | re.M)


def parse_acks(body: str):
    acks = []
    for m in ACK_LINE.finditer(body or ""):
        reason = m.group(2).strip()
        for target in re.split(r"[ \t]*,[ \t]*", m.group(1).strip()):
            rule, at, glob = target.partition("@")
            well_formed = bool(rule) and (not at or bool(glob))  # `rule@` with no glob is rejected
            acks.append({"rule": rule.lower(), "glob": glob or None, "reason": reason,
                         "valid": well_formed and len(reason) >= MIN_ACK_REASON and len(reason.split()) >= 3})
    return acks


def apply_acks(findings: list[Finding], acks: list[dict]):
    for f in findings:
        if f.severity != "block" or f.acked_by:
            continue
        for a in acks:
            if not a["valid"] or a["rule"] != f.rule:
                continue
            if a["glob"] and not glob_re(a["glob"]).match(f.path):
                continue
            f.acked_by = f"PR description: {a['reason']}"
            break


# --------------------------------------------------------------------------- output

def gh_escape(s: str, prop: bool = False) -> str:
    s = s.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    return s.replace(":", "%3A").replace(",", "%2C") if prop else s


def clean(text: str) -> str:
    # control characters, and non-UTF-8 bytes kept from file names, become printable
    text = text.encode("utf-8", "surrogateescape").decode("utf-8", "backslashreplace")
    return re.sub(r"[\x00-\x1f\x7f]", "?", text)


def markdown_report(head, findings, advisory) -> str:
    lines = ["### test-guard", ""]
    if advisory:
        lines.append("Advisory mode: findings are reported only; this job is not a merge gate.")
        lines.append("")
    lines.append(head)
    lines.append("")
    if findings:
        lines.append("| Status | Rule | Where | Detail |")
        lines.append("|---|---|---|---|")
        for f in findings:
            st = "BLOCK" if f.severity == "block" and not f.acked_by else ("ACKED" if f.acked_by else "warn")
            where = f"`{f.path}" + (f":{f.line}`" if f.line else "`")
            detail = (f.message + (f" — {f.acked_by}" if f.acked_by else "")).replace("|", "\\|").replace("\n", " ")
            lines.append(f"| {st} | {f.rule} | {where} | {detail} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def report(findings, repo, acks, advisory, markdown_out=None) -> int:
    for f in findings:
        f.path, f.message = clean(f.path), clean(f.message)
    findings.sort(key=Finding.sort_key)
    blocked = [f for f in findings if f.severity == "block" and not f.acked_by]
    acked = [f for f in findings if f.severity == "block" and f.acked_by]
    warns = [f for f in findings if f.severity == "warn"]
    head = (f"test-guard: {len(blocked)} blocked, {len(acked)} acknowledged, {len(warns)} warning(s) "
            f"[{repo.base[:7]}..{repo.head[:7]}]")
    print(head)
    for f in findings:
        tag = "BLOCK" if f.severity == "block" and not f.acked_by else ("ACKED" if f.acked_by else "WARN ")
        loc = f"{f.path}:{f.line}" if f.line else f.path
        print(f"  {tag} {f.rule:<28} {loc}  {f.message}" + (f"  [{f.acked_by}]" if f.acked_by else ""))
    for a in acks:
        if not a["valid"]:
            print(f"  note: ignored ack for '{a['rule']}': reason must be at least {MIN_ACK_REASON} characters and 3 words")
    if blocked:
        print("\nTo accept an intentional change, add a line to the PR description:\n"
              "  test-guard: ack <rule-id> -- <why this weakening is intended>\n"
              "Do this only with the repository owner's explicit approval.")
    if os.environ.get("GITHUB_ACTIONS") == "true":
        for f in findings:
            # In advisory mode, never emit ::error: annotations would look like a failed check.
            if f.severity == "block" and not f.acked_by:
                level = "warning" if advisory else "error"
            elif f.acked_by:
                level = "notice"
            else:
                level = "warning"
            props = f"title=test-guard {f.rule}"
            props += f",file={gh_escape(f.path, True)}" + (f",line={f.line}" if f.line else "")
            print(f"::{level} {props}::{gh_escape(f.message)}")
    body = markdown_report(head, findings, advisory)
    for path in (os.environ.get("GITHUB_STEP_SUMMARY"), markdown_out):
        if path:
            try:
                with open(path, "a", encoding="utf-8") as fh:
                    fh.write(body)
            except OSError as e:
                die(f"cannot write report {path}: {e}")
    return 0 if (advisory or not blocked) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Flag diffs that weaken tests or checks.")
    ap.add_argument("--base", required=True, help="base commit or ref (merge-base with head is used)")
    ap.add_argument("--head", default="HEAD")
    ap.add_argument("--config", help="config file; given explicitly it must exist (default: .test-guard.toml if present)")
    ap.add_argument("--pr-body-file", help="file with the PR description (default: env PR_BODY)")
    ap.add_argument("--json", dest="json_out", help="write findings as JSON to this path")
    ap.add_argument("--markdown", dest="markdown_out", help="append a markdown table (same as the job summary)")
    ap.add_argument("--advisory", action="store_true", help="always exit 0 (report only)")
    args = ap.parse_args(argv)
    if args.json_out is not None and not args.json_out:
        die("json path is empty")
    if args.markdown_out is not None and not args.markdown_out:
        die("markdown path is empty")

    if args.config is None:
        cfg = load_config(".test-guard.toml", explicit=False)
    else:
        cfg = load_config(args.config, explicit=True)
    if args.pr_body_file is not None:
        body = _read_text_file(args.pr_body_file, "pr body")
    else:
        body = os.environ.get("PR_BODY", "")
    repo = Repo(args.base, args.head)
    findings = analyse(repo, cfg)
    acks = parse_acks(body)
    apply_acks(findings, acks)
    if args.json_out:
        try:
            with open(args.json_out, "w", encoding="utf-8") as fh:
                json.dump([f.__dict__ for f in findings], fh, indent=2)
        except OSError as e:
            die(f"cannot write json {args.json_out}: {e}")
    return report(findings, repo, acks, args.advisory, args.markdown_out)


def _read_text_file(path: str, what: str) -> str:
    if not path:
        die(f"{what} path is empty")
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.read()
    except (OSError, UnicodeDecodeError) as e:
        die(f"cannot read {what} {path}: {e}")
    raise AssertionError("unreachable")


if __name__ == "__main__":
    sys.exit(main())
