#!/usr/bin/env python3
"""tier-check: compute the merge risk tier (A/B/C/D or block) of a pull request.

Reads `git diff <base>...<head>` and the tier rules file `.merge-tiers.toml`
as it exists on the BASE ref, so a pull request cannot change its own tier.

Tiers: A (text/style), B (small code), C (needs owner approval),
D (two reviews plus owner approval), block (must be fixed first).

Standard library only, Python 3.11+.

Usage:
    python3 scripts/tier_check.py --base <ref> [--head HEAD] [--rules .merge-tiers.toml]
        [--pr-title-file FILE] [--test-guard-json FILE] [--generated-verified]
        [--json OUT]

Exit codes: 0 tier computed (any of A-D), 1 block, 2 usage or git error.

Replay / import (the file is an importable module):
    import sys
    sys.path.insert(0, "scripts")
    import tier_check as tc
    rules = tc.tomllib.loads(open(".merge-tiers.toml").read())
    res = tc.evaluate(tc.changes_for(base_sha, head_sha, rules), rules)
    res.tier, res.reasons

Globs: `*` and `?` never cross `/`; `**` crosses directories (`**/` may match
zero directories, a trailing `/**` matches everything below).
"""

import argparse
import json
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass, field

ORDER = {"A": 0, "B": 1, "C": 2, "D": 3, "block": 4}
RULES_FILE = ".merge-tiers.toml"

# Built-in floors. A repo rules file can raise these, never lower them,
# except that an [exempt] section may waive the BUILTIN_C list.
# Matched case-insensitively. Repo rules cannot lower these: the highest tier wins
# and the built-in D check runs before any repo rule (only a repo "block" rule beats it).
BUILTIN_D = [
    ".github/workflows/**",
    ".githooks/**",
    ".gitleaks*",
    ".merge-tiers.toml",
    "scripts/tier-check.py",
    "scripts/tier_check.py",
    "scripts/test-guard.py",
    "scripts/test_guard.py",
    ".test-guard.toml",
    "**/.env",
    "**/.env.*",
    "**/*.pem",
    "**/*.key",
    "**/*.p12",
    "**/*.pfx",
    "**/*.jks",
    "**/*.keystore",
    "**/*.ppk",
    "**/id_rsa*",
    "**/id_ecdsa*",
    "**/id_ed25519*",
    "**/*secret*",
    "**/*credential*",
]
# Repo-configured sensitive words ([sensitive] words) match whole words of a path
# segment (split on punctuation and camelCase), case-insensitively, never substrings.
DEFAULT_TEST_PATTERNS = [
    "**/test_*.*",
    "**/*_test.*",
    "**/*.test.*",
    "**/*.spec.*",
    "**/*_spec.*",
    "**/tests/**/test*.*",
    "**/conftest.py",
]
AGENT_RULES = [
    "AGENTS.md",
    "**/AGENTS.md",
    "CLAUDE.md",
    "GEMINI.md",
    ".agents/**",
    "skills/**",
    ".cursor/**",
    ".codex/**",
]
BUILTIN_C = AGENT_RULES + [
    "pyproject.toml",
    "uv.lock",
    "requirements*.txt",
    "**/package.json",
    "**/package-lock.json",
    "lake-manifest.json",
    "lean-toolchain",
]
DEFAULT_LIMITS = {
    "a_max_lines": 400,
    "b_max_lines": 200,
    "b_max_files": 8,
    "d_min_lines": 1001,
    "d_min_modules": 4,
    "window_lines": 400,
}


_GLOB_CACHE: dict = {}


def glob_regex(pattern: str, ci: bool = False):
    rx = _GLOB_CACHE.get((pattern, ci))
    if rx is not None:
        return rx
    out, i, n = [], 0, len(pattern)
    while i < n:
        c = pattern[i]
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("/**", i) and i + 3 == n:
            out.append("/.*")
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
        elif c == "[":
            j = pattern.find("]", i + 1)
            if j == -1:
                out.append(re.escape(c))
                i += 1
            else:
                body = pattern[i + 1 : j]
                if body.startswith("!"):
                    body = "^" + body[1:]
                out.append(f"[{body}]")
                i = j + 1
        else:
            out.append(re.escape(c))
            i += 1
    rx = re.compile("".join(out) + r"\Z", re.IGNORECASE if ci else 0)
    _GLOB_CACHE[(pattern, ci)] = rx
    return rx


def glob_match(path: str, pattern: str, ci: bool = False) -> bool:
    """`*`/`?` stay inside one path segment; `**` crosses directories (`**/` = zero or more)."""
    return glob_regex(pattern, ci).match(path) is not None


def path_words(path: str) -> set:
    words = set()
    for seg in path.split("/"):
        for part in re.split(r"[^A-Za-z0-9]+", seg):
            words.update(w.lower() for w in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z0-9]+", part))
    return words


def sensitive_hit(path: str, rules: dict):
    """Returns the matched word/segment, or None. Path-segment / whole-word only."""
    sens = rules.get("sensitive", {})
    if any_match(path, sens.get("exclude", [])):
        return None
    hit = path_words(path) & {w.lower() for w in sens.get("words", [])}
    if hit:
        return sorted(hit)[0]
    seg_hit = {s.lower() for s in path.split("/")} & {s.lower() for s in sens.get("segments", [])}
    return sorted(seg_hit)[0] if seg_hit else None


def any_match(path: str, patterns, ci: bool = False) -> bool:
    return any(glob_match(path, p, ci) for p in patterns)


def gitb(*args: str) -> bytes:
    r = subprocess.run(["git", "--literal-pathspecs", *args], capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"git {args[0]} failed: {r.stderr.decode('utf-8', 'replace').strip()[:300]}")
    return r.stdout


def git(*args: str) -> str:
    return gitb(*args).decode("utf-8", "replace")


def fsdecode(b: bytes) -> str:
    """Path bytes -> str that round-trips back to the same bytes for git."""
    return b.decode("utf-8", "surrogateescape")


def shown(path: str) -> str:
    """Printable form of a path (non-UTF-8 bytes shown as escapes)."""
    return path.encode("utf-8", "surrogateescape").decode("utf-8", "backslashreplace")


@dataclass
class FileChange:
    status: str  # A, M, D, R
    old: str | None
    new: str | None
    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    old_text: str | None = None  # full file text at base (only loaded when [[blocks]] need it)
    new_text: str | None = None
    added_ln: list[int] = field(default_factory=list)  # new-file line numbers of `added`
    removed_ln: list[int] = field(default_factory=list)  # old-file line numbers of `removed`
    n_added: int | None = None  # from --numstat (authoritative when set)
    n_removed: int | None = None
    binary: bool = False  # binary, symlink or submodule: content not countable
    mode_change: bool = False

    @property
    def paths(self):
        return list(dict.fromkeys(p for p in (self.old, self.new) if p))

    @property
    def lines(self):
        if self.n_added is not None:
            return self.n_added + (self.n_removed or 0)
        return len(self.added) + len(self.removed)

    def added_at(self, i: int) -> int:
        return self.added_ln[i] if i < len(self.added_ln) else i + 1

    def removed_at(self, i: int) -> int:
        return self.removed_ln[i] if i < len(self.removed_ln) else i + 1


@dataclass
class Result:
    tier: str = "A"
    reasons: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def raise_to(self, tier: str, reason: str):
        self.reasons.append(f"{tier}: {reason}")
        if ORDER[tier] > ORDER[self.tier]:
            self.tier = tier


def load_rules(base: str, rules_path: str) -> tuple[dict, bool]:
    """Rules come from the base commit only; the PR head is never read for rules.
    Returns (rules, bootstrap). No rules on the base = bootstrap (tier D)."""
    try:
        text = git("show", f"{base}:{rules_path}")
    except RuntimeError:
        return {}, True
    return tomllib.loads(text), False


def parse_name_status_z(out: str) -> list:
    """Parse `git diff --name-status -z -M` output (kept for callers and tests)."""
    toks = out.split("\0")
    res, k = [], 0
    while k < len(toks) and toks[k]:
        st = toks[k][0]
        k += 1
        if st in ("R", "C"):
            old, new = toks[k], toks[k + 1]
            k += 2
            res.append(FileChange("R", old, new) if st == "R" else FileChange("A", None, new))
        elif st == "D":
            res.append(FileChange("D", toks[k], None))
            k += 1
        elif st == "A":
            res.append(FileChange("A", None, toks[k]))
            k += 1
        else:  # M, T, U
            res.append(FileChange("M", toks[k], toks[k]))
            k += 1
    return res


OPAQUE_MODES = {"120000", "160000"}  # symlink, submodule


def parse_raw_numstat(raw: bytes, numstat: bytes) -> list:
    """Parse `git diff --raw -z -M` and `git diff --numstat -z -M` (same order)."""
    changes = []
    toks = raw.split(b"\0")
    k = 0
    while k < len(toks) and toks[k].startswith(b":"):
        meta = toks[k][1:].decode().split()
        old_mode, new_mode, st = meta[0], meta[1], meta[4][0]
        k += 1
        if st in ("R", "C"):
            old, new = fsdecode(toks[k]), fsdecode(toks[k + 1])
            k += 2
            fc = FileChange("R", old, new) if st == "R" else FileChange("A", None, new)
        else:
            path = fsdecode(toks[k])
            k += 1
            fc = {"A": FileChange("A", None, path), "D": FileChange("D", path, None)}.get(
                st, FileChange("M", path, path)
            )
        modes = {old_mode, new_mode} - {"000000"}
        fc.mode_change = st in ("M", "R", "T") and old_mode != new_mode and "000000" not in (old_mode, new_mode)
        fc.binary = bool(modes & OPAQUE_MODES) or st == "T"
        changes.append(fc)
    toks = numstat.split(b"\0")
    k, i = 0, 0
    while k < len(toks) and toks[k] and i < len(changes):
        added, removed, rest = toks[k].split(b"\t", 2)
        k += 3 if rest == b"" else 1  # rename: path fields follow as two tokens
        fc = changes[i]
        i += 1
        if added == b"-" or removed == b"-":
            fc.binary = True
            fc.n_added = fc.n_removed = 0
        else:
            fc.n_added, fc.n_removed = int(added), int(removed)
    return changes


HUNK_RX = re.compile(rb"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")


def parse_patch(patch: bytes, fc) -> None:
    """Fill added/removed lines (decoded with errors='replace') and their line numbers.
    Header lines before the first hunk are skipped, so file names never leak in."""
    old_ln = new_ln = 0
    in_hunk = False
    for line in patch.split(b"\n"):
        m = HUNK_RX.match(line)
        if m:
            old_ln, new_ln = int(m.group(1)), int(m.group(2))
            in_hunk = True
        elif not in_hunk:
            continue
        elif line.startswith(b"diff --git "):
            in_hunk = False
        elif line.startswith(b"+"):
            fc.added.append(line[1:].decode("utf-8", "replace"))
            fc.added_ln.append(new_ln)
            new_ln += 1
        elif line.startswith(b"-"):
            fc.removed.append(line[1:].decode("utf-8", "replace"))
            fc.removed_ln.append(old_ln)
            old_ln += 1


DIFF_OPTS = ("-c", "core.quotepath=off", "diff", "--no-ext-diff", "--no-textconv", "--no-color", "-M")


def collect_changes(base: str, head: str, load_texts=None) -> list:
    """Byte-safe, rename-aware diff of merge-base(base, head)..head.
    Counts come from --numstat; line content (for content rules) from a per-file
    patch. load_texts: optional predicate(path) -> bool for full file texts."""
    mb = git("merge-base", base, head).strip()
    raw = gitb(*DIFF_OPTS, "--raw", "-z", mb, head)
    numstat = gitb(*DIFF_OPTS, "--numstat", "-z", mb, head)
    changes = parse_raw_numstat(raw, numstat)
    for c in changes:
        if not c.binary and c.lines:
            parse_patch(gitb(*DIFF_OPTS, "--unified=0", mb, head, "--", *c.paths), c)
        if load_texts and not c.binary and any(load_texts(p) for p in c.paths):
            if c.old:
                c.old_text = gitb("show", f"{mb}:{c.old}").decode("utf-8", "replace")
            if c.new:
                c.new_text = gitb("show", f"{head}:{c.new}").decode("utf-8", "replace")
    return changes


def changes_from_api(files: list) -> list:
    """Build changes from the GitHub PR files API (status, filename, previous_filename, patch)."""
    res = []
    for f in files:
        st = f.get("status")
        if st == "renamed":
            fc = FileChange("R", f["previous_filename"], f["filename"])
        elif st == "removed":
            fc = FileChange("D", f["filename"], None)
        elif st in ("added", "copied"):
            fc = FileChange("A", None, f["filename"])
        else:
            fc = FileChange("M", f["filename"], f["filename"])
        for line in (f.get("patch") or "").splitlines():
            if line.startswith("+") and not line.startswith("+++"):
                fc.added.append(line[1:])
            elif line.startswith("-") and not line.startswith("---"):
                fc.removed.append(line[1:])
        res.append(fc)
    return res


def changes_for(base: str, head: str, rules: dict) -> list:
    """collect_changes, loading full file texts only where [[blocks]] rules need them."""
    blocks = rules.get("blocks", [])
    need = (lambda p: any(any_match(p, b.get("files", ["**"])) for b in blocks)) if blocks else None
    return collect_changes(base, head, load_texts=need)


FENCE_RX = re.compile(r"^(`{3,}|:{3,})")
COLON_OPEN_RX = re.compile(r"^(:{3,})\{")
COLON_CLOSE_RX = re.compile(r"^(:{3,})\s*$")
TICK_CLOSE_RX = re.compile(r"^(`{3,})\s*$")


def fence_end(lines: list, i: int) -> int:
    """Index of the line closing the fence opened at lines[i] (last line if unclosed).
    Backticks: closes on a bare run of at least as many backticks (inner shorter
    fences are content). Colons: nested `:::{x}` openers are counted; a bare run of
    N colons closes the innermost open fence of N colons."""
    marker = FENCE_RX.match(lines[i]).group(1)
    if marker[0] == "`":
        for j in range(i + 1, len(lines)):
            m = TICK_CLOSE_RX.match(lines[j].rstrip())
            if m and len(m.group(1)) >= len(marker):
                return j
        return len(lines) - 1
    stack = [len(marker)]
    for j in range(i + 1, len(lines)):
        text = lines[j].rstrip()
        opened = COLON_OPEN_RX.match(text)
        closed = COLON_CLOSE_RX.match(text)
        if opened:
            stack.append(len(opened.group(1)))
        elif closed and len(closed.group(1)) in stack:
            n = len(closed.group(1))
            while stack and stack.pop() != n:
                pass
            if not stack:
                return j
    return len(lines) - 1


def extract_blocks(text: str, rule: dict) -> list:
    """Blocks from a start line up to (not including) the end line.
    fence = true: the block is the whole fenced directive, nested fences included.
    With require_end_regex, a block counts only if the line that ended it matches."""
    if not text:
        return []
    start = re.compile(rule["start_regex"])
    end = re.compile(rule["end_regex"]) if rule.get("end_regex") else None
    req = re.compile(rule["require_end_regex"]) if rule.get("require_end_regex") else None
    lines = text.splitlines()
    blocks, i = [], 0
    while i < len(lines):
        if not start.search(lines[i]):
            i += 1
            continue
        if rule.get("fence") and FENCE_RX.match(lines[i]):
            j = fence_end(lines, i)
            body = "\n".join(line.rstrip() for line in lines[i : j + 1]).strip()
            blocks.append((lines[i].strip(), body, i + 1))
            i = j + 1
            continue
        j = i + 1
        while j < len(lines) and not (end and end.search(lines[j])):
            j += 1
        terminator = lines[j] if j < len(lines) else None
        if req is None or (terminator is not None and req.search(terminator)):
            body = "\n".join(line.rstrip() for line in lines[i:j]).strip()
            blocks.append((lines[i].strip(), body, i + 1))
        i = j if j > i else i + 1
    return blocks


def block_change(fc, rule: dict):
    """Short description (line numbers only, never file content) if the rule fires."""
    old = extract_blocks(fc.old_text or "", rule)
    new = extract_blocks(fc.new_text or "", rule)
    if rule.get("on", "any") == "new":
        old_heads = [h for h, _, _ in old]
        for h, _, ln in new:
            if h in old_heads:
                old_heads.remove(h)
            else:
                return f"new block at line {ln}"
        return None
    old_bodies = [(b, ln) for _, b, ln in old]
    for _, b, ln in new:
        match = next((x for x in old_bodies if x[0] == b), None)
        if match:
            old_bodies.remove(match)
        else:
            return f"block changed or added at line {ln}"
    if old_bodies:
        return f"block removed or changed (base line {old_bodies[0][1]})"
    return None


STATUS_NAMES = {"A": "added", "M": "modified", "D": "deleted", "R": "renamed"}
TEXT_SUFFIXES = (".md", ".mdc", ".rst", ".txt")


def path_info(path: str, rules: dict, exempt_all: bool, status: str | None = None) -> dict:
    """Tier facts for one path. status: added | modified | deleted | renamed (None = any).
    Path rules with a `status` list apply only to files with that status."""
    for entry in rules.get("paths", []):
        if entry.get("tier") == "block" and any_match(path, entry.get("globs", [])):
            return {"tier": "block", "kind": "check", "why": f"path rule {entry.get('id')}", "builtin_d": True}
    if any_match(path, BUILTIN_D, ci=True):
        return {"tier": "D", "kind": "check", "why": "built-in D (checks, secrets, tier rules)", "builtin_d": True}
    word = sensitive_hit(path, rules)
    if word:
        return {"tier": "D", "kind": "check", "why": f"sensitive path word '{word}'", "builtin_d": True}
    exempt = rules.get("exempt", {})
    if exempt_all:
        if any_match(path, exempt.get("except_d", [])):
            return {"tier": "D", "kind": "check", "why": "exempt repo: listed as D", "builtin_d": True}
        return {"tier": "A", "kind": "text", "why": "exempt repo: all content A", "builtin_d": False}
    tier, why = None, None
    kinds, d_entries = [], []
    for entry in rules.get("paths", []):
        if not any_match(path, entry.get("globs", [entry.get("glob", "")])):
            continue
        if any_match(path, entry.get("exclude", [])):
            continue
        if status is not None and "status" in entry and status not in entry["status"]:
            continue
        t = entry["tier"]
        if t == "D":
            d_entries.append(entry)
        if tier is None or ORDER[t] > ORDER[tier]:
            tier, why = t, f"path rule {entry.get('id', entry.get('glob'))}"
        if entry.get("kind"):
            kinds.append(entry["kind"])
    kind = next((k for k in ("check", "test") if k in kinds), kinds[0] if kinds else None)
    builtin_c = any_match(path, BUILTIN_C)
    if builtin_c and (tier is None or ORDER[tier] < ORDER["C"]):
        tier, why = "C", "built-in C (agent rules, dependencies)"
    if kind is None and path.lower().endswith(TEXT_SUFFIXES):
        kind = "text"  # prose files: never counted as code lines or modules
    if tier is None:
        tier, why = rules.get("default_tier", "C"), "not listed: default tier"
    return {
        "tier": tier,
        "kind": kind or rules.get("default_kind", "code"),
        "why": why,
        "builtin_d": False,
        "builtin_c": builtin_c,
        "d_comment_ok": bool(d_entries) and all(e.get("comment_only_ok") for e in d_entries),
    }


def path_floor(path: str, rules: dict, exempt_all: bool, status: str | None = None) -> tuple[str, str, str]:
    """Returns (tier, kind, why) for one path."""
    info = path_info(path, rules, exempt_all, status)
    return info["tier"], info["kind"], info["why"]


COMMENT_PREFIXES = {
    ("py", "sh", "bash", "yml", "yaml", "toml", "r", "rb", "cfg", "ini", "mk", "makefile"): ("#",),
    (
        "js",
        "jsx",
        "ts",
        "tsx",
        "mjs",
        "cjs",
        "java",
        "c",
        "h",
        "cc",
        "cpp",
        "hpp",
        "go",
        "rs",
        "swift",
        "kt",
        "scala",
        "cs",
        "css",
        "scss",
        "less",
    ): ("//", "/*", "*/", "*"),
    ("lean", "sql", "hs", "lua"): ("--", "/-", "-/"),
}
# Comment lines that change tool behaviour never count as comment-only.
DIRECTIVE_RX = re.compile(
    r"#!|coding[:=]|type:\s*ignore|noqa|pragma|fmt:\s*(off|on|skip)|pylint:|mypy:|pyright:|ruff:|isort:"
    r"|eslint|prettier-ignore|@ts-|istanbul|c8 ignore|nolint|@flow|@jsx|webpack|vite-ignore|sourceMappingURL"
    r"|spdx|license|copyright|set_option|#\[|@\[",
    re.IGNORECASE,
)


def comment_prefixes(path: str, conf: dict):
    name = path.rsplit("/", 1)[-1].lower()
    ext = name.rsplit(".", 1)[-1] if "." in name else name
    custom = conf.get("prefixes", {})
    if ext in custom:
        return tuple(custom[ext])
    for exts, prefixes in COMMENT_PREFIXES.items():
        if ext in exts:
            return prefixes
    return ()


def is_comment_only(fc, conf: dict) -> bool:
    """True if a modified file's changed lines are all comments or blank."""
    if fc.status != "M" or not (fc.added or fc.removed):
        return False
    prefixes = comment_prefixes(fc.new, conf)
    if not prefixes:
        return False
    for line in fc.added + fc.removed:
        text = line.strip()
        if not text:
            continue
        if not text.startswith(prefixes) or DIRECTIVE_RX.search(text):
            return False
    return True


def module_of(path: str, rules: dict) -> str:
    for pat in rules.get("modules", {}).get("patterns", []):
        parts, pparts = path.split("/"), pat.split("/")
        if len(parts) >= len(pparts) and all(glob_match(a, b) for a, b in zip(parts, pparts, strict=False)):
            return "/".join(parts[: len(pparts)])
    return path.split("/")[0] if "/" in path else "(root)"


def comment_downgrade(fc, infos, rules: dict, res) -> bool:
    """[comment_only] (plan §1.1): a modified code file whose changed lines are all
    comments/blank counts as C at most (never A/B), and its lines are not code lines.
    A repo D rule drops to C only with comment_only_ok = true; built-in D (checks,
    secrets, workflows) and kind = "check" never drop."""
    conf = rules.get("comment_only", {})
    if not conf.get("enabled") or fc.binary or fc.mode_change or not is_comment_only(fc, conf):
        return False
    for _, info in infos:
        if info["builtin_d"] or info["kind"] == "check" or info["tier"] == "block":
            return False
        if info["tier"] == "D" and not info.get("d_comment_ok"):
            return False
    target = conf.get("tier", "C")
    if ORDER.get(target, 0) < ORDER["C"]:
        target = "C"  # the plan never lets a comment-only change drop below C
    for p, info in infos:
        res.raise_to(target, f"{p}: comment-only change (path tier {info['tier']} waived)")
    return True


def apply_content_rules(fc, rules: dict, res) -> None:
    name = shown(fc.new or fc.old)
    for rule in rules.get("content", []):
        if not any(any_match(p, rule.get("files", ["**"])) for p in fc.paths):
            continue
        where = None  # never the line text: it may hold a secret
        if "added_regex" in rule:
            rx = re.compile(rule["added_regex"])
            i = next((n for n, line in enumerate(fc.added) if rx.search(line)), None)
            if i is not None:
                where = f"line {fc.added_at(i)}"
        if where is None and "removed_regex" in rule:
            rx = re.compile(rule["removed_regex"])
            i = next((n for n, line in enumerate(fc.removed) if rx.search(line)), None)
            if i is not None:
                where = f"base line {fc.removed_at(i)}"
        if where is not None:
            res.raise_to(rule["tier"], f"{name}: content rule {rule['id']} at {where}")
    for rule in rules.get("blocks", []):
        if not any(any_match(p, rule.get("files", ["**"])) for p in fc.paths):
            continue
        tier = rule.get("tier", "C")
        if fc.old_text is None and fc.new_text is None:
            res.raise_to(tier, f"{name}: block rule {rule['id']}: file text not loaded")
            continue
        d = block_change(fc, rule)
        if d:
            res.raise_to(tier, f"{name}: block rule {rule['id']}: {d}")


def evaluate(
    changes: list, rules: dict, *, bootstrap=False, title=None, test_guard=None, generated_verified=False
) -> Result:
    res = Result()
    lim = {**DEFAULT_LIMITS, **rules.get("limits", {})}
    exempt_all = bool(rules.get("exempt", {}).get("all", False))
    gen = rules.get("generated", {})
    gen_dirs = gen.get("globs", [])
    if bootstrap:
        res.raise_to("D", f"no {RULES_FILE} on base: bootstrap PR")

    text_lines = code_lines = test_added = test_changed = 0
    code_files, modules = set(), set()
    gen_deleted = 0
    bin_conf = rules.get("binary", {})
    test_patterns = rules.get("tests", {}).get("patterns", DEFAULT_TEST_PATTERNS)
    for fc in changes:
        is_gen = gen_dirs and all(any_match(p, gen_dirs) for p in fc.paths)
        if is_gen and not exempt_all and not any(any_match(p, BUILTIN_D, ci=True) for p in fc.paths):
            if fc.status == "D":
                gen_deleted += 1
            continue
        status = STATUS_NAMES.get(fc.status)
        infos = [(p, path_info(p, rules, exempt_all, status)) for p in fc.paths]
        name = shown(fc.new or fc.old)
        if not exempt_all:
            if fc.binary and not any_match(fc.new or fc.old, bin_conf.get("exclude", [])):
                res.raise_to(bin_conf.get("min_tier", "C"), f"{name}: binary, symlink or submodule change")
            if fc.mode_change:
                res.raise_to("C", f"{name}: file mode changed")
        if not exempt_all and comment_downgrade(fc, infos, rules, res):
            text_lines += fc.lines
            continue
        for p, info in infos:
            if ORDER[info["tier"]] > ORDER["A"]:
                res.raise_to(info["tier"], f"{shown(p)}: {info['why']}")
        kinds = [info["kind"] for _, info in infos]
        kind = "check" if "check" in kinds else kinds[-1]
        if fc.status in ("D", "R") and not exempt_all:
            res.raise_to("C", f"{shown(fc.old)}: tracked file {'deleted' if fc.status == 'D' else 'renamed'}")
        is_test_file = any_match(fc.new or fc.old, test_patterns)
        if kind == "test" and not is_test_file:
            kind = "test-data"  # README, fixture or data under tests/: not a test
        if kind == "text":
            text_lines += fc.lines
        elif kind == "test":
            real = any(line.strip() for line in fc.added)
            if real and (fc.status == "A" or (fc.added and not fc.removed)):
                test_added += 1
            elif fc.status != "A":
                test_changed += 1
                res.raise_to("C", f"{name}: existing test changed (only new tests count for B)")
        else:
            code_lines += fc.lines
            code_files.add(fc.new or fc.old)
            if kind != "test-data" and not any(info.get("builtin_c") for _, info in infos):
                modules.add(module_of(fc.new or fc.old, rules))
        if not exempt_all:
            apply_content_rules(fc, rules, res)

    if gen_dirs and not exempt_all:
        n_gen = sum(1 for fc in changes if fc.paths and all(any_match(p, gen_dirs) for p in fc.paths))
        if n_gen and not generated_verified:
            res.raise_to("C", f"{n_gen} generated files changed without rebuild proof")
        if gen_deleted > gen.get("max_deletions", 50):
            res.raise_to("C", f"{gen_deleted} generated files deleted (> {gen.get('max_deletions', 50)})")

    if not exempt_all:
        if code_lines >= lim["d_min_lines"] or len(modules) >= lim["d_min_modules"]:
            res.raise_to("D", f"{code_lines} code lines across {len(modules)} modules")
        if res.tier in ("A", "B") and text_lines > lim["a_max_lines"]:
            res.raise_to("C", f"{text_lines} text lines > {lim['a_max_lines']}")
        if res.tier in ("A", "B") and (code_lines or test_added):
            if res.tier == "A":
                res.raise_to("B", "code or tests changed")
            if code_lines > lim["b_max_lines"]:
                res.raise_to("C", f"{code_lines} code lines > {lim['b_max_lines']}")
            if len(code_files) > lim["b_max_files"]:
                res.raise_to("C", f"{len(code_files)} code files > {lim['b_max_files']}")
            if len(modules) > 1:
                res.raise_to("C", f"code in {len(modules)} modules: {sorted(modules)}")
            if code_lines and not test_added and not rules.get("tests", {}).get("check_replaces_tests"):
                res.raise_to("C", "code changed without a new test")

    if title is not None and rules.get("release_title", {}).get("conventional"):
        m = re.match(r"^(\w+)(\([^)]*\))?(!)?: \S", title)
        if not m:
            res.raise_to("C", "PR title is not a conventional commit title")
        elif m.group(3) or "BREAKING" in title:
            res.raise_to("C", "breaking-change title")

    if test_guard:
        for f in test_guard.get("findings", []):
            sev = f.get("severity")
            if sev == "block" and not f.get("acked"):
                res.raise_to("block", f"test-guard block {f.get('rule')}")
            elif sev in ("warn", "block"):
                res.raise_to("C", f"test-guard {sev} {f.get('rule')}")

    res.stats = {
        "text_lines": text_lines,
        "code_lines": code_lines,
        "code_files": len(code_files),
        "modules": sorted(modules),
        "new_tests": test_added,
        "changed_tests": test_changed,
        "generated_deleted": gen_deleted,
        "files": len(changes),
        "binary": sum(1 for fc in changes if fc.binary),
    }
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--head", default="HEAD")
    ap.add_argument("--rules", default=RULES_FILE)
    ap.add_argument("--pr-title-file")
    ap.add_argument("--test-guard-json")
    ap.add_argument(
        "--generated-verified",
        action="store_true",
        help="set only by a CI step that rebuilt generated dirs and found them identical",
    )
    ap.add_argument("--json")
    ap.add_argument(
        "--bootstrap",
        action="store_true",
        help="the base commit has no checker yet: rate D without reading any PR file",
    )
    a = ap.parse_args(argv)
    if a.bootstrap:
        out = {"tier": "D", "reasons": ["D: bootstrap: no checker on the base commit"], "stats": {}}
        if a.json:
            with open(a.json, "w") as fh:
                json.dump(out, fh, indent=2)
        sys.stdout.write("tier: D\n")
        return 0
    try:
        rules, bootstrap = load_rules(a.base, a.rules)
        changes = changes_for(a.base, a.head, rules)
    except (RuntimeError, tomllib.TOMLDecodeError) as e:
        sys.stderr.write(f"tier-check: {e}\n")
        return 2
    title = tg = None
    if a.pr_title_file:
        with open(a.pr_title_file) as fh:
            title = fh.read().strip()
    if a.test_guard_json:
        with open(a.test_guard_json) as fh:
            tg = json.load(fh)
    res = evaluate(
        changes, rules, bootstrap=bootstrap, title=title, test_guard=tg, generated_verified=a.generated_verified
    )
    out = {
        "tier": res.tier,
        "reasons": res.reasons,
        "stats": res.stats,
        "base": a.base,
        "head": git("rev-parse", a.head).strip(),
    }
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(out, fh, indent=2)
    sys.stdout.write(f"tier: {res.tier}\n" + "".join(f"  {r}\n" for r in res.reasons))
    return 1 if res.tier == "block" else 0


if __name__ == "__main__":
    sys.exit(main())
