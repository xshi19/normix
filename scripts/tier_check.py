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
    "scripts/tier-check.py",  # legacy name of the checker: kept on purpose so old copies stay D
    "scripts/tier_check.py",
    "scripts/test-guard.py",
    "scripts/test_guard.py",
    ".test-guard.toml",
    "**/.env",
    "**/.env.*",
    "**/.env*",  # .envrc, .env-prod, .envProduction too (round 8)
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
    "**/*secret*/**",
    "**/*credential*/**",
]
# Changes that can swap the judge itself (workflows, the checker, its rules). Always D
# with reason id `gate-self-modify`; gate.py refuses any tier but D (and any auto-merge)
# for such a PR. Matched case-insensitively; checked before every repo rule but "block".
SELF_MODIFY = [
    ".github/workflows/**",
    ".github/actions/**",
    ".merge-tiers.toml",
    "scripts/tier-check.py",  # legacy checker name, kept on purpose
    "scripts/tier_check.py",
]
SELF_MODIFY_ID = "gate-self-modify"
# Built-in sensitive path WORDS (round 8): whole words of a path segment, split on
# punctuation and camelCase, like [sensitive] words, but always D and not excludable.
# api_token.json, accessToken.ts, GITHUB_TOKEN, tokens.json are D; tokenizer.py is not.
BUILTIN_D_WORDS = {"token", "tokens"}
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
# An added line must define a test for a test file to count as a new test.
# Override with [tests] definition_regex. Comment and blank lines never count.
DEFAULT_TEST_DEFINITION = (
    r"^\s*(?:(?:async\s+)?def\s+test\w*\s*\(|class\s+Test\w*"
    r"|(?:it|test|describe)(?:\.(?:each|concurrent|only)[^(]*)?\s*\("
    r"|#\[(?:\w+::)?test\b|func\s+Test\w*\s*\("
    r"|(?:@\[[^\]]*\]\s*)?(?:private\s+|protected\s+)?(?:theorem|lemma|example)\b)"
)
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
    # DOTALL: a newline inside a path must not stop `**` (it would drop a D floor to B)
    flags = re.DOTALL | (re.IGNORECASE if ci else 0)
    rx = re.compile("".join(out) + r"\Z", flags)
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
    opaque: bool = False  # symlink, submodule or type change (never read as text)
    symlink: bool = False  # mode 120000 on either side
    gitlink: bool = False  # mode 160000 (submodule) on either side: always D
    attr_hidden: bool = False  # .gitattributes (binary / -diff) hid a text diff; rediffed with --text
    rescan: bool = False  # rename/copy: scan the whole new-path text, not only the diff
    late_nul: bool = False  # git called it text, but a blob has a NUL byte (past git's 8000-byte check)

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
            fc.rescan = True
        else:
            path = fsdecode(toks[k])
            k += 1
            fc = {"A": FileChange("A", None, path), "D": FileChange("D", path, None)}.get(
                st, FileChange("M", path, path)
            )
        modes = {old_mode, new_mode} - {"000000"}
        fc.mode_change = st in ("M", "R", "T") and old_mode != new_mode and "000000" not in (old_mode, new_mode)
        fc.opaque = bool(modes & OPAQUE_MODES) or st == "T"
        fc.symlink, fc.gitlink = "120000" in modes, "160000" in modes
        fc.binary = fc.opaque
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


# --ignore-submodules=none: a `submodule.<name>.ignore` setting in .gitmodules (or
# diff.ignoreSubmodules) must never hide a gitlink pointer change.
DIFF_OPTS = (
    "-c",
    "core.quotepath=off",
    "diff",
    "--no-ext-diff",
    "--no-textconv",
    "--no-color",
    "-M",
    "--ignore-submodules=none",
)


def blob(rev: str, path: str) -> bytes:
    """Raw blob bytes. Never touches .gitattributes, textconv or filters."""
    return gitb("cat-file", "blob", f"{rev}:{path}")


def is_nul_binary(data: bytes) -> bool:
    return b"\0" in data


def collect_changes(base: str, head: str, load_texts=None, nul_check=None) -> list:
    """Byte-safe, rename-aware diff of merge-base(base, head)..head.
    Counts come from --numstat; line content (for content rules) from a per-file
    patch. load_texts: optional predicate(path) -> bool for full file texts.
    A file git calls binary only because of .gitattributes (`binary`, `-diff`) is
    read as raw blobs: no NUL byte = text, rediffed with --text and scanned as usual.
    Its line counts then come from that patch. Renames and copies always load the full new-path text (and old text) for rescans.
    nul_check: optional predicate(path) -> bool for paths under content rules. Git only
    looks for NUL in the first 8000 bytes; for such paths both blobs are read in full,
    and a NUL anywhere sets `late_nul` and rescans the whole text (the D floor stays)."""
    mb = git("merge-base", base, head).strip()
    raw = gitb(*DIFF_OPTS, "--raw", "-z", mb, head)
    numstat = gitb(*DIFF_OPTS, "--numstat", "-z", mb, head)
    changes = parse_raw_numstat(raw, numstat)
    for c in changes:
        blobs = {}
        if c.binary and not c.opaque:
            if c.old:
                blobs["old"] = blob(mb, c.old)
            if c.new:
                blobs["new"] = blob(head, c.new)
            if not any(is_nul_binary(b) for b in blobs.values()):
                # --numstat obeys `-diff` even with --text, so count from the --text patch
                c.n_added = c.n_removed = None
                c.binary, c.attr_hidden = False, True
        if not c.binary and not c.opaque and nul_check and any(nul_check(p) for p in c.paths):
            if c.old and "old" not in blobs:
                blobs["old"] = blob(mb, c.old)
            if c.new and "new" not in blobs:
                blobs["new"] = blob(head, c.new)
            if any(is_nul_binary(b) for b in blobs.values()):
                c.late_nul = c.rescan = True
        if not c.binary and (c.lines or c.attr_hidden):
            parse_patch(gitb(*DIFF_OPTS, "--text", "--unified=0", mb, head, "--", *c.paths), c)
        want = c.rescan or (load_texts and any(load_texts(p) for p in c.paths))
        if want and not c.binary:
            if c.old:
                c.old_text = (blobs["old"] if "old" in blobs else blob(mb, c.old)).decode("utf-8", "replace")
            if c.new:
                c.new_text = (blobs["new"] if "new" in blobs else blob(head, c.new)).decode("utf-8", "replace")
    return changes


def changes_for(base: str, head: str, rules: dict) -> list:
    """collect_changes, loading full file texts only where [[blocks]] rules need them."""
    blocks = rules.get("blocks", [])
    need = (lambda p: any(any_match(p, b.get("files", ["**"])) for b in blocks)) if blocks else None
    scanned = rules.get("content", []) + blocks + rules.get("option_bounds", [])
    watched = (lambda p: any(rule_covers(r, p) for r in scanned)) if scanned else None
    return collect_changes(base, head, load_texts=need, nul_check=watched)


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
    if any_match(path, SELF_MODIFY, ci=True):
        return {"tier": "D", "kind": "check", "why": SELF_MODIFY_ID, "builtin_d": True, "self_modify": True}
    if any_match(path, BUILTIN_D, ci=True):
        return {"tier": "D", "kind": "check", "why": "built-in D (checks, secrets, tier rules)", "builtin_d": True}
    builtin_word = sorted(path_words(path) & BUILTIN_D_WORDS)
    if builtin_word:
        return {"tier": "D", "kind": "check", "why": f"built-in sensitive word '{builtin_word[0]}'", "builtin_d": True}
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


def adds_test_definition(fc, test_def) -> bool:
    """True if an added, non-blank, non-comment line defines a test."""
    prefixes = comment_prefixes(fc.new or fc.old or "", {})
    for line in fc.added:
        text = line.strip()
        if not text or (prefixes and text.startswith(prefixes)):
            continue
        if test_def.search(line):
            return True
    return False


def module_of(path: str, rules: dict) -> str | None:
    """Module of a code path, or None if it does not count toward the module limit.
    With [modules] patterns: only paths covered by a pattern count; a pattern that
    matches the file itself (e.g. `normix/*` on normix/a.py) collapses to the parent
    directory, so files side by side are one module. Without patterns: top-level
    directory (legacy fallback, root files are "(root)")."""
    patterns = rules.get("modules", {}).get("patterns", [])
    parts = path.split("/")
    for pat in patterns:
        pparts = pat.split("/")
        if len(parts) >= len(pparts) and all(glob_match(a, b) for a, b in zip(parts, pparts, strict=False)):
            depth = len(pparts) if len(parts) > len(pparts) else len(pparts) - 1
            return "/".join(parts[:depth]) or "(root)"
    if patterns:
        return None
    return parts[0] if len(parts) > 1 else "(root)"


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


def rule_covers(rule: dict, path: str | None) -> bool:
    """A content/blocks/option rule applies to path: matches `files` (default all)
    and none of the optional `exclude` globs."""
    return bool(path) and any_match(path, rule.get("files", ["**"])) and not any_match(path, rule.get("exclude", []))


def rule_applies(rule: dict, fc) -> bool:
    return any(rule_covers(rule, p) for p in fc.paths)


def scan_lines(fc, rule: dict) -> tuple[list, list]:
    """(added, removed) as lists of (line number, text) for one content rule.
    A rename or copy is rescanned in full: every line of the new-path text counts as
    added when the new path is covered by the rule, and every line of the old text
    counts as removed when only the old path is (content leaving a watched path)."""
    added = [(fc.added_at(i), t) for i, t in enumerate(fc.added)]
    removed = [(fc.removed_at(i), t) for i, t in enumerate(fc.removed)]
    if fc.rescan:
        new_in = rule_covers(rule, fc.new)
        old_in = rule_covers(rule, fc.old)
        if new_in and fc.new_text is not None:
            added = list(enumerate(fc.new_text.splitlines(), 1))
        if old_in and not new_in and fc.old_text is not None:
            removed = list(enumerate(fc.old_text.splitlines(), 1))
    return added, removed


def apply_option_bounds(fc, rule: dict, res, name: str) -> None:
    """[[option_bounds]]: numeric options where only loosening is risky, e.g. Lean
    `set_option maxHeartbeats N`. Lowering never escalates. Removing a value falls
    back to the default: that escalates only when the removed value was at or below
    the default (or there is no default); removing a raised value is tightening.
    regex needs groups `key` and `value`; `trigger_regex` lines that do not parse
    escalate (fail closed); `defaults` gives the value an added or removed option is
    compared to; `unlimited` values (default ["0"]) count as infinitely high."""
    rx = re.compile(rule["regex"])
    trig = re.compile(rule["trigger_regex"]) if rule.get("trigger_regex") else None
    unlimited = set(rule.get("unlimited", ["0"]))
    defaults = rule.get("defaults", {})
    tier = rule.get("tier", "C")
    added, removed = scan_lines(fc, rule)
    if fc.rescan and fc.old_text is not None and rule_covers(rule, fc.old):
        removed = list(enumerate(fc.old_text.splitlines(), 1))  # compare whole old file with whole new file

    def collect(lines):
        vals, bad = {}, None
        for ln, text in lines:
            m = rx.search(text)
            if m:
                v = m.group("value")
                vals.setdefault(m.group("key"), []).append((float("inf") if v in unlimited else int(v), ln))
            elif trig and trig.search(text) and bad is None:
                bad = ln
        return vals, bad

    new, bad_new = collect(added)
    old, bad_old = collect(removed)
    if bad_new is not None:
        res.raise_to(tier, f"{name}: option rule {rule['id']}: unparsed option at line {bad_new}")
        return
    if bad_old is not None:
        res.raise_to(tier, f"{name}: option rule {rule['id']}: unparsed option removed (base line {bad_old})")
        return
    for key in sorted(set(new) | set(old)):
        a = sorted(new.get(key, []))
        r = sorted(old.get(key, []))
        default = defaults.get(key, None)
        # pair the kept values with the smallest old ones, so the dropped ones are the largest
        for v, ln in r[len(a) :]:
            if default is None or v <= default:
                res.raise_to(tier, f"{name}: option rule {rule['id']}: {key} removed (base line {ln})")
                return
        r = r[: len(a)]
        base_vals = [v for v, _ in r] + [default] * (len(a) - len(r))
        for (v, ln), b in zip(a, base_vals, strict=True):
            if b is None or v > b:
                res.raise_to(tier, f"{name}: option rule {rule['id']}: {key} raised at line {ln}")
                return


def apply_content_rules(fc, rules: dict, res) -> None:
    name = shown(fc.new or fc.old)
    scanned = rules.get("content", []) + rules.get("blocks", []) + rules.get("option_bounds", [])
    if fc.binary and not fc.opaque:
        # truly binary (NUL bytes) under a rule that names its files: unscannable, so D
        hit = next((r for r in scanned if r.get("files") and rule_applies(r, fc)), None)
        if hit is not None:
            res.raise_to("D", f"{name}: binary content (NUL bytes) under rule {hit['id']} cannot be scanned")
        return
    if fc.late_nul:
        # git read it as text, so it is scanned below, but NUL bytes still mean D
        hit = next((r for r in scanned if r.get("files") and rule_applies(r, fc)), None)
        if hit is not None:
            res.raise_to("D", f"{name}: NUL bytes past git's binary check under rule {hit['id']}")
    for rule in rules.get("content", []):
        if not rule_applies(rule, fc):
            continue
        where = None  # never the line text: it may hold a secret
        added, removed = scan_lines(fc, rule)
        if "added_regex" in rule:
            rx = re.compile(rule["added_regex"])
            where = next((f"line {ln}" for ln, line in added if rx.search(line)), None)
        if where is None and "removed_regex" in rule:
            rx = re.compile(rule["removed_regex"])
            where = next((f"base line {ln}" for ln, line in removed if rx.search(line)), None)
        if where is not None:
            res.raise_to(rule["tier"], f"{name}: content rule {rule['id']} at {where}")
    for rule in rules.get("option_bounds", []):
        if rule_applies(rule, fc):
            apply_option_bounds(fc, rule, res, name)
    for rule in rules.get("blocks", []):
        if not rule_applies(rule, fc):
            continue
        tier = rule.get("tier", "C")
        if fc.old_text is None and fc.new_text is None:
            res.raise_to(tier, f"{name}: block rule {rule['id']}: file text not loaded")
            continue
        d = block_change(fc, rule)
        if d:
            res.raise_to(tier, f"{name}: block rule {rule['id']}: {d}")


def apply_block_content_rules(fc, rules: dict, res) -> None:
    """Content rules on a generated file: only D and block outcomes are kept."""
    scratch = Result()
    high = ("D", "block")
    strict = {
        "content": [r for r in rules.get("content", []) if r.get("tier") in high],
        "blocks": [r for r in rules.get("blocks", []) if r.get("tier") in high],
        "option_bounds": [r for r in rules.get("option_bounds", []) if r.get("tier") in high],
    }
    apply_content_rules(fc, strict, scratch)
    for r in scratch.reasons:
        tier, _, why = r.partition(": ")
        if tier in high:
            res.raise_to(tier, why + " (generated file)")


def evaluate(
    changes: list, rules: dict, *, bootstrap=False, title=None, test_guard=None, generated_verified=False
) -> Result:
    res = Result()
    lim = {**DEFAULT_LIMITS, **rules.get("limits", {})}
    exempt_all = bool(rules.get("exempt", {}).get("all", False))
    gen = rules.get("generated", {})
    gen_dirs = gen.get("globs", [])
    gen_excl = gen.get("exclude", [])

    def generated(fc) -> bool:
        return bool(gen_dirs) and all(any_match(p, gen_dirs) and not any_match(p, gen_excl) for p in fc.paths)

    if bootstrap:
        res.raise_to("D", f"no {RULES_FILE} on base: bootstrap PR")

    text_lines = code_lines = test_added = test_changed = 0
    code_files, modules = set(), set()
    gen_deleted = 0
    bin_conf = rules.get("binary", {})
    test_patterns = rules.get("tests", {}).get("patterns", DEFAULT_TEST_PATTERNS)
    test_def = re.compile(rules.get("tests", {}).get("definition_regex", DEFAULT_TEST_DEFINITION))
    for fc in changes:
        is_gen = generated(fc)
        if is_gen and not exempt_all:
            gen_infos = [(p, path_info(p, rules, exempt_all, STATUS_NAMES.get(fc.status))) for p in fc.paths]
            if not fc.opaque and not any(i["builtin_d"] or i["tier"] in ("D", "block") for _, i in gen_infos):
                # generated: free when rebuilt and verified, but never past a D or block floor
                if fc.status == "D":
                    gen_deleted += 1
                apply_block_content_rules(fc, rules, res)
                continue
        status = STATUS_NAMES.get(fc.status)
        infos = [(p, path_info(p, rules, exempt_all, status)) for p in fc.paths]
        name = shown(fc.new or fc.old)
        if not exempt_all:
            if fc.gitlink and not any(any_match(x, bin_conf.get("submodules", [])) for x in fc.paths):
                res.raise_to("D", f"{name}: submodule (gitlink) change")  # [binary] submodules lists known ones
            elif fc.symlink and any(
                r.get("files") and rule_applies(r, fc)
                for r in rules.get("content", []) + rules.get("blocks", []) + rules.get("option_bounds", [])
            ):
                res.raise_to("D", f"{name}: symlink under a content rule (target is not scanned)")
            if fc.binary and not any_match(fc.new or fc.old, bin_conf.get("exclude", [])):
                res.raise_to(bin_conf.get("min_tier", "C"), f"{name}: binary, symlink or submodule change")
            if fc.mode_change:
                res.raise_to("C", f"{name}: file mode changed")
            if fc.attr_hidden:
                res.raise_to("C", f"{name}: diff hidden by .gitattributes (content read from blobs)")
        if not exempt_all and comment_downgrade(fc, infos, rules, res):
            text_lines += fc.lines
            apply_content_rules(fc, rules, res)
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
            real = adds_test_definition(fc, test_def)
            if real and (fc.status == "A" or (fc.added and not fc.removed)):
                test_added += 1
            elif fc.status != "A":
                test_changed += 1
                res.raise_to("C", f"{name}: existing test changed (only new tests count for B)")
        else:
            code_lines += fc.lines
            code_files.add(fc.new or fc.old)
            if kind != "test-data":
                # both sides of a rename count; built-in C floor files count too
                for p in fc.paths:
                    mod = module_of(p, rules)
                    if mod is not None:
                        modules.add(mod)
        if not exempt_all:
            apply_content_rules(fc, rules, res)

    if gen_dirs and not exempt_all:
        n_gen = sum(1 for fc in changes if fc.paths and generated(fc))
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
