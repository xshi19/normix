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
        [--time-budget SECONDS] [--json OUT]

Exit codes: 0 tier computed (any of A-D), 1 block. Every error (bad arguments, git
failure, unreadable rules, guard or report) is block with exit 1 and a valid JSON file.
The JSON `tier` and the exit code always agree: exit 1 if and only if tier is block.

test-guard: when the BASE commit has scripts/test-guard.py (or test_guard.py), that
base copy is run against the head with the base's .test-guard.toml (acknowledgements
come from env PR_BODY); an unacknowledged block finding is block, a warning or an
acknowledged block is C, and a guard that fails or writes an unknown report is block.
--test-guard-json reads a ready report instead (tests and replay).

Time budget: the whole computation runs under --time-budget seconds (default 480);
running out (for example a slow regex in a repo rule) is block, never a lower tier.
Keep repo regexes bounded: anchor them, avoid nested or overlapping repeats such as
`(a+)+` or `.*x.*y` on long lines.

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
import ast
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import textwrap
import tomllib
from pathlib import Path
from dataclasses import dataclass, field

ORDER = {"A": 0, "B": 1, "C": 2, "D": 3, "block": 4}
RULES_FILE = ".merge-tiers.toml"

# Engine safety floor (round 11). Risk policy (secret file names, sensitive words, agent
# rules, dependencies, hooks, test-skip markers) is NOT built in: it lives in the rules
# file as suggested defaults (templates/merge-tiers.toml) that each repo keeps, changes
# or deletes. The engine keeps only what every repo needs:
#   - gate-self-modify: anything that is or feeds the judge is always D;
#   - errors, unreadable input and unscannable files fail closed (block, or D).
# Changes that can swap the judge itself (workflows, the checker, its rules, the
# test-guard it runs). Always D with reason id `gate-self-modify`; gate.py refuses any
# tier but D (and any auto-merge) for such a PR. Matched case-insensitively; checked
# before every repo rule but "block".
SELF_MODIFY = [
    ".github/workflows/**",
    ".github/actions/**",
    ".merge-tiers.toml",
    "scripts/tier-check.py",  # legacy checker name, kept on purpose
    "scripts/tier_check.py",
    "scripts/test-guard.py",  # run by the checker since round 10
    "scripts/test_guard.py",
    ".test-guard.toml",
]
SELF_MODIFY_ID = "gate-self-modify"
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
                out.append(f"(?!/)[{body}]")  # like `*` and `?`, a class never matches `/`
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


def segment_words(seg: str) -> list:
    """Words of one path segment in order: split on punctuation and camelCase, lowercased."""
    out = []
    for part in re.split(r"[^A-Za-z0-9]+", seg):
        out.extend(w.lower() for w in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z0-9]+", part))
    return out


def path_words(path: str) -> set:
    return {w for seg in path.split("/") for w in segment_words(seg)}


def sensitive_hit(path: str, rules: dict):
    """Returns the matched word/segment, or None. Path-segment / whole-word only."""
    sens = rules.get("sensitive", {})
    if any_match(path, sens.get("exclude", [])):
        return None
    words = [w.lower() for w in sens.get("words", [])]
    hit = path_words(path) & {w for w in words if " " not in w}
    if hit:
        return sorted(hit)[0]
    # "service account": adjacent words inside one segment (service-account.json,
    # gcpServiceAccount.json), never across directories
    for phrase in (w.split() for w in words if " " in w):
        for seg in path.split("/"):
            sw = segment_words(seg)
            if any(sw[k : k + len(phrase)] == phrase for k in range(len(sw) - len(phrase) + 1)):
                return " ".join(phrase)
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
    """git output as text. Strict UTF-8: output that does not decode is an error, never
    silently replaced (used for SHAs, sizes and the rules file)."""
    out = gitb(*args)
    try:
        return out.decode("utf-8")
    except UnicodeDecodeError as e:
        raise RuntimeError(f"git {args[0]}: output is not UTF-8") from e


def base_file(rev: str, path: str) -> bytes | None:
    """Bytes of a regular file at rev, or None only when git proves the path is absent
    there (`ls-tree` succeeds and lists nothing). A git failure, or a symlink, submodule
    or directory at that path, raises: the caller fails closed (block), never 'absent'."""
    out = gitb("ls-tree", "-z", "--full-tree", rev, "--", path)
    if not out:
        return None
    entries = [e for e in out.split(b"\0") if e]
    meta, _, name = entries[0].partition(b"\t")
    mode, kind, sha = meta.split()
    if len(entries) != 1 or name != os.fsencode(path) or kind != b"blob" or mode not in (b"100644", b"100755"):
        raise RuntimeError(f"{path} at {rev[:12]} is not a regular file")
    return gitb("cat-file", "blob", sha.decode("ascii"))


def fsdecode(b: bytes) -> str:
    """Path bytes -> str that round-trips back to the same bytes for git."""
    return b.decode("utf-8", "surrogateescape")


def shown(path: str) -> str:
    """Printable form of a path: non-UTF-8 bytes and control or line-break characters are
    shown as escapes, so a file name cannot add lines to the log or the summary."""
    text = path.encode("utf-8", "surrogateescape").decode("utf-8", "backslashreplace")
    return "".join(c if c.isprintable() else c.encode("unicode_escape").decode("ascii") for c in text)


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
    oversize: bool = False  # a blob is larger than MAX_SCAN_BYTES: not read: D, block under a block rule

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
    Returns (rules, bootstrap). No rules on the base (proven absent) = bootstrap (tier D).
    A git error, a non-UTF-8 or invalid TOML file, or a rules file that fails
    validate_rules raises (the caller makes it block)."""
    data = base_file(base, rules_path)
    if data is None:
        return {}, True
    try:
        rules = tomllib.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        raise RuntimeError(f"{rules_path} on the base cannot be read: {e}") from e
    validate_rules(rules)
    return rules, False


def validate_rules(rules: dict) -> None:
    """Shape checks for the fields the checker relies on. A wrong type would otherwise be
    read leniently (a string `files` iterated as characters, an unknown tier crashing
    mid-way). Missing keys are fine: they take their documented defaults."""

    def flag(where, table, key):
        if key in table and not isinstance(table[key], bool):
            raise RuntimeError(f"rules: {where} must be true or false (a TOML boolean, not {table[key]!r})")

    def strs(where, v):
        if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
            raise RuntimeError(f"rules: {where} must be a list of strings")

    def tier(where, v, allowed=ORDER):
        if v not in allowed:
            raise RuntimeError(f"rules: {where} has unknown tier {v!r}")

    if "default_tier" in rules:
        tier("default_tier", rules["default_tier"])
    for i, e in enumerate(rules.get("paths", [])):
        if not isinstance(e, dict):
            raise RuntimeError(f"rules: paths[{i}] must be a table")
        for k in ("globs", "exclude", "status"):
            if k in e:
                strs(f"paths[{i}].{k}", e[k])
        tier(f"paths[{i}].tier", e.get("tier"))
        flag(f"paths[{i}].ignore_case", e, "ignore_case")
    # Every on/off setting must be a real TOML boolean: the string "false" is truthy in Python
    # and would switch the setting ON (exempt.all = "false" would turn D into A).
    for sect, key in (("exempt", "all"), ("tests", "check_replaces_tests"), ("release_title", "conventional")):
        sub = rules.get(sect, {})
        if not isinstance(sub, dict):
            raise RuntimeError(f"rules: [{sect}] must be a table")
        flag(f"{sect}.{key}", sub, key)
    for i, r in enumerate(rules.get("blocks", [])):
        if isinstance(r, dict):
            flag(f"blocks[{i}].fence", r, "fence")
    for sect, keys in (("sensitive", ("words", "segments", "exclude")), ("exempt", ("except_d",))):
        for k in keys:
            if k in rules.get(sect, {}):
                strs(f"{sect}.{k}", rules[sect][k])
    for sect in ("content", "blocks", "option_bounds"):
        for i, r in enumerate(rules.get(sect, [])):
            if not isinstance(r, dict):
                raise RuntimeError(f"rules: {sect}[{i}] must be a table")
            for k in ("files", "exclude"):
                if k in r:
                    strs(f"{sect}[{i}].{k}", r[k])
            if sect == "content" or "tier" in r:
                tier(f"{sect}[{i}].tier", r.get("tier"))
            for k, v in r.items():
                if k.endswith("regex"):
                    if not isinstance(v, str):
                        raise RuntimeError(f"rules: {sect}[{i}].{k} must be a string")
                    try:
                        re.compile(v)
                    except re.error as e:
                        raise RuntimeError(f"rules: {sect}[{i}].{k} does not compile: {e}") from e
    b = rules.get("binary", {})
    if "min_tier" in b:
        tier("binary.min_tier", b["min_tier"])
    # round 14: every list-valued setting is a list of strings (a bare string would be
    # iterated as characters: generated.globs = "dist/**" made `*` match every root file)
    for sect in ("paths", "content", "blocks", "option_bounds"):
        if not isinstance(rules.get(sect, []), list):
            raise RuntimeError(f"rules: {sect} must be an array of tables ([[{sect}]])")
    tables = ("binary", "generated", "tests", "modules", "limits", "sensitive", "exempt", "release_title", "checks")
    for sect in tables:
        if not isinstance(rules.get(sect, {}), dict):
            raise RuntimeError(f"rules: [{sect}] must be a table")
    lists = {
        "binary": ("exclude", "submodules"),
        "generated": ("globs", "exclude"),
        "tests": ("patterns",),
        "modules": ("patterns",),
        "checks": ("required", "allow_neutral", "allow_skipped"),
    }
    for sect, keys in lists.items():
        for k in keys:
            if k in rules.get(sect, {}):
                strs(f"{sect}.{k}", rules[sect][k])
    for sect, k in (("tests", "definition_regex"),):
        v = rules.get(sect, {}).get(k)
        if v is not None:
            if not isinstance(v, str):
                raise RuntimeError(f"rules: {sect}.{k} must be a string")
            try:
                re.compile(v)
            except re.error as e:
                raise RuntimeError(f"rules: {sect}.{k} does not compile: {e}") from e
    for where, v in [(f"limits.{k}", x) for k, x in rules.get("limits", {}).items()] + (
        [("generated.max_deletions", rules["generated"]["max_deletions"])]
        if "max_deletions" in rules.get("generated", {})
        else []
    ):
        if isinstance(v, bool) or not isinstance(v, int):
            raise RuntimeError(f"rules: {where} must be an integer")
    for i, e in enumerate(rules.get("paths", [])):
        if "glob" in e and not isinstance(e["glob"], str):
            raise RuntimeError(f"rules: paths[{i}].glob must be a string")
    for i, r in enumerate(rules.get("option_bounds", [])):
        if "unlimited" in r and not isinstance(r["unlimited"], list):
            raise RuntimeError(f"rules: option_bounds[{i}].unlimited must be a list")
        if "defaults" in r and not isinstance(r["defaults"], dict):
            raise RuntimeError(f"rules: option_bounds[{i}].defaults must be a table")
    for i, r in enumerate(rules.get("blocks", [])):
        if r.get("on", "any") not in ("any", "new"):
            raise RuntimeError(f'rules: blocks[{i}].on must be "any" or "new"')


OPAQUE_MODES = {"120000", "160000"}  # symlink, submodule


def parse_raw_numstat(raw: bytes, numstat: bytes) -> list:
    """Parse `git diff --raw -z -M` and `git diff --numstat -z -M` (same order)."""
    changes = []
    toks = raw.split(b"\0")
    k = 0
    while k < len(toks) and toks[k].startswith(b":"):
        meta = toks[k][1:].decode("ascii").split()
        old_mode, new_mode, st = meta[0], meta[1], meta[4][0]
        if st not in "ADMTRC":
            raise RuntimeError(f"git diff: unexpected status {meta[4]!r}")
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
    while k < len(toks) and toks[k]:
        if i >= len(changes):
            raise RuntimeError("git diff: --numstat lists more files than --raw")
        added, removed, rest = toks[k].split(b"\t", 2)
        fc = changes[i]
        if rest == b"":  # rename/copy: old and new path follow as two tokens
            names = (toks[k + 1], toks[k + 2])
            k += 3
        else:
            names = (rest,)
            k += 1
        if fsdecode(names[-1]) != (fc.new or fc.old):
            raise RuntimeError("git diff: --numstat and --raw disagree on file order")
        i += 1
        if added == b"-" or removed == b"-":
            fc.binary = True
            fc.n_added = fc.n_removed = 0
        else:
            fc.n_added, fc.n_removed = int(added), int(removed)
    if i != len(changes):
        raise RuntimeError("git diff: --numstat lists fewer files than --raw")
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


# Every changed blob is read in full to look for NUL (git only checks the first 8000
# bytes). Larger blobs are not read: they count as binary and D, or block under a block rule.
MAX_SCAN_BYTES = 20 * 1024 * 1024


def blob_size(rev: str, path: str) -> int:
    return int(git("cat-file", "-s", f"{rev}:{path}").strip())


def collect_changes(base: str, head: str, load_texts=None, nul_check=None) -> list:
    """Byte-safe, rename-aware diff of merge-base(base, head)..head.
    Counts come from --numstat; line content (for content rules) from a per-file
    patch. load_texts: optional predicate(path) -> bool for full file texts.
    A file git calls binary only because of .gitattributes (`binary`, `-diff`) is
    read as raw blobs: no NUL byte = text, rediffed with --text and scanned as usual.
    Its line counts then come from that patch. Renames and copies always load the full new-path text (and old text) for rescans.
    Git only looks for NUL in the first 8000 bytes, so every changed blob is read in
    full (up to MAX_SCAN_BYTES; a larger blob sets `oversize` and `binary`). A NUL that
    git missed sets `late_nul` (binary floor; D under a content rule naming its files).
    nul_check: optional predicate(path) -> bool for paths under content rules; a
    late-NUL file there is also rescanned in full."""
    mb = git("merge-base", base, head).strip()
    raw = gitb(*DIFF_OPTS, "--raw", "-z", mb, head)
    numstat = gitb(*DIFF_OPTS, "--numstat", "-z", mb, head)
    changes = parse_raw_numstat(raw, numstat)
    for c in changes:
        blobs = {}
        if not c.opaque:
            sides = [(k, rev, p) for k, rev, p in (("old", mb, c.old), ("new", head, c.new)) if p]
            if any(blob_size(rev, p) > MAX_SCAN_BYTES for _, rev, p in sides):
                c.binary = c.oversize = True
                c.n_added = c.n_removed = 0
            else:
                blobs = {k: blob(rev, p) for k, rev, p in sides}
                has_nul = any(is_nul_binary(b) for b in blobs.values())
                if c.binary and not has_nul:
                    # binary only by .gitattributes: --numstat obeys `-diff` even with --text,
                    # so count from the --text patch
                    c.n_added = c.n_removed = None
                    c.binary, c.attr_hidden = False, True
                elif not c.binary and has_nul:
                    c.late_nul = True
                    c.rescan = bool(nul_check and any(nul_check(p) for p in c.paths))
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
    # each side counts only where the rule covers that side's path: a rename into the
    # rule's scope makes every block new, a rename out of it removes them
    old = extract_blocks(fc.old_text or "", rule) if rule_covers(rule, fc.old) else []
    new = extract_blocks(fc.new_text or "", rule) if rule_covers(rule, fc.new) else []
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
        ci = bool(entry.get("ignore_case", False))
        if (
            entry.get("tier") == "block"
            and any_match(path, entry.get("globs", []), ci)
            and not any_match(path, entry.get("exclude", []), ci)
            and (status is None or "status" not in entry or status in entry["status"])
        ):
            return {"tier": "block", "kind": "check", "why": f"path rule {entry.get('id')}", "builtin_d": True}
    if any_match(path, SELF_MODIFY, ci=True):
        return {"tier": "D", "kind": "check", "why": SELF_MODIFY_ID, "builtin_d": True, "self_modify": True}
    word = sensitive_hit(path, rules)
    if word:
        return {"tier": "D", "kind": "check", "why": f"sensitive path word '{word}'", "builtin_d": True}
    exempt = rules.get("exempt", {})
    if exempt_all:
        if any_match(path, exempt.get("except_d", []), ci=True):  # raising only, so case-insensitive
            return {"tier": "D", "kind": "check", "why": "exempt repo: listed as D", "builtin_d": True}
        return {"tier": "A", "kind": "text", "why": "exempt repo: all content A", "builtin_d": False}
    tier, why = None, None
    kinds = []
    for entry in rules.get("paths", []):
        ci = bool(entry.get("ignore_case", False))
        if not any_match(path, entry.get("globs", [entry.get("glob", "")]), ci):
            continue
        if any_match(path, entry.get("exclude", []), ci):
            continue
        if status is not None and "status" in entry and status not in entry["status"]:
            continue
        t = entry["tier"]
        if tier is None or ORDER[t] > ORDER[tier]:
            tier, why = t, f"path rule {entry.get('id', entry.get('glob'))}"
        if entry.get("kind"):
            kinds.append(entry["kind"])
    kind = next((k for k in ("check", "test") if k in kinds), kinds[0] if kinds else None)
    if kind is None and path.lower().endswith(TEXT_SUFFIXES):
        kind = "text"  # prose files: never counted as code lines or modules
    if tier is None:
        tier, why = rules.get("default_tier", "C"), "not listed: default tier"
    return {
        "tier": tier,
        "kind": kind or rules.get("default_kind", "code"),
        "why": why,
        "builtin_d": False,
    }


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


def comment_prefixes(path: str) -> tuple[str, ...]:
    """Line-comment prefixes for a file type; used only to skip comment lines when
    looking for a new test definition (no tier is ever lowered by comments)."""
    name = path.rsplit("/", 1)[-1].lower()
    ext = name.rsplit(".", 1)[-1] if "." in name else name
    for exts, prefixes in COMMENT_PREFIXES.items():
        if ext in exts:
            return prefixes
    return ()


def py_defines_test(fc) -> bool:
    """Python: the added code really defines a test function or class (by the AST, so a
    `def test_x` inside a string or docstring does not count). For a new file the added
    lines are the whole file; for an append they are parsed on their own (dedented). Code
    that does not parse counts as no test (it is then counted as code)."""
    src = textwrap.dedent("\n".join(fc.added))
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name.startswith("test"):
            return True
        if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            return True
    return False


def adds_test_definition(fc, test_def, py_ast: bool = True) -> bool:
    """True if an added, non-blank, non-comment line defines a test. With the default
    definition regex, Python files are confirmed with the AST instead (round 14); other
    languages, and a repo's own `definition_regex`, use the regex only."""
    if py_ast and (fc.new or "").endswith(".py"):
        return py_defines_test(fc)
    prefixes = comment_prefixes(fc.new or fc.old or "")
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
    matches the file itself (e.g. `pkg/*` on pkg/a.py) collapses to the parent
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
        # round 14: a side outside the rule's scope supplies nothing. Moving a file into the
        # scope compares against the rule's defaults, not the unregulated old values.
        if not old_in:
            removed = []
        if not new_in:
            added = []
    return added, removed


def bound_value(text: str, unlimited=frozenset()) -> float:
    """Numeric value of an option bound. Accepts 123, 1_000, 0x10, 0o7, 0b1, 1.5, 1e5.
    Zero in any spelling (00, 0_0, 0x0, 0.0, -0, +0, 0e0), negatives, NaN, infinity,
    values listed in `unlimited` and anything unparseable count as unbounded (inf), so
    they can only escalate, never pass as a lowered limit."""
    t = text.strip()
    v = None
    for parse in (lambda x: int(x, 10), lambda x: int(x, 0), float):
        try:
            v = parse(t)
            break
        except ValueError:
            continue
    if v is None or v != v or v <= 0 or v == float("inf") or v in unlimited or t in unlimited:
        return float("inf")
    return v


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
    raw_unlimited = [str(u) for u in rule.get("unlimited", ["0"])]
    unlimited = frozenset(raw_unlimited) | frozenset(bound_value(u) for u in raw_unlimited)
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
                vals.setdefault(m.group("key"), []).append((bound_value(v, unlimited), ln))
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
    if fc.oversize:
        # not read at all: any rule that could say block makes it block (fail closed)
        hit = next((r for r in scanned if r.get("tier") == "block" and rule_applies(r, fc)), None)
        if hit is not None:
            res.raise_to("block", f"{name}: blob larger than {MAX_SCAN_BYTES} bytes under block rule {hit['id']}")
    if fc.binary or fc.opaque:
        # symlinks and submodules (opaque) have no lines to scan either.
        # truly binary (NUL bytes) or oversize, so unscannable. Under a block rule of any
        # scope (with or without `files`) that is block. Under a D (or lower) rule only when
        # the rule names its files: a files-less text rule would otherwise make every image
        # D; such a file keeps the [binary] floor (an accepted D->C gap).
        hits = [r for r in scanned if (r.get("files") or r.get("tier") == "block") and rule_applies(r, fc)]
        if hits:
            worst = max(hits, key=lambda r: ORDER.get(r.get("tier", "C"), ORDER["block"]))
            tier = "block" if worst.get("tier") == "block" else "D"
            res.raise_to(tier, f"{name}: binary content under rule {worst['id']} cannot be scanned")
        return
    if fc.late_nul:
        # git read it as text, so it is scanned below, but NUL bytes are still treated like
        # binary: block under a block rule of any scope (wherever the NUL is), D under a
        # files-scoped rule
        hits = [r for r in scanned if (r.get("files") or r.get("tier") == "block") and rule_applies(r, fc)]
        if hits:
            worst = max(hits, key=lambda r: ORDER.get(r.get("tier", "C"), ORDER["block"]))
            tier = "block" if worst.get("tier") == "block" else "D"
            res.raise_to(tier, f"{name}: NUL bytes past git's binary check under rule {worst['id']}")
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


def guard_findings(report) -> list:
    """Findings from a test-guard report. The guard writes a JSON array of findings
    ({rule, severity, path, message, line, acked_by}); a dict with a `findings` list is
    accepted too. Anything else raises ValueError (the caller makes it block)."""
    if isinstance(report, list):
        items = report
    elif isinstance(report, dict) and isinstance(report.get("findings"), list):
        items = report["findings"]
    else:
        raise ValueError(f"unknown report type {type(report).__name__}")
    for f in items:
        if not isinstance(f, dict) or not isinstance(f.get("severity"), str):
            raise ValueError("finding without a severity")
        # strict schema: a finding is acknowledged only by a non-empty string `acked_by`;
        # anything else (null with a side flag, a number, an empty string) is malformed
        if "acked" in f:
            raise ValueError("finding has an `acked` field: only `acked_by` (string or null) is allowed")
        ab = f.get("acked_by")
        if ab is not None and not (isinstance(ab, str) and ab.strip()):
            raise ValueError("finding `acked_by` must be a non-empty string or null")
        for k in ("rule", "path", "message"):
            if f.get(k) is not None and not isinstance(f[k], str):
                raise ValueError(f"finding `{k}` must be a string or null")
        ln = f.get("line")
        if ln is not None and (isinstance(ln, bool) or not isinstance(ln, int)):
            raise ValueError("finding `line` must be an integer or null")
    return items


def apply_test_guard(report, res) -> None:
    try:
        items = guard_findings(report)
    except ValueError as e:
        res.raise_to("block", f"test-guard report unreadable: {e}")
        return
    for f in items:
        sev, rule = f["severity"], f.get("rule")
        acked = f.get("acked_by") is not None
        where = f" at {shown(str(f['path']))}" if f.get("path") else ""
        if sev == "block" and not acked:
            res.raise_to("block", f"test-guard block {rule}{where} (not acknowledged)")
        elif sev == "block":
            res.raise_to("C", f"test-guard block {rule}{where} (acknowledged)")
        elif sev in ("warn", "warning"):
            res.raise_to("C", f"test-guard warn {rule}{where}")
        else:
            res.raise_to("block", f"test-guard finding {rule}{where} with unknown severity")


GUARD_SCRIPTS = ("scripts/test-guard.py", "scripts/test_guard.py")
GUARD_CONFIG = ".test-guard.toml"
GUARD_TIMEOUT = 300


class GuardError(RuntimeError):
    pass


def read_pr_body() -> str:
    """The PR description for test-guard acknowledgements. CI writes it to a file named by
    env PR_BODY_FILE (an environment variable can be too small for a long body); env
    PR_BODY is the fallback. Neither set (local runs, replay) = no acks, which can only
    keep findings stricter. PR_BODY_FILE set but unreadable or not UTF-8 raises."""
    path = os.environ.get("PR_BODY_FILE")
    if path:
        try:
            return Path(path).read_bytes().decode("utf-8")
        except (OSError, UnicodeDecodeError) as e:
            raise RuntimeError(f"PR_BODY_FILE cannot be read: {e}") from e
    return os.environ.get("PR_BODY", "")


def utf8_path(p: str) -> bool:
    try:
        p.encode("utf-8")
    except UnicodeEncodeError:  # surrogate-escaped bytes from a non-UTF-8 file name
        return False
    return True


def run_test_guard(base: str, head: str, changes=(), body: str = ""):
    """Run the BASE commit's test-guard against head (never the PR's copy).
    Returns (report, info); report is None only when git proves the base has no guard.
    Raises GuardError when the guard cannot be read, fails, times out, writes an
    unreadable report, or its exit code and report disagree; also when a changed file
    name is not UTF-8 (the guard decodes names lossily and would read such a file as
    empty)."""
    script = name = None
    try:
        for cand in GUARD_SCRIPTS:
            script = base_file(base, cand)
            if script is not None:
                name = cand
                break
        if script is None:
            return None, {"ran": False, "why": "no test-guard on the base commit"}
        config = base_file(base, GUARD_CONFIG)
    except RuntimeError as e:
        raise GuardError(f"cannot read the base guard: {e}") from e
    odd = [shown(p) for fc in changes for p in fc.paths if not utf8_path(p)]
    if odd:
        raise GuardError(f"file name is not UTF-8, the guard cannot read it: {odd[0]}")
    with tempfile.TemporaryDirectory() as t:
        sp, out, bp = Path(t, "test_guard.py"), Path(t, "guard.json"), Path(t, "pr_body.txt")
        sp.write_bytes(script)
        bp.write_bytes(body.encode("utf-8"))
        cfg = Path(os.devnull)  # proven absent on the base: guard defaults
        if config is not None:
            cfg = Path(t, "test-guard.toml")
            cfg.write_bytes(config)
        cmd = [sys.executable, "-I", str(sp), "--base", base, "--head", head, "--config", str(cfg)]
        try:
            r = subprocess.run(
                [*cmd, "--pr-body-file", str(bp), "--json", str(out)], capture_output=True, timeout=GUARD_TIMEOUT
            )
        except subprocess.TimeoutExpired as e:
            raise GuardError(f"{name} timed out after {GUARD_TIMEOUT}s") from e
        except OSError as e:
            raise GuardError(f"{name} could not start: {e}") from e
        if r.returncode not in (0, 1) or not out.exists():
            err = r.stderr.decode("utf-8", "replace").strip()[:200]  # message text only
            raise GuardError(f"{name} failed (exit {r.returncode}): {err}")
        try:
            report = json.loads(out.read_bytes().decode("utf-8"))
            items = guard_findings(report)
        except (OSError, ValueError) as e:  # JSONDecodeError and UnicodeDecodeError are ValueErrors
            raise GuardError(f"{name} wrote an unreadable report: {e}") from e
    blocked = any(f["severity"] == "block" and f.get("acked_by") is None for f in items)
    if blocked != (r.returncode == 1):
        raise GuardError(f"{name} exit {r.returncode} disagrees with its report")
    return report, {"ran": True, "script": name, "exit": r.returncode, "findings": len(items)}


class TimeBudget(Exception):
    pass


def _out_of_time(signum, frame):
    raise TimeBudget()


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
            # never for an oversize blob: it was not read, so its D floor stands
            if (
                not fc.opaque
                and not fc.oversize
                and not any(i["builtin_d"] or i["tier"] in ("D", "block") for _, i in gen_infos)
            ):
                # generated: free when rebuilt and verified, but never past a D or block floor
                if fc.status == "D":
                    gen_deleted += 1
                apply_block_content_rules(fc, rules, res)
                bin_floor = bin_conf.get("min_tier", "C")
                if (
                    (fc.binary or fc.late_nul)
                    and bin_floor in ("D", "block")
                    and not any_match(fc.new or fc.old, bin_conf.get("exclude", []))
                ):
                    # an explicit high [binary] floor holds for generated files too (round 14)
                    res.raise_to(bin_floor, f"{shown(fc.new or fc.old)}: binary generated file")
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
            if fc.oversize:
                res.raise_to("D", f"{name}: blob larger than {MAX_SCAN_BYTES} bytes, not scanned")
            if (fc.binary or fc.late_nul) and not any_match(fc.new or fc.old, bin_conf.get("exclude", [])):
                why = "NUL bytes past git's binary check" if fc.late_nul else "binary, symlink or submodule change"
                res.raise_to(bin_conf.get("min_tier", "C"), f"{name}: {why}")
            if fc.mode_change:
                res.raise_to("C", f"{name}: file mode changed")
            if fc.attr_hidden:
                res.raise_to("C", f"{name}: diff hidden by .gitattributes (content read from blobs)")
        # round 9: no comment-only downgrade. Line-prefix checks were bypassable (a \r
        # inside a "comment", text inside multiline strings), so [comment_only] is ignored.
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
            real = adds_test_definition(fc, test_def, "definition_regex" not in rules.get("tests", {}))
            if real and (fc.status == "A" or (fc.added and not fc.removed)):
                test_added += 1
            elif fc.status != "A":
                test_changed += 1
                res.raise_to("C", f"{name}: existing test changed (only new tests count for B)")
            else:
                # a new test-named file that defines no test is not a test: its lines count
                # as code, so the repo's line and file limits still apply
                code_lines += fc.lines
                code_files.add(fc.new or fc.old)
                for p in fc.paths:  # round 13.2: modules count too, so d_min_modules applies
                    mod = module_of(p, rules)
                    if mod is not None:
                        modules.add(mod)
                res.raise_to("C", f"{name}: test-named file without a test definition")
        else:
            code_lines += fc.lines
            code_files.add(fc.new or fc.old)
        # round 14: modules are counted per path, so each side of a rename counts by its own
        # kind (code renamed to a text path still counts its source module)
        for p, info in infos:
            p_kind = info["kind"]
            if p_kind == "test" and not any_match(p, test_patterns):
                p_kind = "test-data"
            if p_kind in ("text", "test", "test-data"):
                continue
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
        m = re.match(r"^(\w+)(\([^()\s][^()]*\))?(!)?: \S", title)  # a scope, if given, is not empty
        if not m:
            res.raise_to("C", "PR title is not a conventional commit title")
        elif m.group(3) or "BREAKING" in title:
            res.raise_to("C", "breaking-change title")

    if test_guard is not None:
        apply_test_guard(test_guard, res)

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


def build_parser():
    ap = argparse.ArgumentParser(description="Compute the merge risk tier of a pull request.")
    ap.add_argument("--base", required=True)
    ap.add_argument("--head", default="HEAD")
    ap.add_argument("--rules", default=RULES_FILE)
    ap.add_argument("--pr-title-file")
    ap.add_argument("--test-guard-json", help="a ready test-guard report instead of running the base guard")
    ap.add_argument(
        "--generated-verified",
        action="store_true",
        help="set only by a CI step that rebuilt generated dirs and found them identical",
    )
    ap.add_argument("--json")
    ap.add_argument("--time-budget", type=float, default=480.0, help="seconds; running out is block")
    ap.add_argument(
        "--bootstrap",
        action="store_true",
        help="the base commit has no checker yet: rate D without reading any PR file",
    )
    return ap


def emit(out: dict, json_path: str | None) -> int:
    """Write the JSON (if asked) and the summary. Exit 1 exactly when the tier is block."""
    if json_path:
        with open(json_path, "w") as fh:
            json.dump(out, fh, indent=2)
    sys.stdout.write(f"tier: {out['tier']}\n" + "".join(f"  {r}\n" for r in out["reasons"]))
    return 1 if out["tier"] == "block" else 0


def block_out(why: str, base=None, head=None) -> dict:
    out = {"tier": "block", "reasons": [f"block: {why}"[:500]], "stats": {}, "test_guard": {"ran": False}}
    if base:
        out["base"] = base
    if head:
        out["head"] = head
    return out


def compute(a) -> dict:
    """The tier as a JSON-ready dict. Errors inside raise; main() turns them into block."""
    if a.bootstrap:
        # same fields as a computed report (round 14); the head is resolved, nothing else is read
        head = git("rev-parse", "--verify", f"{a.head}^{{commit}}").strip()
        return {
            "tier": "D",
            "reasons": ["D: bootstrap: no checker on the base commit"],
            "base": a.base,
            "head": head,
            "stats": {},
            "test_guard": {"ran": False, "why": "no checker on the base commit"},
        }
    title = None
    if a.pr_title_file:
        title = Path(a.pr_title_file).read_bytes().decode("utf-8").strip()
    timed = hasattr(signal, "setitimer") and a.time_budget > 0
    if timed:
        old_handler = signal.signal(signal.SIGALRM, _out_of_time)
        signal.setitimer(signal.ITIMER_REAL, a.time_budget)
    try:
        head = git("rev-parse", "--verify", f"{a.head}^{{commit}}").strip()
        rules, bootstrap = load_rules(a.base, a.rules)
        changes = changes_for(a.base, head, rules)
        if a.test_guard_json:
            tg = json.loads(Path(a.test_guard_json).read_bytes().decode("utf-8"))
            guard_findings(tg)  # null, a bare string, a dict without findings: ValueError -> block
            guard_info = {"ran": True, "script": "--test-guard-json"}
        else:
            tg, guard_info = run_test_guard(a.base, head, changes, read_pr_body())
        res = evaluate(
            changes, rules, bootstrap=bootstrap, title=title, test_guard=tg, generated_verified=a.generated_verified
        )
    except TimeBudget:
        return block_out(f"time budget of {a.time_budget:g}s ran out (slow rule regex?); not rated lower", a.base)
    except GuardError as e:
        return block_out(f"test-guard could not be run: {e}", a.base, locals().get("head"))
    finally:
        if timed:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_handler)
    return {
        "tier": res.tier,
        "reasons": res.reasons,
        "stats": res.stats,
        "base": a.base,
        "head": head,
        "test_guard": guard_info,
    }


def _json_arg(argv) -> str | None:
    """--json OUT from raw argv, for reporting block when argument parsing itself fails."""
    argv = list(sys.argv[1:] if argv is None else argv)
    for i, x in enumerate(argv):
        if x == "--json" and i + 1 < len(argv):
            return argv[i + 1]
        if x.startswith("--json="):
            return x.split("=", 1)[1]
    return None


def main(argv=None) -> int:
    """Top-level guard: any error (bad arguments, git failure, unreadable rules or report,
    an unexpected exception) gives tier block, exit 1 and a valid JSON file. No error
    path exits 0 or leaves no tier."""
    json_path = _json_arg(argv)
    try:
        a = build_parser().parse_args(argv)
    except SystemExit as e:
        if e.code in (0, None):  # --help
            raise
        return emit(block_out("bad arguments to tier_check.py"), json_path)
    try:
        out = compute(a)
    except Exception as e:  # noqa: BLE001 - every error is block, never a lower tier or a crash
        sys.stderr.write(f"tier-check: {type(e).__name__}: {e}\n")
        out = block_out(f"tier-check error ({type(e).__name__}): {e}", a.base)
    try:
        return emit(out, a.json)
    except Exception as e:  # noqa: BLE001 - JSON could not be written: still exit 1
        sys.stderr.write(f"tier-check: cannot write the result: {e}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
