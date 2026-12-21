"""Generate dev-notes/design/design.md from the MADR records.

The template fixes the section order and all text outside the rows. Each
record names its section (exact heading) and integer order within it. The
quoted id and title supply the first two cells. An optional index-label
preserves aliases such as "M2 (D2)".

Keep the Choice after "Chosen option: " under Decision Outcome and the
Why / Detail in the first paragraph under Evidence and Later History.
Each occupies one line. Copy both verbatim, rebasing inline Markdown links
from decisions/ to design/. Pipes in code and formulas stay untouched.
"""

import argparse
import posixpath
import re
from pathlib import Path
from urllib.parse import urlsplit

import yaml

NOTES = Path(__file__).resolve().parents[1] / "dev-notes"
RECORDS = NOTES / "decisions"
INDEX = NOTES / "design" / "design.md"
TEMPLATE = Path(__file__).with_name("adr_index.md.in")
COMMAND = "uv run --frozen python scripts/generate_adr_index.py"


def read_record(path: Path) -> tuple[dict, str]:
    header, separator, body = path.read_text(encoding="utf-8").partition("\n---\n")
    if not header.startswith("---\n") or not separator:
        raise ValueError(f"{path}: missing YAML frontmatter")
    return yaml.safe_load(header[4:]), body


def _row(path: Path, meta: dict, body: str) -> str:
    def cell(heading: str, prefix: str = "") -> str:
        section = body.partition(f"\n## {heading}\n\n{prefix}")[2]
        paragraph = section.partition("\n\n")[0].rstrip("\n")
        if not paragraph or "\n" in paragraph:
            raise ValueError(f"{path}: expected a single-line cell under {heading}")
        return paragraph

    def rebase(match: re.Match[str]) -> str:
        target = urlsplit(match[1])
        if target.scheme or target.netloc or target.path.startswith("/"):
            return match[0]
        relative = posixpath.relpath(f"decisions/{target.path or path.name}", "design")
        return f"]({target._replace(path=relative).geturl()})"

    choice = cell("Decision Outcome", "Chosen option: ")
    why = cell("Evidence and Later History")
    label = meta.get("index-label", meta["id"])
    cells = f"{meta['title']} | {choice} | {why}"
    cells = re.sub(r"\]\(([^)\s]+)\)", rebase, cells)
    decision, rest = cells.split(" | ", 1)
    return f"| {label} | [{decision}](../decisions/{path.name}) | {rest} |"


def render_index() -> bytes:
    tables = {}
    for path in sorted(RECORDS.glob("*.md")):
        meta, body = read_record(path)
        table = tables.setdefault(meta["section"], {})
        order = meta["order"]
        if order in table:
            raise ValueError(f"{path}: duplicate order {order} in {meta['section']}")
        table[order] = _row(path, meta, body)

    lines = []
    for line in TEMPLATE.read_text(encoding="utf-8").splitlines():
        if line.startswith("### "):
            section = line[4:]
        if line == "{{rows}}":
            table = tables.pop(section)
            lines.extend(table[key] for key in sorted(table))
        else:
            lines.append(line)
    if tables:
        raise ValueError(f"Unknown sections: {', '.join(tables)}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail on a stale index")
    args = parser.parse_args()
    output = render_index()
    if args.check:
        if not INDEX.exists() or INDEX.read_bytes() != output:
            raise SystemExit(f"design.md is out of date. Run {COMMAND}")
    else:
        INDEX.write_bytes(output)


if __name__ == "__main__":
    main()
