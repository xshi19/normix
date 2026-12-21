"""Check the decision records and their generated index."""

import re
from urllib.parse import unquote, urlsplit

from scripts import generate_adr_index as index

REQUIRED = {
    "id",
    "section",
    "order",
    "title",
    "status",
    "recorded",
    "decided",
    "authority",
    "reopen-when",
    "supersedes",
    "superseded-by",
}


def test_decision_records() -> None:
    records = {}
    for path in sorted(index.RECORDS.glob("*.md")):
        meta, body = index.read_record(path)
        assert isinstance(meta, dict), path
        assert REQUIRED <= meta.keys(), (path, REQUIRED - meta.keys())
        ident = meta["id"]
        assert isinstance(ident, str) and ident, path
        assert ident not in records, f"Duplicate ID {ident} in {path}"
        filename = rf"{re.escape(ident)}-[a-z0-9]+(?:-[a-z0-9]+)*\.md"
        assert re.fullmatch(filename, path.name), path
        assert type(meta["order"]) is int, path
        for field in ("supersedes", "superseded-by"):
            assert isinstance(meta[field], list), (path, field)
            assert all(isinstance(ref, str) for ref in meta[field]), (path, field)
        statuses = {"proposed", "accepted", "rejected", "deprecated"}
        statuses.update(f"superseded by {ref}" for ref in meta["superseded-by"])
        assert meta["status"] in statuses, path
        lines = body.splitlines()
        assert "## Context and Problem Statement" in lines, path
        assert "## Considered Options" in lines, path
        records[ident] = meta

    assert records
    for ident, meta in records.items():
        for older in meta["supersedes"]:
            assert older in records, (ident, older)
            assert ident in records[older]["superseded-by"], (ident, older)
        for newer in meta["superseded-by"]:
            assert newer in records, (ident, newer)
            assert ident in records[newer]["supersedes"], (ident, newer)


def test_relative_links() -> None:
    for path in index.RECORDS.glob("*.md"):
        for target in re.findall(r"\]\(([^)\s]+)\)", path.read_text(encoding="utf-8")):
            url = urlsplit(target)
            if not url.scheme and not url.netloc and url.path:
                assert (path.parent / unquote(url.path)).is_file(), (path, target)


def test_decision_index_is_current() -> None:
    assert index.INDEX.read_bytes() == index.render_index(), f"Run {index.COMMAND}"
