"""Validate the shared project instructions without starting either agent."""

import re
import tomllib
from pathlib import Path
from urllib.parse import unquote, urlsplit

import yaml

from scripts.generate_adr_index import read_record

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / ".agents/skills"
RULES = ROOT / ".cursor/rules"
OVERLAYS = ROOT / "dev-notes/skill-overlays"
HOSTS = ROOT / "dev-notes/agent-hosts"
REVIEWER = ROOT / ".codex/agents/comment-sicko.toml"


def _metadata(path: Path) -> dict:
    meta, body = read_record(path)
    assert isinstance(meta, dict) and body.strip(), path
    description = meta.get("description")
    assert isinstance(description, str) and description.strip(), path
    return meta


def _listed_skills(section: str) -> list[str]:
    return re.findall(r"^- `([^`]+)`$", section, re.MULTILINE)


def test_skill_inventory() -> None:
    readme = (SKILLS / "README.md").read_text(encoding="utf-8")
    directories = sorted(p for p in SKILLS.iterdir() if p.is_dir())
    assert directories
    assert sorted(_listed_skills(readme)) == [p.name for p in directories]
    assert sorted(SKILLS.rglob("SKILL.md")) == [p / "SKILL.md" for p in directories]
    assert not SKILLS.is_symlink()
    assert not [p for p in SKILLS.rglob("*") if p.is_symlink()]
    for root in (ROOT / ".cursor/skills", ROOT / ".codex/skills"):
        assert not root.is_symlink(), root
        assert not [
            p for p in root.rglob("*") if p.name == "SKILL.md" or p.is_symlink()
        ]
    for directory in directories:
        path = directory / "SKILL.md"
        meta = _metadata(path)
        assert meta["name"] == directory.name, path
        assert re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", directory.name), path
        assert len(directory.name) <= 64 and len(meta["description"]) <= 1024, path


def test_skill_discovery() -> None:
    """Print the expected project catalog with pytest -s for client smoke checks."""
    implicit, explicit = set(), set()
    for path in sorted(SKILLS.glob("*/SKILL.md")):
        meta = _metadata(path)
        disabled = meta.get("disable-model-invocation", False)
        assert isinstance(disabled, bool), path
        config = path.parent / "agents/openai.yaml"
        policy = {}
        if config.exists():
            with config.open(encoding="utf-8") as stream:
                data = yaml.safe_load(stream)
            assert isinstance(data, dict), config
            policy = data.get("policy", {})
            assert isinstance(policy, dict), config
        allowed = policy.get("allow_implicit_invocation", True)
        assert isinstance(allowed, bool), config
        assert allowed == (not disabled), (
            f"{meta['name']}: Codex and Cursor invocation policies differ"
        )
        group = implicit if allowed else explicit
        group.add(meta["name"])

    assert {"arena", "figure-it-out", "benchmarking"} <= explicit
    assert not any(name.startswith("principle-") for name in implicit)
    assert "review-triage" in implicit
    print("\nEligible for implicit invocation:", *sorted(implicit))
    print("Explicit invocation only:", *sorted(explicit))


def test_agent_routes() -> None:
    agents = ROOT / "AGENTS.md"
    text = agents.read_text(encoding="utf-8")
    context = text.partition("## Context map\n")[2]
    paths = re.findall(r"`([^\s`]+/(?:[^\s`]+\.[a-z]+)?)`", context)
    routes = {ROOT / path for path in paths}
    for target in routes:
        assert target.exists(), target
    assert set(RULES.glob("*.mdc")) <= routes
    assert set(OVERLAYS.glob("*.md")) <= routes
    assert REVIEWER in routes
    readme = (SKILLS / "README.md").read_text(encoding="utf-8")
    owned = _listed_skills(readme.partition("## Normix-owned skills\n")[2])
    assert owned and {SKILLS / name / "SKILL.md" for name in owned} <= routes


def test_instruction_links() -> None:
    agents = ROOT / "AGENTS.md"
    for source in [
        agents,
        *HOSTS.glob("*.md"),
        *OVERLAYS.glob("*.md"),
        *RULES.glob("*.mdc"),
        *SKILLS.glob("*/SKILL.md"),
    ]:
        text = source.read_text(encoding="utf-8")
        for target in re.findall(r"\]\(([^)\s]+)\)", text):
            url = urlsplit(target)
            if not url.scheme and not url.netloc and url.path:
                assert (source.parent / unquote(url.path)).exists(), (source, target)


def test_host_adapter_routes() -> None:
    workflows = {
        "how": "Explanations",
        "why": "Explanations",
        "no-comments": "Comment review",
        "interrogate": "Adversarial review",
        "show-me": "Visual delivery",
    }
    for host in ("codex", "cursor"):
        adapter = HOSTS / f"{host}.md"
        headings = adapter.read_text(encoding="utf-8").splitlines()
        for name, heading in workflows.items():
            skill = SKILLS / name / "SKILL.md"
            anchor = heading.lower().replace(" ", "-")
            target = f"../../../dev-notes/agent-hosts/{host}.md#{anchor}"
            assert f"]({target})" in skill.read_text(encoding="utf-8"), (skill, target)
            assert headings.count(f"## {heading}") == 1, (adapter, heading)


def test_cursor_rules() -> None:
    rules = list(RULES.glob("*.mdc"))
    assert rules
    for path in rules:
        meta = _metadata(path)
        always = meta.get("alwaysApply", False)
        assert isinstance(always, bool), path
        if always:
            assert "globs" not in meta, path
            continue
        globs = meta.get("globs")
        if isinstance(globs, str):
            globs = globs.split(",")
        assert isinstance(globs, list) and globs, path
        for pattern in globs:
            assert isinstance(pattern, str) and pattern.strip(), path


def test_codex_comment_reviewer() -> None:
    agent = tomllib.loads(REVIEWER.read_text(encoding="utf-8"))
    assert agent["name"] == "comment_sicko"
    assert "model" not in agent
    assert agent["description"].strip()
    assert agent["developer_instructions"].strip()
