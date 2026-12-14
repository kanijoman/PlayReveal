"""Documentation stays in sync with the code (the "definition of done" rule, enforced).

CLAUDE.md and docs/*.md are written for Claude: compact, accurate, and updated in the same
PR as the change they describe. This test fails when:
  * a link or a `path` quoted in the docs points to a file that no longer exists;
  * a package of playreveal/ or an API router is not mentioned in docs/ARCHITECTURE.md;
  * a doc loses its «Mapa del documento» or CLAUDE.md grows beyond a compact size;
  * a retired file comes back.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"

CORE_DOCS = [
    "ARCHITECTURE.md", "VISION.md", "DATA_FORMATS.md", "TESTING.md",
    "OPERATIONS.md", "UI.md", "ROADMAP.md", "DECISIONS.md",
]
CLAUDE = ROOT / "CLAUDE.md"
ALL_DOCS = [CLAUDE, ROOT / "README.md"] + [DOCS / name for name in CORE_DOCS]

LINK = re.compile(r"\]\((?!https?:|mailto:|#)([^)#\s]+)")
PATH = re.compile(
    r"`((?:playreveal|tests|frontend/src|docs|scripts|\.github)/[A-Za-z0-9_./-]+"
    r"\.(?:py|md|ts|tsx|yml|yaml|json|toml|txt))`"
)


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_the_documentation_set_exists() -> None:
    missing = [str(p.relative_to(ROOT)) for p in ALL_DOCS if not p.exists()]
    assert not missing, f"missing documentation files: {missing}"


def test_markdown_links_resolve() -> None:
    broken = []
    for doc in [*ALL_DOCS, *sorted((DOCS / "evaluaciones").glob("*.md"))]:
        for target in LINK.findall(_text(doc)):
            if not (doc.parent / target).resolve().exists():
                broken.append(f"{doc.name} -> {target}")
    assert not broken, broken


def test_paths_quoted_in_the_docs_exist() -> None:
    broken = []
    for doc in ALL_DOCS:
        for path in PATH.findall(_text(doc)):
            if "*" not in path and "<" not in path and not (ROOT / path).exists():
                broken.append(f"{doc.name}: {path}")
    assert not broken, broken


def test_every_core_doc_starts_with_its_map() -> None:
    missing = [name for name in CORE_DOCS if "## Mapa del documento" not in _text(DOCS / name)]
    assert not missing, f"docs without «## Mapa del documento»: {missing}"


def test_claude_md_is_compact_and_points_to_every_doc() -> None:
    text = _text(CLAUDE)
    assert len(text.splitlines()) <= 170, "CLAUDE.md must stay compact: move detail to docs/"
    assert len(text.encode("utf-8")) <= 19_000, "CLAUDE.md is loaded in every session: budget in bytes"
    assert "Definición de hecho" in text
    for name in CORE_DOCS:
        assert f"docs/{name}" in text, f"CLAUDE.md must point to docs/{name}"


def test_pull_request_template_asks_for_the_docs_review() -> None:
    template = ROOT / ".github" / "pull_request_template.md"
    assert template.exists() and "Docs revisados" in _text(template)


def test_every_package_is_documented_in_architecture() -> None:
    text = _text(DOCS / "ARCHITECTURE.md")
    packages = [
        p.name for p in (ROOT / "playreveal").iterdir() if p.is_dir() and (p / "__init__.py").exists()
    ]
    missing = [name for name in packages if f"playreveal/{name}" not in text]
    assert not missing, f"undocumented packages: {missing}"


def test_every_api_router_is_documented_in_architecture() -> None:
    text = _text(DOCS / "ARCHITECTURE.md")
    routers = [
        p.stem for p in (ROOT / "playreveal" / "api" / "routers").glob("*.py") if p.stem != "__init__"
    ]
    missing = [name for name in routers if f"`{name}`" not in text]
    assert not missing, f"undocumented routers: {missing}"


def test_retired_files_are_gone() -> None:
    gone = [".github/copilot-instructions.md", "ROADMAP.md", "uvicorn.log", "curl_out.txt"]
    leftovers = [g for g in gone if (ROOT / g).exists()]
    assert not leftovers, leftovers
