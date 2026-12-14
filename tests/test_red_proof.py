"""The red proof (``scripts/red_proof.py``): the tests a branch adds must fail on its base.

The tests build a small git repository per case: ``main`` has a buggy ``add`` and a passing
test; the branch ``work`` is where each case makes its change.
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import red_proof  # noqa: E402

GIT_ENV = {
    **os.environ,
    "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
    "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t",
}


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, env=GIT_ENV)


def _write(repo: Path, rel: str, text: str) -> None:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text), encoding="utf-8")


def _commit(repo: Path, message: str) -> None:
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", message)


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q", "-b", "main")
    _write(tmp_path, "calc.py", "def add(a, b):\n    return a - b\n")
    _write(tmp_path, "tests/test_calc.py", "def test_nothing():\n    assert True\n")
    _commit(tmp_path, "base")
    _git(tmp_path, "checkout", "-q", "-b", "work")
    return tmp_path


@pytest.mark.parametrize(
    ("path", "suite"),
    [
        ("tests/test_x.py", "python"),
        ("tests/unit/test_tracker.py", "python"),
        ("tests/conftest.py", None),
        ("frontend/src/api/__tests__/client.test.ts", "web"),
        ("frontend/src/pages/Report.tsx", None),
        ("playreveal/config.py", None),
    ],
)
def test_suite_of_recognises_the_test_files(path: str, suite: str | None) -> None:
    assert red_proof.suite_of(path) == suite


def test_a_new_test_that_fails_on_the_base_is_red(repo: Path) -> None:
    _write(repo, "calc.py", "def add(a, b):\n    return a + b\n")
    _write(repo, "tests/test_add.py", "from calc import add\n\ndef test_add():\n    assert add(2, 2) == 4\n")
    _commit(repo, "fix add")
    ok, lines = red_proof._report(repo, "main")
    assert ok
    assert lines[0] == "## Prueba de rojo: RED"


def test_a_new_test_that_already_passes_on_the_base_proves_nothing(repo: Path) -> None:
    _write(repo, "tests/test_more.py", "def test_more():\n    assert 1 == 1\n")
    _commit(repo, "useless test")
    ok, lines = red_proof._report(repo, "main")
    assert not ok
    assert lines[0] == "## Prueba de rojo: SIN PRUEBA DE ROJO"


def test_a_documentation_only_change_needs_no_red_proof(repo: Path) -> None:
    _write(repo, "docs/NOTE.md", "# note\n")
    _commit(repo, "docs")
    ok, lines = red_proof._report(repo, "main")
    assert ok
    assert "solo documentación" in lines[0]


def test_a_code_change_without_tests_has_no_red_proof(repo: Path) -> None:
    _write(repo, "calc.py", "def add(a, b):\n    return a + b\n")
    _commit(repo, "fix without test")
    ok, lines = red_proof._report(repo, "main")
    assert not ok
    assert "no hay prueba de rojo" in lines[-1]


def test_strict_mode_exits_1_without_red_proof(repo: Path) -> None:
    _write(repo, "calc.py", "def add(a, b):\n    return a + b\n")
    _commit(repo, "fix without test")
    assert red_proof.main(["--repo", str(repo), "--base", "main", "--strict"]) == 1
    assert red_proof.main(["--repo", str(repo), "--base", "main"]) == 0
