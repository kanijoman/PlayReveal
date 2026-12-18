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
    _write(
        tmp_path, "tests/test_calc.py",
        "".join(f"def test_nothing_{i}():\n    assert True\n\n" for i in range(6)),
    )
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


# ---------------------------------------------------------------------------
# #135: false reds and false "no proof"
# ---------------------------------------------------------------------------


def test_a_new_test_in_a_renamed_file_is_seen_regression(repo: Path) -> None:
    """Symptom: a moved test file that got a new test appeared as R093 and the report said
    'no hay prueba de rojo' (the diff filter was AM)."""
    _git(repo, "mv", "tests/test_calc.py", "tests/test_arith.py")
    old = (repo / "tests" / "test_arith.py").read_text(encoding="utf-8")
    _write(
        repo, "tests/test_arith.py",
        "from calc import add\n\n" + old + "def test_add():\n    assert add(2, 2) == 4\n",
    )
    _write(repo, "calc.py", "def add(a, b):\n    return a + b\n")
    _commit(repo, "move and extend")
    assert red_proof.changed_tests(repo, "main") == {"python": ["tests/test_arith.py"]}
    ok, lines = red_proof._report(repo, "main")
    assert ok and lines[0] == "## Prueba de rojo: RED"


def test_a_broken_conftest_is_not_a_red_proof_regression(repo: Path) -> None:
    """Symptom: a conftest.py of the branch importing a module the base lacks made pytest abort,
    and 'any error' counted as RED next to a test that proves nothing."""
    _write(repo, "tests/conftest.py", "import module_only_in_the_branch  # noqa: F401\n")
    _write(repo, "module_only_in_the_branch.py", "VALUE = 1\n")
    _write(repo, "tests/test_more.py", "def test_more():\n    assert 1 == 1\n")
    _commit(repo, "conftest needs a new module")
    ok, lines = red_proof._report(repo, "main")
    assert not ok
    assert "RED" not in lines[0]
    assert any("conftest" in line for line in lines)


def test_a_missing_third_party_dependency_is_not_a_red_proof_regression(repo: Path) -> None:
    """Symptom: an interpreter without cv2 made every changed test fail to import and count as RED."""
    _write(repo, "tests/test_dep.py", "import a_package_nobody_installed  # noqa: F401\n\ndef test_x():\n    pass\n")
    _commit(repo, "needs a third party package")
    ok, lines = red_proof._report(repo, "main")
    assert not ok
    assert lines[0] == "## Prueba de rojo: SIN EJECUTAR"
    assert any("a_package_nobody_installed" in line for line in lines)


def test_a_test_that_cannot_import_the_feature_is_red(repo: Path) -> None:
    """A collection error of a changed test because the feature is not in the base IS the red."""
    _write(repo, "feature.py", "def shiny():\n    return 1\n")
    _write(repo, "tests/test_feature.py", "from feature import shiny\n\ndef test_shiny():\n    assert shiny() == 1\n")
    _commit(repo, "new feature")
    ok, lines = red_proof._report(repo, "main")
    assert ok and lines[0] == "## Prueba de rojo: RED"


def test_tests_that_are_all_skipped_on_the_base_prove_nothing_regression(repo: Path) -> None:
    """Symptom: a file whose tests skip on the base exits 0 and counted as green; it is not run."""
    _write(
        repo, "tests/test_skipped.py",
        "import pytest\n\n@pytest.mark.skip(reason='needs the feature')\ndef test_x():\n    assert False\n",
    )
    _commit(repo, "skipped test")
    ok, lines = red_proof._report(repo, "main")
    assert not ok
    assert lines[0] == "## Prueba de rojo: SIN EJECUTAR"
    assert any("saltan" in line for line in lines)


class TestRepoInterpreter:
    def test_the_repo_venv_wins_over_the_running_python(self, tmp_path: Path) -> None:
        exe = tmp_path / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        exe.parent.mkdir(parents=True)
        exe.write_text("", encoding="utf-8")
        assert red_proof.repo_python(tmp_path) == str(exe)

    def test_without_a_venv_it_is_the_running_python(self, tmp_path: Path) -> None:
        assert red_proof.repo_python(tmp_path) == sys.executable
