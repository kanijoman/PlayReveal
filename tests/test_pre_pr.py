"""The checklist before a pull request (``scripts/pre_pr.py``): its pure decisions and the rebase check."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import pre_pr  # noqa: E402

GIT_ENV = {
    **os.environ,
    "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
    "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t",
}


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, env=GIT_ENV)


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("gh pr create --fill", True),
        ("git push -u origin x && gh pr create --title t", True),
        ("git commit -m 'run gh pr create later'", False),
        ('git commit -m "gh pr create"', False),
        ("gh pr list", False),
    ],
)
def test_the_hook_acts_only_on_gh_pr_create(command: str, expected: bool) -> None:
    payload = json.dumps({"tool_input": {"command": command}})
    assert pre_pr.targets_pr_create(payload) is expected


@pytest.mark.parametrize("payload", ["", "not json", "[]", json.dumps({"tool_input": None})])
def test_an_unreadable_hook_payload_never_says_yes(payload: str) -> None:
    assert pre_pr.targets_pr_create(payload) is False


def test_other_open_prs_leaves_out_the_current_branch() -> None:
    listing = json.dumps([
        {"number": 3, "headRefName": "feat/3-x"},
        {"number": 4, "headRefName": "docs/toma-de-control"},
    ])
    assert pre_pr.other_open_prs(listing, "docs/toma-de-control") == ["#3 (feat/3-x)"]


@pytest.mark.parametrize("listing", ["", "garbage", "[]"])
def test_other_open_prs_is_empty_without_a_readable_listing(listing: str) -> None:
    assert pre_pr.other_open_prs(listing, "main") == []


def test_only_a_blocking_failure_fails_the_verdict() -> None:
    warning = pre_pr.Result("prueba de rojo", False, False, "sin rojo")
    passing = pre_pr.Result("ruff", True, True, "")
    code, lines = pre_pr.verdict([passing, warning])
    assert code == 0
    assert lines == ["ok   ruff", "aviso  prueba de rojo: sin rojo"]
    code, lines = pre_pr.verdict([pre_pr.Result("ruff", True, False, "E501")])
    assert (code, lines) == (1, ["FALLA  ruff: E501"])


@pytest.mark.parametrize(("code", "hook", "expected"), [(1, True, 2), (1, False, 1), (0, True, 0)])
def test_the_hook_stops_the_tool_call_with_exit_code_2(code: int, hook: bool, expected: int) -> None:
    assert pre_pr.exit_code_for(code, hook) == expected


def test_is_rebased_says_whether_the_branch_contains_the_base(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "a")
    _git(tmp_path, "checkout", "-q", "-b", "work")
    assert pre_pr.is_rebased(tmp_path, "main")
    _git(tmp_path, "checkout", "-q", "main")
    (tmp_path / "b.txt").write_text("b", encoding="utf-8")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "b")
    _git(tmp_path, "checkout", "-q", "work")
    assert not pre_pr.is_rebased(tmp_path, "main")


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("gh pr new --fill", True),
        ("gh.exe pr create --fill", True),
        ("& gh.exe pr new", True),
        ("git push && gh pr create", True),
        ("gh pr view 3", False),
        ("echo 'gh pr new'", False),
    ],
)
def test_the_hook_knows_the_aliases_of_gh_pr_create(command: str, expected: bool) -> None:
    payload = json.dumps({"tool_input": {"command": command}})
    assert pre_pr.targets_pr_create(payload) is expected


def _stub_red_proof(repo: Path, body: str) -> None:
    (repo / "scripts").mkdir(exist_ok=True)
    (repo / "scripts" / "red_proof.py").write_text(body, encoding="utf-8")


@pytest.mark.parametrize(
    ("body", "ok", "word"),
    [
        ("print('## Prueba de rojo: RED')\n", True, ""),
        ("import sys\nprint('## Prueba de rojo: SIN PRUEBA DE ROJO')\nsys.exit(1)\n", False, "SIN PRUEBA DE ROJO"),
        ("raise SystemExit('boom')\n", False, "falló"),   # the script itself breaks: empty stdout
        ("", True, ""),
    ],
)
def test_the_red_proof_check_follows_the_strict_exit_code_regression(
    tmp_path: Path, body: str, ok: bool, word: str
) -> None:
    """Symptom: pre_pr looked for two phrases in stdout, so a red_proof.py that crashed printed
    nothing and was reported as 'ok'."""
    _stub_red_proof(tmp_path, body)
    result = pre_pr._red_proof(tmp_path, "main")
    assert result.ok is ok
    assert word in result.detail


def test_the_red_proof_check_reports_a_missing_script(tmp_path: Path) -> None:
    result = pre_pr._red_proof(tmp_path, "main")
    assert result.ok is False and "falló" in result.detail
