"""The checks before opening a pull request, in one command (CLAUDE.md, «Flujo git»).

``python scripts/pre_pr.py [--base origin/main]`` runs them and exits 1 if one that blocks
fails; ``--hook`` is the way the harness calls it: it reads the JSON of the tool call on stdin,
does nothing unless the command is ``gh pr create`` (or its alias ``gh pr new``, also ``gh.exe``), and stops it with exit code 2 (what the
harness reads as a stop, with stderr shown to the agent).

Blocking: not on main, rebased on the base, no other open pull request, ruff clean and
``tests/test_docs_consistency.py`` green. Warnings (they inform, never stop): uncommitted
changes (the red proof compares COMMITS) and the red proof itself. Standard library only;
the tests are ``tests/test_pre_pr.py``.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from red_proof import repo_python

sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling helpers, also when loaded by path
from console_output import make_output_safe  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
_QUOTED = re.compile(r"""'[^']*'|"[^"]*\"""")
_PR_CREATE = re.compile(r"\bgh(\.exe)?\s+pr\s+(create|new)\b")


@dataclass(frozen=True)
class Result:
    name: str
    blocking: bool
    ok: bool
    detail: str


def _run(repo: Path, *cmd: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd, cwd=repo, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )


def is_rebased(repo: Path, base: str) -> bool:
    """Does the branch contain the tip of ``base``?"""
    return _run(repo, "git", "merge-base", "--is-ancestor", base, "HEAD").returncode == 0


def targets_pr_create(payload: str) -> bool:
    """Is the tool call of the hook ``gh pr create``?

    Text inside quotes (a commit message that names it) does not count; a payload that
    cannot be read never says yes.
    """
    try:
        command = (json.loads(payload).get("tool_input") or {}).get("command")
    except (ValueError, AttributeError):
        return False
    return isinstance(command, str) and bool(_PR_CREATE.search(_QUOTED.sub("", command)))


def other_open_prs(listing: str, branch: str) -> list[str]:
    """``#N (head)`` for the open pull requests whose branch is not ``branch``."""
    try:
        prs = json.loads(listing or "[]")
    except ValueError:
        return []
    return [f"#{p['number']} ({p['headRefName']})" for p in prs if p.get("headRefName") != branch]


def verdict(results: Sequence[Result]) -> tuple[int, list[str]]:
    lines = []
    for r in results:
        status = "ok " if r.ok else ("FALLA" if r.blocking else "aviso")
        detail = f": {r.detail}" if r.detail and not r.ok else ""
        lines.append(f"{status}  {r.name}{detail}")
    return (1 if any(r.blocking and not r.ok for r in results) else 0), lines


def exit_code_for(code: int, hook: bool) -> int:
    """The harness stops a tool call on exit code 2; 1 is only an error it shows and ignores."""
    return 2 if code and hook else code


def _current_branch(repo: Path) -> str:
    return _run(repo, "git", "branch", "--show-current").stdout.strip()


def _branch(repo: Path) -> Result:
    name = _current_branch(repo)
    return Result(
        "rama de trabajo",
        True,
        name not in ("", "main", "master"),
        f"estás en «{name or 'HEAD suelto'}»: una rama por PR (CLAUDE.md, Flujo git)",
    )


def _rebase(repo: Path, base: str) -> Result:
    remote, _, branch = base.partition("/")
    if branch:
        _run(repo, "git", "fetch", "-q", remote, branch)
    return Result(
        f"rebase sobre {base}",
        True,
        is_rebased(repo, base),
        f"la rama no contiene {base}: git fetch && git rebase {base}",
    )


def _no_other_pr(repo: Path) -> Result:
    done = _run(repo, "gh", "pr", "list", "--state", "open", "--json", "number,headRefName")
    if done.returncode != 0:
        return Result("ningún otro PR abierto", False, False, "no se pudo consultar `gh pr list`")
    others = other_open_prs(done.stdout, _current_branch(repo))
    return Result(
        "ningún otro PR abierto",
        True,
        not others,
        f"abierto(s): {', '.join(others)}; espera a que se integre (un PR a la vez)",
    )


def _command_check(repo: Path, name: str, blocking: bool, *cmd: str) -> Result:
    done = _run(repo, *cmd)
    tail = (done.stdout + done.stderr).strip().splitlines()
    return Result(name, blocking, done.returncode == 0, tail[-1] if tail else "")


def _clean_tree(repo: Path) -> Result:
    dirty = _run(repo, "git", "status", "--porcelain").stdout.strip()
    return Result(
        "todo commiteado",
        False,
        not dirty,
        "hay cambios sin commit: la prueba de rojo compara commits, no el árbol de trabajo",
    )


def _red_proof(repo: Path, base: str) -> Result:
    """The exit code of ``red_proof.py --strict`` decides; a script that breaks is not an ``ok``."""
    done = _run(repo, sys.executable, "scripts/red_proof.py", "--base", base, "--strict")
    heading = next((ln.lstrip("# ") for ln in done.stdout.splitlines() if "Prueba de rojo" in ln), "")
    if done.returncode == 0:
        return Result("prueba de rojo", False, True, "")
    if heading:  # it ran and found no proof (or could not run the tests: the heading says which)
        return Result(
            "prueba de rojo", False, False,
            f"{heading}: los tests nuevos no prueban el cambio con el código de la base "
            "(.venv\\Scripts\\python.exe scripts/red_proof.py)",
        )
    tail = (done.stderr.strip().splitlines() or ["sin salida"])[-1]
    return Result("prueba de rojo", False, False, f"red_proof.py falló (código {done.returncode}): {tail}")


def checks(repo: Path, base: str) -> list[Callable[[], Result]]:
    py = repo_python(repo)  # the .venv has ruff and the project dependencies; a global Python may not
    return [
        lambda: _branch(repo),
        lambda: _rebase(repo, base),
        lambda: _no_other_pr(repo),
        lambda: _command_check(repo, "ruff", True, py, "-m", "ruff", "check", "--no-cache"),
        lambda: _command_check(
            repo, "docs", True, py, "-m", "pytest", "-q", "--no-cov",
            "-p", "no:cacheprovider", "tests/test_docs_consistency.py",
        ),
        lambda: _clean_tree(repo),
        lambda: _red_proof(repo, base),
    ]


def main(argv: Sequence[str] | None = None) -> int:
    make_output_safe()
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--base", default="origin/main")
    parser.add_argument(
        "--hook", action="store_true",
        help="called by the harness: reads the tool call on stdin and acts only on gh pr create",
    )
    args = parser.parse_args(argv)
    if args.hook and not targets_pr_create(sys.stdin.read()):
        return 0
    code, lines = verdict([check() for check in checks(ROOT, args.base)])
    print("\n".join(lines), file=sys.stderr if args.hook and code else sys.stdout)
    return exit_code_for(code, args.hook)


if __name__ == "__main__":
    sys.exit(main())
