"""The red proof (CLAUDE.md, «TDD»): the tests a branch adds or changes must FAIL on its base.

The script takes the tests that differ from ``--base`` in each suite (pytest in ``tests/``,
vitest in ``frontend/src``) and runs them in a throw-away worktree of the base, with the tests
of the branch copied over. It then says whether at least one fails: a failure, or a test that
cannot even be collected because the feature is not in the base. If every new test already
passes on the base, it proves nothing about the change. Only those two count as red: an error of
the environment (a ``conftest.py`` that cannot load, a third-party package the interpreter lacks,
a crash of pytest) or tests that are all skipped are reported as not run, with the reason. The
pytest suite runs with the repository's ``.venv`` interpreter when it has one. The vitest suite borrows the
``node_modules`` of the branch (``npm ci`` first); without them it is reported as not run.

``python scripts/red_proof.py [--base origin/main] [--repo .] [--strict]`` is informative by
default (exit 0). With ``--strict`` it exits 1 when there is no red proof; this includes a code
change without tests, while a documentation-only change needs none. It writes a markdown
summary to ``$GITHUB_STEP_SUMMARY`` when that is set. Standard library only; tests in
``tests/test_red_proof.py``.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling helpers, also when loaded by path
from console_output import make_output_safe  # noqa: E402

PYTEST_NO_TESTS = 5
PYTEST_FAILED, PYTEST_INTERRUPTED = 1, 2
RED, GREEN, NOT_RUN = "red", "green", "not-run"
DOCS = re.compile(r".+\.md|docs/.+")


@dataclass(frozen=True)
class Suite:
    key: str
    label: str
    root: str  # its workspace, relative to the repository ("" for pytest)
    tests: str  # regex of its test files (repository paths)
    helpers: str  # regex of the other files the tests use, copied from the branch too


SUITES = (
    Suite("python", "Python", "", r"tests/(.+/)?test_[^/]*\.py", r"tests/.+"),
    Suite("web", "Web", "frontend", r"frontend/src/.+\.(test|spec)\.tsx?", r"frontend/src/test/.+"),
)


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True, encoding="utf-8"
    )
    return done.stdout


def suite_of(path: str) -> str | None:
    """The key of the suite ``path`` (a repository path) is a test file of, or None."""
    return next((s.key for s in SUITES if re.fullmatch(s.tests, path)), None)


def changed_tests(repo: Path, base: str) -> dict[str, list[str]]:
    """Test files added or modified since ``base`` that exist in the working tree, by suite."""
    changed: dict[str, list[str]] = {}
    diff = _git(repo, "diff", "--name-only", "--diff-filter=AMR", f"{base}...HEAD")  # R: moved files
    for name in sorted(diff.splitlines()):
        key = suite_of(name)
        if key and (repo / name).exists():
            changed.setdefault(key, []).append(name)
    return changed


def only_docs(repo: Path, base: str) -> bool:
    names = _git(repo, "diff", "--name-only", f"{base}...HEAD").splitlines()
    return bool(names) and all(DOCS.fullmatch(n) for n in names)


def _missing(repo: Path, suite: Suite) -> str | None:
    """Why a vitest suite cannot run here, or None."""
    if not suite.root:
        return None
    if shutil.which("npm") is None:
        return "falta `npm` en el sistema"
    if not (repo / suite.root / "node_modules").is_dir():
        return f"falta `npm ci` en `{suite.root}` (no hay `node_modules`)"
    return None


def _copy_tests(repo: Path, work: Path, suite: Suite, tracked: Sequence[str]) -> None:
    """The tests and test helpers of the branch over the base."""
    for name in tracked:
        wanted = re.fullmatch(suite.tests, name) or re.fullmatch(suite.helpers, name)
        if wanted and (repo / name).is_file():
            (work / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(repo / name, work / name)


def _link(target: Path, link: Path) -> Path:
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(target, link, target_is_directory=True)
    except OSError:  # Windows without the symlink privilege: a junction needs none
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True
        )
    return link


def _unlink(link: Path) -> None:
    """Remove the link only, never what it points to."""
    try:
        os.unlink(link)
    except OSError:
        os.rmdir(link)


def repo_python(repo: Path) -> str:
    """The interpreter of the repository's ``.venv`` (it has the dependencies), else the running one."""
    exe = repo / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return str(exe) if exe.is_file() else sys.executable


def _run_suite(
    work: Path, suite: Suite, files: Sequence[str], python: str
) -> subprocess.CompletedProcess[str]:
    if not suite.root:
        # The base worktree first on the path: the editable install points at the branch.
        env = {**os.environ, "PYTHONPATH": str(work)}
        cmd = [
            python, "-m", "pytest", *files, "-q", "--no-cov", "-p", "no:cacheprovider",
            "--override-ini=addopts=", "-x", "--tb=line", "-rfE",
        ]
        return subprocess.run(
            cmd, cwd=work, capture_output=True, text=True, encoding="utf-8", errors="replace",
            env=env,
        )
    relative = [f[len(suite.root) + 1:] for f in files]
    env = {**os.environ, "NO_COLOR": "1", "FORCE_COLOR": "0"}
    npm = shutil.which("npm") or "npm"
    return subprocess.run(
        [npm, "run", "test", "--", *relative], cwd=work / suite.root, capture_output=True,
        text=True, encoding="utf-8", errors="replace", env=env,
    )


def _failing_lines(output: str) -> list[str]:
    lines = (line.strip() for line in output.splitlines())
    return [s for s in lines if s.startswith(("FAIL", "ERROR"))]


_NO_MODULE = re.compile(r"No module named '([^'.]+)")
_ONLY_SKIPPED = re.compile(r"^\d+ skipped\b[^,]*$")


def _environment_problems(output: str, first_party: set[str]) -> list[str]:
    """Why a failed run says nothing about the change: the environment, not the feature."""
    lines = [line.strip() for line in output.splitlines()]
    problems = [ln for ln in lines if "while loading conftest" in ln]
    third_party = sorted({m for m in _NO_MODULE.findall(output) if m not in first_party})
    problems += [f"falta la dependencia `{name}` en el intérprete" for name in third_party]
    return problems


def classify_pytest(
    result: subprocess.CompletedProcess[str], files: Sequence[str], first_party: set[str]
) -> tuple[str, list[str]]:
    """RED only for a failed test or a changed test file that cannot be collected on the base.

    A broken conftest.py, a missing third-party package, an internal error of pytest or a run
    where every test is skipped say nothing about the change: ``NOT_RUN`` with the reason.
    """
    output = result.stdout + result.stderr
    code = result.returncode
    if code in (0, PYTEST_NO_TESTS):
        last = next((ln.strip() for ln in reversed(result.stdout.splitlines()) if ln.strip()), "")
        # "3 skipped in 0.1s": nothing ran (a mix with passed or failed has them in the line).
        if _ONLY_SKIPPED.match(re.sub(r" in [\d.]+s.*$", "", last)):
            return NOT_RUN, ["todos los tests se saltan en la base: no se ha ejecutado ninguno"]
        return GREEN, []
    failing = _failing_lines(output)
    problems = _environment_problems(output, first_party)
    if code == PYTEST_FAILED:
        return RED, failing
    if code == PYTEST_INTERRUPTED and not problems and any(
        any(f"ERROR {name}" in line for name in files) for line in failing
    ):
        return RED, failing  # a changed test that cannot import the feature the base lacks
    return NOT_RUN, problems or [f"pytest terminó con código {code}", *failing[:3]]


def run_on_base(
    repo: Path, base: str, changed: dict[str, list[str]]
) -> dict[str, tuple[str, list[str]]]:
    """Run the changed tests of each suite on the source of ``base``, by suite key."""
    tmp = Path(tempfile.mkdtemp(prefix="red-proof-")).resolve()
    work = tmp / "base"
    links: list[Path] = []
    outcomes: dict[str, tuple[str, list[str]]] = {}
    try:
        _git(repo, "worktree", "add", "--detach", str(work), base)
        tracked = _git(repo, "ls-files").splitlines()
        for suite in (s for s in SUITES if s.key in changed):
            missing = _missing(repo, suite)
            if missing:
                outcomes[suite.key] = (NOT_RUN, [missing])
                continue
            _copy_tests(repo, work, suite, tracked)
            if suite.root:
                links.append(
                    _link(repo / suite.root / "node_modules", work / suite.root / "node_modules")
                )
            result = _run_suite(work, suite, changed[suite.key], repo_python(repo))
            if suite.root:  # vitest: any failure is a red (its output has no environment codes)
                red = result.returncode not in (0, PYTEST_NO_TESTS)
                details = _failing_lines(result.stdout + result.stderr) if red else []
                outcomes[suite.key] = (RED if red else GREEN, details)
            else:
                first_party = {p.name.removesuffix(".py") for p in repo.iterdir()}
                outcomes[suite.key] = classify_pytest(result, changed[suite.key], first_party)
    finally:
        for link in links:
            _unlink(link)  # first: removing the worktree must never reach the real node_modules
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(work)], cwd=repo, capture_output=True
        )
        shutil.rmtree(tmp, ignore_errors=True)
    return outcomes


def _summary(
    base: str, changed: dict[str, list[str]], outcomes: dict[str, tuple[str, list[str]]]
) -> tuple[bool, list[str]]:
    statuses = [status for status, _ in outcomes.values()]
    if RED in statuses:
        verdict = "RED"
    elif set(statuses) == {NOT_RUN}:
        verdict = "SIN EJECUTAR"
    else:
        verdict = "SIN PRUEBA DE ROJO"
    lines = [
        f"## Prueba de rojo: {verdict}", "",
        f"Tests nuevos o modificados, ejecutados con el código de `{base}`:", "",
    ]
    texts = {RED: "RED (fallan)", GREEN: "ya pasan: no demuestran el cambio", NOT_RUN: "sin ejecutar"}
    for suite in (s for s in SUITES if s.key in changed):
        status, details = outcomes[suite.key]
        n = len(changed[suite.key])
        lines.append(f"- **{suite.label}** ({n} fichero{'s' if n != 1 else ''}): {texts[status]}")
        lines += [f"  - `{d}`" for d in details[:10]]
    if RED not in statuses:
        lines += ["", "Un test de bug debe fallar sin el arreglo (regla TDD de CLAUDE.md)."]
    return RED in statuses, lines


def _report(repo: Path, base: str) -> tuple[bool, list[str]]:
    changed = changed_tests(repo, base)
    if changed:
        return _summary(base, changed, run_on_base(repo, base, changed))
    if only_docs(repo, base):
        return True, [
            "## Prueba de rojo: solo documentación", "",
            f"Este cambio solo toca documentación respecto de `{base}`: "
            "no necesita prueba de rojo.",
        ]
    return False, [
        "## Prueba de rojo", "",
        f"Este cambio no cambia tests respecto de `{base}`: no hay prueba de rojo "
        "(si corrige un bug, falta su test de regresión).",
    ]


def main(argv: Sequence[str] | None = None) -> int:
    make_output_safe()
    parser = argparse.ArgumentParser(description="The tests of a branch must fail on its base.")
    parser.add_argument("--base", default="origin/main")
    parser.add_argument("--repo", default=".")
    parser.add_argument("--strict", action="store_true", help="exit 1 when there is no red proof")
    args = parser.parse_args(argv)
    ok, lines = _report(Path(args.repo).resolve(), args.base)
    text = "\n".join(lines)
    print(text)
    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        with open(step_summary, "a", encoding="utf-8") as fh:
            fh.write(text + "\n")
    return 0 if ok or not args.strict else 1


if __name__ == "__main__":
    sys.exit(main())
