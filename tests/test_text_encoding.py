"""Text files and console output are UTF-8 whatever the platform default is (#110).

On Windows the default is cp1252: a path or a player name outside it raised UnicodeEncodeError after a
whole video was processed, and a file written in cp1252 failed to read back as UTF-8.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
_TEXT_IO = {"read_text", "write_text", "open"}
_NAME_OUTSIDE_CP1252 = "Łódź Šč"  # none of these letters exists in cp1252


def _python_files() -> list[Path]:
    return sorted(p for base in ("playreveal", "scripts", "tests") for p in (ROOT / base).rglob("*.py"))


def _opens_in_text_mode(call: ast.Call) -> bool:
    """``open(path[, mode])`` / ``path.open([mode])`` without a binary mode."""
    func = call.func
    mode_at = 1 if isinstance(func, ast.Name) else 0
    mode = call.args[mode_at].value if len(call.args) > mode_at and isinstance(call.args[mode_at], ast.Constant) else None
    for kw in call.keywords:
        if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
            mode = kw.value.value
    return not (isinstance(mode, str) and "b" in mode)


def _calls_without_encoding(path: Path) -> list[int]:
    lines = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""
        if name not in _TEXT_IO or any(kw.arg == "encoding" for kw in node.keywords):
            continue
        if name != "open" or _opens_in_text_mode(node):
            lines.append(node.lineno)
    return lines


@pytest.mark.unit
@pytest.mark.parametrize("path", _python_files(), ids=lambda p: p.relative_to(ROOT).as_posix())
def test_text_files_name_their_encoding_regression(path: Path) -> None:
    """Symptom: `write_text(json)` used the platform default (cp1252 on Windows)."""
    assert _calls_without_encoding(path) == [], f"{path.name}: read/write text without encoding= (use utf-8)"


def _scripts_with_main() -> list[Path]:
    found = []
    for path in sorted(SCRIPTS.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if any(isinstance(n, ast.FunctionDef) and n.name == "main" for n in tree.body):
            found.append(path)
    return found


@pytest.mark.unit
@pytest.mark.parametrize("path", _scripts_with_main(), ids=lambda p: p.name)
def test_every_script_makes_its_output_safe(path: Path) -> None:
    main = next(
        n for n in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(n, ast.FunctionDef) and n.name == "main"
    )
    calls = [
        c.func.id if isinstance(c.func, ast.Name) else getattr(c.func, "attr", "")
        for c in ast.walk(main) if isinstance(c, ast.Call)
    ]
    assert "make_output_safe" in calls, f"{path.name}: main() must call console_output.make_output_safe()"


def _run(code: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONPATH": str(SCRIPTS)}
    return subprocess.run(  # noqa: S603 - fixed interpreter and code
        [sys.executable, "-c", code], capture_output=True, env=env, timeout=60, check=False
    )


@pytest.mark.unit
class TestConsoleOutput:
    def test_the_premise_cp1252_output_fails_on_other_alphabets(self) -> None:
        assert _run(f"print({_NAME_OUTSIDE_CP1252!r})").returncode != 0

    def test_a_name_outside_the_console_encoding_never_stops_a_script_regression(self) -> None:
        """Symptom: `import` printed a player name with 'č' to a pipe: UnicodeEncodeError, exit 1, and
        the warnings after it were lost."""
        done = _run(
            "import console_output; console_output.make_output_safe(); "
            f"print({_NAME_OUTSIDE_CP1252!r}); print('after', file=__import__('sys').stderr)"
        )
        assert done.returncode == 0, done.stderr.decode("cp1252", errors="replace")
        assert b"\\u0141" in done.stdout  # visible, escaped, not lost
        assert b"after" in done.stderr
