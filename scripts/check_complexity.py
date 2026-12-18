"""Pre-commit hook: enforces cyclomatic complexity <= 10 per function/method."""

from __future__ import annotations

import sys
from pathlib import Path

from radon.complexity import cc_visit  # type: ignore[import-untyped]

sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling helpers, also when loaded by path
from console_output import make_output_safe  # noqa: E402

_MAX_COMPLEXITY = 10


def _check_file(path: str) -> list[str]:
    violations: list[str] = []
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            source = fh.read()
        for block in cc_visit(source):
            if block.complexity > _MAX_COMPLEXITY:
                violations.append(
                    f"{path}:{block.lineno} {block.name} "
                    f"complexity={block.complexity} (max {_MAX_COMPLEXITY})"
                )
    except SyntaxError:
        # Syntax errors will be caught by ruff; skip here.
        pass
    return violations


def main(paths: list[str]) -> int:
    make_output_safe()
    all_violations: list[str] = []
    for path in paths:
        all_violations.extend(_check_file(path))

    if all_violations:
        print("Cyclomatic complexity violations:", file=sys.stderr)
        for v in all_violations:
            print(f"  {v}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
