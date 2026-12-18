"""Pre-commit hook: enforces maximum file length.

Source files: max 300 non-blank, non-comment lines.
Test files   : max 500 non-blank, non-comment lines.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling helpers, also when loaded by path
from console_output import make_output_safe  # noqa: E402

_SOURCE_LIMIT = 300
_TEST_LIMIT = 500


def _count_significant_lines(path: str) -> int:
    with open(path, encoding="utf-8", errors="replace") as fh:
        return sum(
            1
            for line in fh
            if line.strip() and not line.strip().startswith("#")
        )


def _limit_for(path: str) -> int:
    return _TEST_LIMIT if "tests" in path.replace("\\", "/") else _SOURCE_LIMIT


def main(paths: list[str]) -> int:
    make_output_safe()
    violations: list[str] = []
    for path in paths:
        count = _count_significant_lines(path)
        limit = _limit_for(path)
        if count > limit:
            violations.append(f"{path}: {count} lines (limit {limit})")

    if violations:
        print("File length violations:", file=sys.stderr)
        for v in violations:
            print(f"  {v}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
