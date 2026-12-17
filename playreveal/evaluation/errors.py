"""One readable line for a problem of the bench files (pydantic's own message is a paragraph)."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import ValidationError


def describe_error(err: Exception) -> str:
    """`loc: message` for each problem of a pydantic ValidationError; `reason: file` for a file that cannot
    be read (its name only: the report that lists it must not carry the folders of the machine); the plain
    message otherwise."""
    if isinstance(err, OSError) and err.filename is not None:
        return f"{err.strerror or type(err).__name__}: {Path(os.fsdecode(err.filename)).name}"
    if not isinstance(err, ValidationError):
        return str(err)
    problems = []
    for e in err.errors():
        where = ".".join(str(part) for part in e["loc"])
        message = e["msg"].removeprefix("Value error, ")
        problems.append(f"{where}: {message}" if where else message)
    return "; ".join(problems)
