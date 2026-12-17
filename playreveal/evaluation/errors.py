"""One readable line for a validation error of the bench files (pydantic's own message is a paragraph)."""

from __future__ import annotations

from pydantic import ValidationError


def describe_error(err: ValueError) -> str:
    """`loc: message` for each problem of a pydantic ValidationError, the plain message otherwise."""
    if not isinstance(err, ValidationError):
        return str(err)
    problems = []
    for e in err.errors():
        where = ".".join(str(part) for part in e["loc"])
        message = e["msg"].removeprefix("Value error, ")
        problems.append(f"{where}: {message}" if where else message)
    return "; ".join(problems)
