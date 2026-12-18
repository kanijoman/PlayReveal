"""Console output that never stops a script (#110).

On Windows the default encoding is cp1252, and with the output redirected to a file or a pipe Python
uses it: one player name from another alphabet raised UnicodeEncodeError, the script exited with
code 1 and the warnings after it were lost. ``make_output_safe`` keeps the encoding (a console that
is not UTF-8 would show mojibake) and escapes what it cannot encode (``\\u0141``) instead of raising.
"""

from __future__ import annotations

import sys


def make_output_safe() -> None:
    """Escape, rather than fail on, characters the stdout and stderr encoding cannot represent."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)  # a captured stream may not have it
        if reconfigure is not None:
            reconfigure(errors="backslashreplace")
