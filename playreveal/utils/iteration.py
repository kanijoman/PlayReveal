"""Going through long sequences: the frames of a video, which do not fit in memory."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from itertools import islice
from typing import TypeVar

_T = TypeVar("_T")


def in_batches(items: Iterable[_T], size: int) -> Iterator[list[_T]]:
    """The *items*, in order, *size* at a time; the last batch, what is left."""
    source = iter(items)
    while batch := list(islice(source, size)):
        yield batch
