"""Going through long sequences: the frames of a video, which do not fit in memory."""

from __future__ import annotations

from collections import deque
from collections.abc import Generator, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from typing import TypeVar

_T = TypeVar("_T")


def in_batches(items: Iterable[_T], size: int) -> Iterator[list[_T]]:
    """The *items*, in order, *size* at a time; the last batch, what is left."""
    source = iter(items)
    while batch := list(islice(source, size)):
        yield batch


def ahead(items: Iterable[_T], depth: int) -> Generator[_T, None, None]:
    """The *items*, in order, each made in another thread while the one before is worked with (#61). *depth* of them may be
    waiting. When whoever asks for them leaves, nothing goes on.
    """
    source = iter(items)

    def make() -> list[_T]:
        return list(islice(source, 1))  # none at the end

    pool = ThreadPoolExecutor(1)
    try:
        waiting = deque(pool.submit(make) for _ in range(depth))
        while made := waiting.popleft().result():
            waiting.append(pool.submit(make))
            yield made[0]
    finally:
        pool.shutdown(cancel_futures=True)
        if isinstance(source, Generator):
            source.close()
