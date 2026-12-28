"""Going through long sequences (playreveal/utils/iteration.py)."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator

import pytest

from playreveal.utils.iteration import ahead, in_batches

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(("count", "expected"), [(0, []), (3, [[0, 1, 2]]), (4, [[0, 1, 2], [3]]), (6, [[0, 1, 2], [3, 4, 5]])])
def test_they_come_in_order_and_the_last_batch_is_what_is_left(count: int, expected: list[list[int]]) -> None:
    assert list(in_batches(iter(range(count)), 3)) == expected


def test_no_more_are_taken_than_those_of_the_batch() -> None:
    """The frames of a video do not fit in memory."""
    source = iter(range(10))
    next(in_batches(source, 4))
    assert next(source) == 4


class _Source:
    """Counts up to *count*, unless it breaks at the number *broken*, and says how many have been made and if it is over."""

    def __init__(self, count: int = 1000, broken: int | None = None) -> None:
        self.count, self.broken, self.made, self.closed = count, broken, 0, False

    def __iter__(self) -> Iterator[int]:
        try:
            for number in range(self.count):
                if number == self.broken:
                    raise ValueError(number)
                self.made += 1
                yield number
        finally:
            self.closed = True


class TestAhead:
    """#61: what comes next is made while what came last is worked with."""

    @pytest.mark.parametrize("count", [0, 1, 3, 4, 50])
    def test_all_of_them_come_and_in_order(self, count: int) -> None:
        assert list(ahead(_Source(count), 3)) == list(range(count))

    def test_they_are_made_before_they_are_asked_for_but_no_more_than_said(self) -> None:
        source = _Source()
        items = ahead(source, 3)
        assert next(items) == 0
        deadline = time.monotonic() + 5.0
        while source.made < 4 and time.monotonic() < deadline:
            time.sleep(0.001)
        time.sleep(0.05)
        assert source.made == 4  # the one taken and three waiting: the frames of a video do not fit in memory

    def test_what_goes_wrong_comes_in_its_place(self) -> None:
        came = []
        with pytest.raises(ValueError, match="5"):
            for item in ahead(_Source(broken=5), 3):
                came.append(item)
        assert came == [0, 1, 2, 3, 4]

    def test_nothing_goes_on_when_whoever_asked_for_them_leaves(self) -> None:
        threads, inner = threading.active_count(), _Source()
        items = ahead((number * 2 for number in ahead(inner, 3)), 3)
        assert [next(items), next(items)] == [0, 2]
        items.close()
        assert inner.closed and threading.active_count() == threads
