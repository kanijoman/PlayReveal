"""Going through long sequences (playreveal/utils/iteration.py)."""

from __future__ import annotations

import pytest

from playreveal.utils.iteration import in_batches

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(("count", "expected"), [(0, []), (3, [[0, 1, 2]]), (4, [[0, 1, 2], [3]]), (6, [[0, 1, 2], [3, 4, 5]])])
def test_they_come_in_order_and_the_last_batch_is_what_is_left(count: int, expected: list[list[int]]) -> None:
    assert list(in_batches(iter(range(count)), 3)) == expected


def test_no_more_are_taken_than_those_of_the_batch() -> None:
    """The frames of a video do not fit in memory."""
    source = iter(range(10))
    next(in_batches(source, 4))
    assert next(source) == 4
