"""Who is close to whom (playreveal/signals/proximity.py)."""

from __future__ import annotations

import pytest

from playreveal.detection.models import DetectionClass
from playreveal.signals.proximity import close_pairs
from playreveal.tables import PROXIMITY
from playreveal.tracking.models import TrackState
from tests.tables import Row, ball, draft, rec, rows

pytestmark = pytest.mark.unit


def _pairs(*seen: Row) -> list[tuple[int, int, int]]:
    return [(p.frame_idx, p.track_id_a, p.track_id_b) for p in rows(close_pairs(draft(seen), max_distance_m=4.0))]


def test_the_players_within_reach_of_each_other_are_paired_frame_by_frame() -> None:
    everyone = [rec(who, f, (x, 6.0)) for f in (2, 5) for who, x in ((1, 5.0), (2, 8.0), (3, 12.0), (4, 12.5))]
    found = rows(close_pairs(draft([*everyone, rec(5, 6, (5.0, 6.0))]), max_distance_m=4.0))
    assert [(p.frame_idx, p.timestamp_ms, p.track_id_a, p.track_id_b) for p in found] == [
        (f, 40.0 * f, *pair) for f in (2, 5) for pair in ((1, 2), (2, 3), (3, 4))]
    assert [p.distance_m for p in found] == pytest.approx([3.0, 4.0, 0.5] * 2)


def test_two_are_the_same_pair_whichever_is_seen_first_regression() -> None:
    """Symptom (#210): the order in a frame changes from one to the next, so the report had (3, 7) and (7, 3) as two pairs,
    and half of its rows were pieces of the same moments."""
    assert _pairs(rec(3, 0), rec(7, 0), rec(7, 1), rec(3, 1)) == [(0, 3, 7), (1, 3, 7)]


@pytest.mark.parametrize("other", [
    pytest.param(rec(2, 0, track_state=TrackState.TENTATIVE), id="not confirmed yet"),
    pytest.param(rec(2, 0, None), id="with no place"),
    pytest.param(rec(2, 0, detection_class=DetectionClass.REFEREE), id="a referee"),
    pytest.param(ball(0, (130, 200), (5.0, 5.0)), id="the ball"),
])
def test_only_players_who_are_surely_there_count(other: Row) -> None:
    assert _pairs(rec(1, 0), other) == []


@pytest.mark.parametrize("seen", [[], [rec(1, 0)]])
def test_with_nobody_around_there_are_no_pairs(seen: list[Row]) -> None:
    found = close_pairs(draft(seen), max_distance_m=4.0)
    assert found.is_empty() and found.schema == PROXIMITY
