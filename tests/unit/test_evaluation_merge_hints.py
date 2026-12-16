"""Unit tests for merge suggestions of cut person tracks (playreveal/evaluation/merge_hints.py, #83)."""

from __future__ import annotations

import pytest

from playreveal.evaluation.annotations import (
    AnnotatedBox,
    ClipAnnotation,
    TrackAttributes,
    TrackClass,
)
from playreveal.evaluation.merge_hints import merge_suggestions

pytestmark = pytest.mark.unit


def _track(track_id: int, first: int, last: int, x: float, cls: TrackClass = TrackClass.PLAYER,
           y: float = 300.0) -> list[AnnotatedBox]:
    return [AnnotatedBox(frame=f, track_id=track_id, x=x, y=y, w=40, h=100, cls=cls)
            for f in range(first, last + 1)]


def _annotation(boxes: list[AnnotatedBox], tracks: dict[int, TrackAttributes] | None = None) -> ClipAnnotation:
    return ClipAnnotation(clip_id="c", boxes=boxes, tracks=tracks or {})


def _hints(annotation: ClipAnnotation, **kw: float) -> list[str]:
    return merge_suggestions(annotation, max_gap_frames=int(kw.get("gap", 150)),
                             max_shift_heights=kw.get("shift", 0.15))


def test_a_track_starting_where_another_ended_is_suggested_with_the_attributes_to_refill() -> None:
    boxes = _track(1, 1, 100, 500) + _track(2, 110, 200, 520)
    out = _hints(_annotation(boxes, {1: TrackAttributes(team="A", jersey="7", name="Marta")}))
    assert len(out) == 1
    assert "track 2" in out[0] and "track 1" in out[0]
    assert "team=A" in out[0] and "jersey=7" in out[0] and "name=Marta" in out[0]
    assert "hueco de 9" in out[0]


def test_a_gap_longer_than_allowed_is_not_suggested() -> None:
    boxes = _track(1, 1, 100, 500) + _track(2, 400, 450, 500)
    assert _hints(_annotation(boxes)) == []


def test_a_jump_no_runner_could_make_is_not_suggested() -> None:
    boxes = _track(1, 1, 100, 100) + _track(2, 105, 200, 1500)
    assert _hints(_annotation(boxes)) == []


def test_tracks_overlapping_in_time_are_two_people() -> None:
    boxes = _track(1, 1, 150, 500) + _track(2, 100, 200, 510)
    assert _hints(_annotation(boxes)) == []


def test_a_player_and_a_referee_that_look_like_one_person_flag_a_wrong_class() -> None:
    """A person never changes role: one of the two labels is wrong (and CVAT cannot merge them)."""
    for first, second in ((TrackClass.PLAYER, TrackClass.REFEREE), (TrackClass.REFEREE, TrackClass.PLAYER)):
        boxes = _track(1, 1, 100, 500, cls=first) + _track(2, 105, 200, 505, cls=second)
        out = _hints(_annotation(boxes))
        assert len(out) == 1
        assert "clase" in out[0] and "track 1" in out[0] and "track 2" in out[0]
        assert "fusionar en CVAT y rellenar" not in out[0]  # no merge is offered between two classes


def test_a_player_going_to_the_bench_or_coming_from_it_is_not_flagged() -> None:
    """player -> other_person is legitimate (substitution): the bench is not a person to merge."""
    boxes = _track(1, 1, 100, 500) + _track(2, 105, 200, 505, cls=TrackClass.OTHER_PERSON)
    assert _hints(_annotation(boxes)) == []
    boxes = _track(1, 1, 100, 500, cls=TrackClass.OTHER_PERSON) + _track(2, 105, 200, 505)
    assert _hints(_annotation(boxes)) == []


def test_a_same_class_continuation_wins_over_a_wrong_class_one() -> None:
    boxes = (_track(1, 1, 100, 500) + _track(2, 105, 200, 502)
             + _track(3, 105, 200, 500, cls=TrackClass.REFEREE))
    out = _hints(_annotation(boxes))
    assert len(out) == 1 and "fusionar" in out[0] and "track 2" in out[0]


def test_ball_and_hoops_are_not_suggested() -> None:
    boxes = _track(1, 1, 100, 500, cls=TrackClass.BALL) + _track(2, 105, 200, 505, cls=TrackClass.BALL)
    assert _hints(_annotation(boxes)) == []


@pytest.mark.parametrize(("a", "b"), [
    (TrackAttributes(team="A"), TrackAttributes(team="B")),
    (TrackAttributes(jersey="7"), TrackAttributes(jersey="9")),
])
def test_contradicting_attributes_rule_out_a_suggestion(a: TrackAttributes, b: TrackAttributes) -> None:
    boxes = _track(1, 1, 100, 500) + _track(2, 105, 200, 505)
    assert _hints(_annotation(boxes, {1: a, 2: b})) == []


def test_each_track_is_the_continuation_of_one_track_only() -> None:
    """Two tracks end near the same new one: only the closest is suggested."""
    boxes = _track(1, 1, 100, 480) + _track(2, 1, 100, 560) + _track(3, 110, 200, 565)
    out = _hints(_annotation(boxes))
    assert len(out) == 1 and "track 2" in out[0].split("parece continuar")[1]


def test_a_chain_of_fragments_gives_one_suggestion_per_link() -> None:
    boxes = _track(1, 1, 50, 500) + _track(2, 60, 100, 505) + _track(3, 110, 150, 510)
    assert len(_hints(_annotation(boxes))) == 2


def test_a_suggestion_without_attributes_says_there_is_nothing_to_refill() -> None:
    out = _hints(_annotation(_track(1, 1, 100, 500) + _track(2, 105, 200, 505)))
    assert "sin atributos" in out[0]


def test_a_gap_of_exactly_the_maximum_is_suggested() -> None:
    """Reported gap = missing frames (track ends at 100, next starts at 251: 150 missing)."""
    boxes = _track(1, 1, 100, 500) + _track(2, 251, 300, 500)
    assert len(_hints(_annotation(boxes), gap=150, shift=5.0)) == 1
    assert _hints(_annotation(_track(1, 1, 100, 500) + _track(2, 252, 300, 500)), gap=150, shift=5.0) == []


def test_a_chain_never_joins_contradicting_identities() -> None:
    """1 (team A, #7) -> 2 (nothing) -> 3 (team B, #9): each pair is compatible, the chain is not."""
    boxes = _track(1, 1, 50, 500) + _track(2, 60, 100, 505) + _track(3, 110, 150, 510)
    attrs = {1: TrackAttributes(team="A", jersey="7"), 3: TrackAttributes(team="B", jersey="9")}
    assert len(_hints(_annotation(boxes, attrs))) == 1  # the second link would merge two people


def test_a_wrong_class_warning_points_at_the_track_whose_attributes_disagree() -> None:
    boxes = _track(1, 1, 100, 500) + _track(2, 105, 200, 505, cls=TrackClass.REFEREE)
    attrs = {1: TrackAttributes(team="A", jersey="7"), 2: TrackAttributes(team="A")}
    (line,) = _hints(_annotation(boxes, attrs))
    assert "el track 2 es jugador" in line and "su clase la errónea" in line


def test_a_wrong_class_warning_says_when_the_attributes_confirm_both_classes() -> None:
    boxes = _track(1, 1, 100, 500) + _track(2, 105, 200, 505, cls=TrackClass.REFEREE)
    attrs = {1: TrackAttributes(team="A"), 2: TrackAttributes(name="Árbitro 1")}
    (line,) = _hints(_annotation(boxes, attrs))
    assert "confirman" in line and "personas distintas" in line
