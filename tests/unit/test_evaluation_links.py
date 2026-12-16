"""Unit tests for identity links between tracks of one person (playreveal/evaluation/links.py, #91)."""

from __future__ import annotations

import pytest

from playreveal.evaluation.annotations import (
    AnnotatedBox,
    ClipAnnotation,
    TrackAttributes,
    TrackClass,
)
from playreveal.evaluation.links import apply_links, parse_links

pytestmark = pytest.mark.unit


def _track(track_id: int, first: int, last: int, cls: TrackClass = TrackClass.PLAYER) -> list[AnnotatedBox]:
    return [AnnotatedBox(frame=f, track_id=track_id, x=10, y=20, w=40, h=100, cls=cls)
            for f in range(first, last + 1)]


def _annotation(boxes: list[AnnotatedBox], tracks: dict[int, TrackAttributes] | None = None) -> ClipAnnotation:
    return ClipAnnotation(clip_id="c", boxes=boxes, tracks=tracks or {})


def test_the_linked_track_joins_the_first_and_keeps_its_attributes() -> None:
    annotation = _annotation(_track(3, 1, 10) + _track(65, 20, 30),
                             {3: TrackAttributes(team="Domusa", jersey="21"),
                              65: TrackAttributes(team="Domusa", jersey="21")})
    out, warnings = apply_links(annotation, [[3, 65]])
    assert {b.track_id for b in out.boxes} == {3}
    assert len(out.boxes) == 21 and sorted(out.tracks) == [3]
    assert out.tracks[3] == TrackAttributes(team="Domusa", jersey="21")
    assert warnings == []


def test_attributes_missing_in_the_first_track_are_completed_from_the_linked_one() -> None:
    annotation = _annotation(_track(3, 1, 5) + _track(65, 8, 9),
                             {3: TrackAttributes(team="Domusa"), 65: TrackAttributes(team="Domusa", jersey="21")})
    out, _ = apply_links(annotation, [[3, 65]])
    assert out.tracks[3] == TrackAttributes(team="Domusa", jersey="21")


def test_contradicting_attributes_keep_the_first_and_warn() -> None:
    annotation = _annotation(_track(3, 1, 5) + _track(65, 8, 9),
                             {3: TrackAttributes(jersey="21"), 65: TrackAttributes(jersey="12")})
    out, warnings = apply_links(annotation, [[3, 65]])
    assert out.tracks[3].jersey == "21"
    assert len(warnings) == 1 and "65" in warnings[0] and "jersey" in warnings[0]


@pytest.mark.parametrize(("boxes", "reason"), [
    (_track(3, 1, 10) + _track(65, 5, 12), "se solapan"),
    (_track(3, 1, 10) + _track(65, 12, 15, TrackClass.REFEREE), "clase"),
])
def test_an_impossible_link_is_skipped_with_a_warning(boxes: list[AnnotatedBox], reason: str) -> None:
    annotation = _annotation(boxes)
    out, warnings = apply_links(annotation, [[3, 65]])
    assert out == annotation
    assert len(warnings) == 1 and reason in warnings[0]


def test_a_missing_first_track_warns_but_a_missing_linked_one_is_already_joined() -> None:
    annotation = _annotation(_track(3, 1, 10))
    assert apply_links(annotation, [[3, 65]]) == (annotation, [])  # re-import after a first join
    out, warnings = apply_links(annotation, [[99, 65]])
    assert out == annotation and "99" in warnings[0]


def test_a_group_joins_several_tracks_and_does_not_mutate_the_input() -> None:
    annotation = _annotation(_track(1, 1, 5) + _track(2, 6, 9) + _track(3, 12, 15))
    before = annotation.model_copy(deep=True)
    out, warnings = apply_links(annotation, [[1, 2, 3]])
    assert {b.track_id for b in out.boxes} == {1} and warnings == []
    assert annotation == before


def test_no_links_is_the_identity() -> None:
    annotation = _annotation(_track(1, 1, 3))
    assert apply_links(annotation, []) == (annotation, [])


@pytest.mark.parametrize("raw", [[[3]], [[3, 3]], [[1, "a"]], {"3": 65}, [[3, 65], [65, 7]]])
def test_malformed_links_are_rejected(raw: object) -> None:
    with pytest.raises(ValueError):
        parse_links(raw)


def test_parse_links_returns_groups_of_ints() -> None:
    assert parse_links([[3, 65], [62, 66]]) == [[3, 65], [62, 66]]
