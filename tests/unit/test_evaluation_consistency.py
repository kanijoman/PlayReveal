"""Unit tests for annotation consistency warnings (playreveal/evaluation/consistency.py)."""

from __future__ import annotations

import pytest

from playreveal.evaluation.annotations import (
    AnnotatedBox,
    ClipAnnotation,
    TrackAttributes,
    TrackClass,
)
from playreveal.evaluation.consistency import annotation_warnings

_P, _R = TrackClass.PLAYER, TrackClass.REFEREE


def _clip(people: dict[int, tuple[TrackClass, TrackAttributes | None]]) -> ClipAnnotation:
    boxes = [AnnotatedBox(frame=1, track_id=t, x=0, y=0, w=10, h=20, cls=cls) for t, (cls, _) in people.items()]
    return ClipAnnotation(clip_id="c1", boxes=boxes,
                          tracks={t: attrs for t, (_, attrs) in people.items() if attrs is not None})


def _team(team: str | None, **fields: str) -> TrackAttributes:
    return TrackAttributes(team=team, **fields)


_CONSISTENT = {
    1: (_P, _team("Zamora", jersey="7")),
    2: (_P, _team("Zamora")),
    3: (_P, _team("B.F. Leon", name="Kati")),
    4: (_R, _team(None, name="Árbitro 1")),
    5: (_R, _team(None, name="Árbitro 2")),
    6: (TrackClass.OTHER_PERSON, None),
    7: (TrackClass.BALL, None),
}


def test_a_consistent_clip_has_no_warnings() -> None:
    assert annotation_warnings(_clip(_CONSISTENT)) == []


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({4: (_R, _team("arbitro", name="Árbitro 1"))}, "árbitro"),  # referees carry no team
        ({8: (_P, _team("Otro"))}, "equipos"),  # a third team among the players
        ({4: (_R, _team(None, name="cabecera"))}, "Árbitro N"),  # a role, not the person
        ({2: (_P, None)}, "sin team"),  # player with no attributes at all
        ({2: (_P, TrackAttributes(jersey="9"))}, "sin team"),
    ],
)
def test_each_inconsistency_is_reported_once_with_its_tracks(
    change: dict[int, tuple[TrackClass, TrackAttributes | None]], expected: str
) -> None:
    warnings = annotation_warnings(_clip({**_CONSISTENT, **change}))
    assert len(warnings) == 1
    assert expected in warnings[0]
    assert str(next(iter(change))) in warnings[0]


@pytest.mark.parametrize("referee", [_team(None), _team(None, name="Árbitro 3")])
def test_an_unnamed_referee_or_a_numbered_one_is_fine(referee: TrackAttributes) -> None:
    assert annotation_warnings(_clip({**_CONSISTENT, 4: (_R, referee)})) == []


def test_other_people_and_the_ball_are_never_checked() -> None:
    noisy = {6: (TrackClass.OTHER_PERSON, _team("???", name="público")), 7: (TrackClass.BALL, _team("x"))}
    assert annotation_warnings(_clip({**_CONSISTENT, **noisy})) == []


def test_several_tracks_with_the_same_problem_are_one_warning() -> None:
    clip = _clip({**_CONSISTENT, 2: (_P, None), 3: (_P, None)})
    (warning,) = annotation_warnings(clip)
    assert "2" in warning and "3" in warning


def test_a_player_with_a_referee_name_is_reported_even_with_a_team() -> None:
    """A name «Árbitro N» only exists for referees: the class (or the name) is wrong."""
    (warning,) = annotation_warnings(_clip({**_CONSISTENT, 2: (_P, _team("Zamora", name="Árbitro 2"))}))
    assert "jugador con nombre de árbitro" in warning and "2" in warning


def test_a_referee_with_a_jersey_is_reported() -> None:
    (warning,) = annotation_warnings(_clip({**_CONSISTENT, 4: (_R, _team(None, name="Árbitro 1", jersey="7"))}))
    assert "árbitro con dorsal" in warning and "4" in warning


@pytest.mark.parametrize(("attrs", "role"), [
    (_team("Zamora"), _P),
    (_team(None, jersey="7"), _P),
    (_team(None, name="Árbitro 1"), _R),
    (_team(None, name="Kati"), None),  # a name alone says nothing
    (_team(None), None),
    (_team("Zamora", name="Árbitro 1"), None),  # contradictory evidence
])
def test_role_suggested_by_the_attributes(attrs: TrackAttributes, role: TrackClass | None) -> None:
    from playreveal.evaluation.consistency import role_from_attributes

    assert role_from_attributes(attrs) == role
