"""Unit tests for annotation consistency warnings (playreveal/evaluation/consistency.py)."""

from __future__ import annotations

import pytest

from playreveal.evaluation.annotations import (
    AnnotatedBox,
    ClipAnnotation,
    Segment,
    SegmentKind,
    TrackAttributes,
    TrackClass,
)
from playreveal.evaluation.consistency import (
    annotation_warnings,
    crowd_warnings,
    identity_warnings,
    live_view,
)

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


def _boxes(track_id: int, cls: TrackClass, frames: range, x: float = 0.0) -> list[AnnotatedBox]:
    return [AnnotatedBox(frame=f, track_id=track_id, x=x, y=0, w=40, h=100, cls=cls) for f in frames]


class TestCrowd:
    def test_frames_over_the_limit_are_reported_with_their_tracks(self) -> None:
        from playreveal.evaluation.consistency import crowd_warnings

        boxes = (_boxes(1, _R, range(1, 101), 0) + _boxes(2, _R, range(1, 101), 100)
                 + _boxes(3, _R, range(41, 61), 200))
        (warning,) = crowd_warnings(ClipAnnotation(clip_id="c", boxes=boxes), limits={_R: 2})
        assert "más de 2 árbitros" in warning and "CVAT 40-59" in warning  # CVAT numbers frames from 0
        assert "3 a la vez" in warning and "tracks 1, 2, 3" in warning

    def test_no_warning_up_to_the_limit(self) -> None:
        from playreveal.evaluation.consistency import crowd_warnings

        boxes = _boxes(1, _R, range(1, 20), 0) + _boxes(2, _R, range(1, 20), 100)
        assert crowd_warnings(ClipAnnotation(clip_id="c", boxes=boxes), limits={_R: 2}) == []

    def test_separate_stretches_are_separate_ranges(self) -> None:
        from playreveal.evaluation.consistency import crowd_warnings

        boxes = (_boxes(1, _R, range(1, 101), 0) + _boxes(2, _R, range(1, 101), 100)
                 + _boxes(3, _R, [11, 12, 13, 71, 72], 200))
        (warning,) = crowd_warnings(ClipAnnotation(clip_id="c", boxes=boxes), limits={_R: 2})
        assert "CVAT 10-12, 70-71" in warning

    def test_each_class_has_its_own_limit_and_other_classes_are_not_counted(self) -> None:
        from playreveal.evaluation.consistency import crowd_warnings

        players = [b for i in range(11) for b in _boxes(i, _P, range(1, 10), 100 * i)]
        referees = _boxes(50, _R, range(1, 10), 5000)
        warnings = crowd_warnings(ClipAnnotation(clip_id="c", boxes=players + referees),
                                  limits={_R: 3, _P: 10})
        assert len(warnings) == 1 and "11 jugadores".replace("11 jugadores", "jugadores") in warnings[0]
        assert "11 a la vez" in warnings[0]


    def test_two_balls_in_a_frame_are_reported_with_frames_and_ids(self) -> None:
        """#131: the ground truth keeps one ball per frame; a second one is the cart ball or a duplicate."""
        from playreveal.evaluation.consistency import crowd_warnings

        boxes = (_boxes(11, TrackClass.BALL, range(1, 11), 0)
                 + _boxes(25, TrackClass.BALL, range(4, 7), 300))
        (warning,) = crowd_warnings(ClipAnnotation(clip_id="c", boxes=boxes), limits={TrackClass.BALL: 1})
        assert "más de 1 balón" in warning and "CVAT 3-5" in warning and "tracks 11, 25" in warning


class TestDuplicateBoxes:
    def test_two_people_with_almost_the_same_box_for_several_frames_are_reported(self) -> None:
        from playreveal.evaluation.consistency import duplicate_warnings

        boxes = _boxes(7, _P, range(10, 31), 0) + _boxes(9, _R, range(10, 31), 2)
        (warning,) = duplicate_warnings(ClipAnnotation(clip_id="c", boxes=boxes), iou_threshold=0.7, min_frames=3, min_share=0.5)
        assert "tracks 7 y 9" in warning and "CVAT 9-29" in warning

    def test_neighbours_and_brief_overlaps_are_not_duplicates(self) -> None:
        from playreveal.evaluation.consistency import duplicate_warnings

        apart = _boxes(1, _P, range(1, 30), 0) + _boxes(2, _P, range(1, 30), 25)  # IoU well under 0.7
        brief = _boxes(3, _P, range(1, 30), 300) + _boxes(4, _P, range(1, 3), 301)
        assert duplicate_warnings(ClipAnnotation(clip_id="c", boxes=apart + brief), iou_threshold=0.7, min_frames=3, min_share=0.5) == []

    def test_players_in_contact_with_contradicting_attributes_are_not_duplicates(self) -> None:
        """Two opponents whose boxes overlap in a contest are different people (team/jersey differ)."""
        from playreveal.evaluation.consistency import duplicate_warnings

        boxes = _boxes(1, _P, range(1, 20), 0) + _boxes(2, _P, range(1, 20), 2)
        tracks = {1: TrackAttributes(team="A", jersey="7"), 2: TrackAttributes(team="B", jersey="9")}
        clip = ClipAnnotation(clip_id="c", boxes=boxes, tracks=tracks)
        assert duplicate_warnings(clip, iou_threshold=0.7, min_frames=3, min_share=0.5) == []
        same_team_unknown = ClipAnnotation(clip_id="c", boxes=boxes, tracks={1: TrackAttributes(team="A")})
        assert len(duplicate_warnings(same_team_unknown, iou_threshold=0.7, min_frames=3, min_share=0.5)) == 1

    def test_the_ball_and_hoops_are_not_people(self) -> None:
        from playreveal.evaluation.consistency import duplicate_warnings

        boxes = _boxes(1, TrackClass.BALL, range(1, 20)) + _boxes(2, TrackClass.BALL, range(1, 20), 1)
        assert duplicate_warnings(ClipAnnotation(clip_id="c", boxes=boxes), iou_threshold=0.7, min_frames=3, min_share=0.5) == []


class TestOcclusionIsNotADuplicate:
    """#154: two players who overlap for a few frames in an occlusion and then separate are two
    people (zamora-domusa-1, bench frames 225-229); a duplicate coincides while both exist."""

    @staticmethod
    def _walk(track_id: int, frames: range, x_of) -> list[AnnotatedBox]:  # type: ignore[no-untyped-def]
        return [AnnotatedBox(frame=f, track_id=track_id, x=x_of(f), y=0, w=40, h=100, cls=_P) for f in frames]

    def test_a_brief_overlap_between_two_tracks_that_separate_is_not_reported_regression(self) -> None:
        from playreveal.evaluation.consistency import duplicate_warnings

        boxes = (self._walk(5, range(1, 61), lambda f: 0.0)
                 + self._walk(11, range(1, 61), lambda f: 2.0 if 25 <= f <= 29 else 300.0))
        clip = ClipAnnotation(clip_id="c", boxes=boxes)
        assert duplicate_warnings(clip, iou_threshold=0.7, min_frames=3, min_share=0.5) == []

    def test_a_box_that_shadows_a_track_for_all_the_frames_they_share_is_reported(self) -> None:
        from playreveal.evaluation.consistency import duplicate_warnings

        # The duplicate only exists in frames 20-40 of a track that lives 1-100: all its frames coincide.
        boxes = self._walk(5, range(1, 101), lambda f: 0.0) + self._walk(11, range(20, 41), lambda f: 2.0)
        (warning,) = duplicate_warnings(ClipAnnotation(clip_id="c", boxes=boxes),
                                        iou_threshold=0.7, min_frames=3, min_share=0.5)
        assert "tracks 5 y 11" in warning and "CVAT 19-39" in warning

    def test_the_share_decides_at_its_threshold(self) -> None:
        from playreveal.evaluation.consistency import duplicate_warnings

        boxes = (self._walk(5, range(1, 21), lambda f: 0.0)
                 + self._walk(11, range(1, 21), lambda f: 2.0 if f <= 10 else 300.0))  # coincide in half
        clip = ClipAnnotation(clip_id="c", boxes=boxes)
        assert len(duplicate_warnings(clip, iou_threshold=0.7, min_frames=3, min_share=0.5)) == 1
        assert duplicate_warnings(clip, iou_threshold=0.7, min_frames=3, min_share=0.6) == []


class TestLiveView:
    """Warnings about people are for the live play: replays and wipes are not annotated (#94)."""

    @staticmethod
    def _annotation(segments: list[Segment]) -> ClipAnnotation:
        boxes = [AnnotatedBox(frame=f, track_id=1, x=0, y=0, w=10, h=20, cls=TrackClass.PLAYER) for f in (1, 2, 3)]
        boxes += [AnnotatedBox(frame=f, track_id=2, x=0, y=0, w=10, h=20, cls=TrackClass.PLAYER) for f in (3, 4)]
        return ClipAnnotation(clip_id="c", boxes=boxes, tracks={1: TrackAttributes(team="A"),
                                                                 2: TrackAttributes(team="B")},
                              segments=segments)

    def test_without_segments_everything_counts(self) -> None:
        annotation = self._annotation([])
        assert live_view(annotation) == annotation

    def test_only_boxes_and_tracks_of_live_frames_remain(self) -> None:
        live = live_view(self._annotation([Segment(start=1, end=2, kind=SegmentKind.LIVE),
                                           Segment(start=3, end=4, kind=SegmentKind.REPLAY)]))
        assert {b.frame for b in live.boxes} == {1, 2} and sorted(live.tracks) == [1]

    def test_a_replay_only_crowd_raises_no_warning(self) -> None:
        annotation = self._annotation([Segment(start=1, end=2, kind=SegmentKind.LIVE),
                                       Segment(start=3, end=4, kind=SegmentKind.REPLAY)])
        limits = {TrackClass.PLAYER: 1}
        assert crowd_warnings(annotation, limits=limits)  # frame 3 has two players
        assert crowd_warnings(live_view(annotation), limits=limits) == []


class TestUnlinkedIdentity:
    """#125: the same team and jersey (or the same name) on separate tracks is one person that no link joins."""

    @staticmethod
    def _tracks(spec: dict[int, tuple[range, TrackAttributes | None]], cls: TrackClass = _P) -> ClipAnnotation:
        boxes = [AnnotatedBox(frame=f, track_id=t, x=10 * t, y=0, w=10, h=20, cls=cls)
                 for t, (frames, _) in spec.items() for f in frames]
        return ClipAnnotation(clip_id="c1", boxes=boxes,
                              tracks={t: a for t, (_, a) in spec.items() if a is not None})

    def test_the_same_player_on_two_tracks_is_reported_with_the_command_to_link_them(self) -> None:
        domusa = _team("Domusa", jersey="21")
        (warning,) = identity_warnings(self._tracks({3: (range(1, 365), domusa), 61: (range(571, 637), domusa)}))
        assert "3 y 61" in warning and "Domusa" in warning and "21" in warning
        assert "link c1 3:61" in warning

    def test_three_fragments_are_one_group_in_time_order(self) -> None:
        a = _team("A", jersey="7")
        (warning,) = identity_warnings(self._tracks({9: (range(40, 50), a), 2: (range(1, 10), a), 5: (range(20, 30), a)}))
        assert "link c1 2:5:9" in warning

    def test_a_jersey_alone_is_not_an_identity(self) -> None:
        """Both teams have a #7: only team and jersey together name a player."""
        spec = {1: (range(1, 5), _team("A", jersey="7")), 2: (range(8, 12), _team("B", jersey="7"))}
        assert identity_warnings(self._tracks(spec)) == []

    def test_the_same_referee_name_on_two_tracks_is_reported(self) -> None:
        name = _team(None, name="Árbitro 1")
        spec = {4: (range(1, 50), name), 8: (range(80, 90), name)}
        (warning,) = identity_warnings(self._tracks(spec, _R))
        assert "Árbitro 1" in warning and "link c1 4:8" in warning

    def test_one_group_is_reported_once_even_when_team_jersey_and_name_all_match(self) -> None:
        both = _team("A", jersey="7", name="Marta")
        assert len(identity_warnings(self._tracks({1: (range(1, 5), both), 2: (range(8, 12), both)}))) == 1

    def test_tracks_that_share_frames_cannot_be_one_person_and_say_so(self) -> None:
        a = _team("A", jersey="7")
        (warning,) = identity_warnings(self._tracks({1: (range(1, 10), a), 2: (range(5, 15), a)}))
        assert "a la vez" in warning and "link" not in warning

    def test_a_name_on_two_tracks_of_different_teams_is_not_a_link_to_recommend(self) -> None:
        """Review of #142: `link` refuses tracks whose team differs, so the warning cannot tell the person to run
        it; it says which attribute contradicts instead."""
        spec = {3: (range(1, 5), _team("A", name="Alex")), 7: (range(8, 12), _team("B", name="Alex"))}
        (warning,) = identity_warnings(self._tracks(spec))
        assert "3 y 7" in warning and "team distinto" in warning and "link" not in warning

    def test_the_fragments_that_do_agree_keep_the_link_advice(self) -> None:
        spec = {1: (range(1, 5), _team("A", name="Alex")), 2: (range(8, 12), _team("A", name="Alex")),
                3: (range(15, 19), _team("B", name="Alex"))}
        warnings = identity_warnings(self._tracks(spec))
        assert len(warnings) == 2
        assert any("link c1 1:2" in w for w in warnings)
        assert any("team distinto" in w and "link" not in w for w in warnings)

    def test_a_player_and_a_referee_with_the_same_name_are_not_one_person_to_link(self) -> None:
        boxes = [AnnotatedBox(frame=f, track_id=1, x=10, y=0, w=10, h=20, cls=_P) for f in range(1, 5)]
        boxes += [AnnotatedBox(frame=f, track_id=2, x=20, y=0, w=10, h=20, cls=_R) for f in range(8, 12)]
        annotation = ClipAnnotation(clip_id="c1", boxes=boxes,
                                    tracks={1: _team(None, name="Marta"), 2: _team(None, name="Marta")})
        (warning,) = identity_warnings(annotation)
        assert "clase distinta" in warning and "link" not in warning

    def test_different_people_and_unknown_attributes_raise_nothing(self) -> None:
        spec = {1: (range(1, 5), _team("A", jersey="7")), 2: (range(8, 12), _team("A", jersey="8")),
                3: (range(1, 5), None), 4: (range(8, 12), _team("A"))}
        assert identity_warnings(self._tracks(spec)) == []

    def test_other_people_and_the_ball_are_never_identities(self) -> None:
        a = _team("A", jersey="7")
        spec = {1: (range(1, 5), a), 2: (range(8, 12), a)}
        assert identity_warnings(self._tracks(spec, TrackClass.OTHER_PERSON)) == []
