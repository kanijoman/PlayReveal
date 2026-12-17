"""Unit tests for identity links between tracks of one person (playreveal/evaluation/links.py, #91, #125)."""

from __future__ import annotations

import pytest

from playreveal.evaluation.annotations import (
    AnnotatedBox,
    ClipAnnotation,
    TrackAttributes,
    TrackClass,
)
from playreveal.evaluation.links import Links, add_group, apply_links, join_tracks, parse_links

pytestmark = pytest.mark.unit


def _track(track_id: int, first: int, last: int, cls: TrackClass = TrackClass.PLAYER, x: float = 10.0) -> list[AnnotatedBox]:
    """A track whose boxes start at *x* (so that two tracks never look alike)."""
    return [AnnotatedBox(frame=f, track_id=track_id, x=x, y=20, w=40, h=100, cls=cls)
            for f in range(first, last + 1)]


def _annotation(boxes: list[AnnotatedBox], tracks: dict[int, TrackAttributes] | None = None) -> ClipAnnotation:
    return ClipAnnotation(clip_id="c", boxes=boxes, tracks=tracks or {})


def _linked(annotation: ClipAnnotation, *groups: list[int]) -> Links:
    """Links declared against *annotation*: each group's tracks get the signature they have there."""
    links = Links()
    for ids in groups:
        links, _ = add_group(links, ids, annotation)
    return links


def _cvat_renumbered(boxes: list[AnnotatedBox], order: list[int]) -> list[AnnotatedBox]:
    """What a fresh CVAT export does: the tracks, in *order* (old ids), numbered 0..N-1."""
    new_id = {old: position for position, old in enumerate(order)}
    return [b.model_copy(update={"track_id": new_id[b.track_id]}) for b in boxes if b.track_id in new_id]


def test_the_linked_track_joins_the_first_and_keeps_its_attributes() -> None:
    annotation = _annotation(_track(3, 1, 10) + _track(65, 20, 30, x=30),
                             {3: TrackAttributes(team="Domusa", jersey="21"),
                              65: TrackAttributes(team="Domusa", jersey="21")})
    out, links, warnings = apply_links(annotation, _linked(annotation, [3, 65]))
    assert {b.track_id for b in out.boxes} == {3}
    assert len(out.boxes) == 21 and sorted(out.tracks) == [3]
    assert out.tracks[3] == TrackAttributes(team="Domusa", jersey="21")
    assert warnings == [] and links.groups == ((3, 65),)


def test_attributes_missing_in_the_first_track_are_completed_from_the_linked_one() -> None:
    annotation = _annotation(_track(3, 1, 5) + _track(65, 8, 9, x=30),
                             {3: TrackAttributes(team="Domusa"), 65: TrackAttributes(team="Domusa", jersey="21")})
    out, _, warnings = apply_links(annotation, _linked(annotation, [3, 65]))
    assert out.tracks[3] == TrackAttributes(team="Domusa", jersey="21") and warnings == []


@pytest.mark.parametrize(("boxes", "attributes", "reason"), [
    (_track(3, 1, 10) + _track(65, 5, 12, x=30), {}, "se solapan"),
    (_track(3, 1, 10) + _track(65, 12, 15, TrackClass.REFEREE, x=30), {}, "clase"),
    # Regression (#125): the docstring promised it and the code joined them, keeping the first.
    (_track(3, 1, 5) + _track(65, 8, 9, x=30),
     {3: TrackAttributes(jersey="21"), 65: TrackAttributes(jersey="12")}, "jersey"),
])
def test_an_impossible_link_is_skipped_with_a_warning(
        boxes: list[AnnotatedBox], attributes: dict[int, TrackAttributes], reason: str) -> None:
    annotation = _annotation(boxes, attributes)
    out, _, warnings = apply_links(annotation, _linked(annotation, [3, 65]))
    assert out == annotation
    assert len(warnings) == 1 and reason in warnings[0] and "65" in warnings[0]


def test_a_contradicting_attribute_names_both_values() -> None:
    annotation = _annotation(_track(3, 1, 5) + _track(65, 8, 9, x=30),
                             {3: TrackAttributes(jersey="21"), 65: TrackAttributes(jersey="12")})
    (warning,) = apply_links(annotation, _linked(annotation, [3, 65]))[2]
    assert "'21'" in warning and "'12'" in warning


class TestTracksThatAreNotThere:
    """Regression (#125): a track missing from a fresh export used to be skipped as «already joined»."""

    def test_a_missing_linked_track_warns(self) -> None:
        annotation = _annotation(_track(3, 1, 10))
        out, _, warnings = apply_links(annotation, Links(groups=((3, 65),)))
        assert out == annotation
        assert len(warnings) == 1 and "65" in warnings[0] and "no existe" in warnings[0]

    def test_a_missing_first_track_ignores_the_whole_link(self) -> None:
        annotation = _annotation(_track(3, 1, 10))
        out, _, warnings = apply_links(annotation, Links(groups=((99, 3),)))
        assert out == annotation and len(warnings) == 1 and "99" in warnings[0]

    def test_joining_an_absent_track_by_id_warns_too(self) -> None:
        annotation = _annotation(_track(3, 1, 10))
        out, warnings = join_tracks(annotation, 3, [65])
        assert out == annotation and "65" in warnings[0]


class TestCvatRenumbersTheTracks:
    """#125: CVAT numbers the tracks 0..N-1 on every export, so deleting one shifts the ids after it."""

    @staticmethod
    def _before() -> ClipAnnotation:
        boxes = _track(0, 1, 40, x=5) + _track(1, 1, 40, x=15) + _track(2, 1, 5, x=25) + _track(3, 20, 40, x=35)
        return _annotation(boxes, {2: TrackAttributes(team="D", jersey="21"), 3: TrackAttributes(team="D", jersey="21")})

    def test_the_link_follows_its_tracks_when_a_track_before_them_is_deleted(self) -> None:
        before = self._before()
        links = _linked(before, [2, 3])
        after = _annotation(_cvat_renumbered(before.boxes, [0, 2, 3]),  # track 1 deleted in CVAT: 2 -> 1, 3 -> 2
                            {1: before.tracks[2], 2: before.tracks[3]})
        out, refreshed, warnings = apply_links(after, links)
        assert warnings == []
        assert {b.track_id for b in out.boxes} == {0, 1}
        joined = [b for b in out.boxes if b.track_id == 1]
        assert sorted({b.x for b in joined}) == [25.0, 35.0]  # the old 2 and the old 3, not whatever holds id 3 now
        assert refreshed.groups == ((1, 2),) and set(refreshed.signatures) == {1, 2}

    def test_a_track_whose_first_box_was_edited_is_reported_and_not_joined(self) -> None:
        before = self._before()
        links = _linked(before, [2, 3])
        edited = [b.model_copy(update={"x": 99.0}) if b.track_id == 3 and b.frame == 20 else b for b in before.boxes]
        out, refreshed, warnings = apply_links(_annotation(edited), links)
        assert {b.track_id for b in out.boxes} == {0, 1, 2, 3}
        assert len(warnings) == 1 and "empiece como el 3" in warnings[0]
        assert refreshed == links  # what could not be resolved is kept as it was

    def test_a_deleted_track_is_reported_and_not_replaced_by_its_old_id(self) -> None:
        before = self._before()
        links = _linked(before, [2, 3])
        after = _annotation(_cvat_renumbered(before.boxes, [0, 1, 2]))  # old 3 deleted; id 3 is free
        out, _, warnings = apply_links(after, links)
        assert {b.track_id for b in out.boxes} == {0, 1, 2}
        assert len(warnings) == 1 and "3" in warnings[0]

    def test_two_identical_tracks_are_ambiguous(self) -> None:
        before = _annotation(_track(0, 1, 5) + _track(1, 7, 9, x=30))
        links = _linked(before, [0, 1])
        clones = _annotation(_track(4, 7, 9, x=30) + _track(5, 7, 9, x=30) + _track(0, 1, 5))
        out, _, warnings = apply_links(clones, links)
        assert {b.track_id for b in out.boxes} == {0, 4, 5}
        assert len(warnings) == 1 and "idénticos" in warnings[0]

    def test_an_identical_track_makes_the_link_ambiguous_even_if_the_stored_id_is_still_there(self) -> None:
        """Review of #142: with two tracks alike, the stored id may point at the wrong one after a renumbering."""
        before = _annotation(_track(0, 1, 5) + _track(1, 7, 9, x=30))
        links = _linked(before, [0, 1])
        with_clone = _annotation(_track(0, 1, 5) + _track(1, 7, 9, x=30) + _track(2, 7, 9, x=30))
        out, _, warnings = apply_links(with_clone, links)
        assert len(warnings) == 1 and "idénticos" in warnings[0]
        assert {b.track_id for b in out.boxes} == {0, 1, 2}

    def test_a_clone_is_not_joined_in_place_of_the_track_after_a_renumbering_regression(self) -> None:
        """A and B start alike; the link is A+C (A has id 1). Deleting X renumbers A=0, B=1, C=2: the stored
        id 1 now names B. It used to be accepted because it was among the candidates: B joined C, no warning."""
        before = _annotation(_track(0, 1, 3, x=5) + _track(1, 1, 2, x=20) + _track(2, 1, 2, x=20) + _track(3, 5, 6, x=60))
        links = _linked(before, [1, 3])
        after = _annotation(_cvat_renumbered(before.boxes, [1, 2, 3]))
        out, _, warnings = apply_links(after, links)
        assert {b.track_id for b in out.boxes} == {0, 1, 2}  # nothing joined
        assert len(warnings) == 1 and "idénticos" in warnings[0]


class TestAddGroup:
    def test_a_new_group_gets_the_signature_of_each_track(self) -> None:
        annotation = _annotation(_track(3, 1, 5) + _track(65, 8, 9, x=30))
        links, new = add_group(Links(), [3, 65], annotation)
        assert links.groups == ((3, 65),) and new == [65]
        assert links.signatures[65] == (1, 8, 30.0, 20.0, 40.0, 100.0)

    def test_an_existing_group_is_extended_and_keeps_its_signatures(self) -> None:
        annotation = _annotation(_track(3, 1, 5) + _track(65, 8, 9, x=30) + _track(70, 12, 14, x=50))
        first, _ = add_group(Links(), [3, 65], annotation)
        extended, new = add_group(first, [3, 70], annotation)
        assert extended.groups == ((3, 65, 70),) and new == [70]
        assert extended.signatures[65] == first.signatures[65]

    def test_re_adding_a_joined_pair_changes_nothing(self) -> None:
        """65 no longer exists in the bench annotation once joined; asking again must not fail."""
        annotation = _annotation(_track(3, 1, 5) + _track(65, 8, 9, x=30))
        links, _ = add_group(Links(), [3, 65], annotation)
        joined, _, _ = apply_links(annotation, links)
        again, new = add_group(links, [3, 65], joined)
        assert again == links and new == []

    def test_a_track_that_does_not_exist_is_rejected(self) -> None:
        annotation = _annotation(_track(3, 1, 5))
        with pytest.raises(ValueError, match="65"):
            add_group(Links(), [3, 65], annotation)

    def test_before_the_first_import_there_are_no_signatures_and_nothing_to_join(self) -> None:
        links, apart = add_group(Links(), [3, 65], None)
        assert links == Links(groups=((3, 65),)) and apart == []

    def test_asking_again_for_a_link_the_import_left_apart_repairs_it(self) -> None:
        """Review of #142: the first box of 65 was edited in CVAT, so the import left both tracks apart and said
        so. Repeating `link` must refresh the signature and give the tracks to join, not print the same listing."""
        before = _annotation(_track(3, 1, 5) + _track(65, 8, 9, x=30))
        links, _ = add_group(Links(), [3, 65], before)
        edited = _annotation(_track(3, 1, 5) + _track(65, 8, 9, x=44))
        apart, _, warnings = apply_links(edited, links)
        assert apart == edited and len(warnings) == 1  # left apart, with a warning
        again, to_join = add_group(links, [3, 65], apart)
        assert to_join == [65] and again.signatures[65] == (1, 8, 44.0, 20.0, 40.0, 100.0)
        joined, _ = join_tracks(apart, 3, to_join)
        assert {b.track_id for b in joined.boxes} == {3}
        later, _, later_warnings = apply_links(edited, again)  # the next import finds it by the new signature
        assert later_warnings == [] and {b.track_id for b in later.boxes} == {3}

    def test_the_kept_track_keeps_its_signature_once_another_track_was_joined_into_it(self) -> None:
        """3 starts at frame 8 and 61 (frames 1-5) joined into it: the first box of 3 is now the one of 61, and
        CVAT will export 3 apart again. Adding a third track must not store that box as the signature of 3."""
        annotation = _annotation(_track(3, 8, 9, x=30) + _track(61, 1, 5, x=10) + _track(70, 12, 14, x=50))
        first, _ = add_group(Links(), [3, 61], annotation)
        joined, _, _ = apply_links(annotation, first)
        extended, to_join = add_group(first, [3, 70], joined)
        assert extended.signatures[3] == first.signatures[3] and to_join == [70]

    def test_a_track_cannot_be_in_two_groups(self) -> None:
        annotation = _annotation(_track(1, 1, 3) + _track(2, 5, 6, x=20) + _track(3, 8, 9, x=30))
        links, _ = add_group(Links(), [1, 2], annotation)
        with pytest.raises(ValueError, match="repeats"):
            add_group(links, [3, 2], annotation)


def test_a_group_joins_several_tracks_and_does_not_mutate_the_input() -> None:
    annotation = _annotation(_track(1, 1, 5) + _track(2, 6, 9, x=20) + _track(3, 12, 15, x=30))
    before = annotation.model_copy(deep=True)
    out, _, warnings = apply_links(annotation, _linked(annotation, [1, 2, 3]))
    assert {b.track_id for b in out.boxes} == {1} and warnings == []
    assert annotation == before


def test_no_links_is_the_identity() -> None:
    annotation = _annotation(_track(1, 1, 3))
    assert apply_links(annotation, Links()) == (annotation, Links(), [])


class TestFile:
    @pytest.mark.parametrize("raw", [
        [[3]], [[3, 3]], [[1, "a"]], {"3": 65}, [[3, 65], [65, 7]],
        {"groups": [[3, 65]], "signatures": {"99": [1, 1, 0, 0, 1, 1]}},  # a signature of a track in no group
        {"groups": [[3, 65]], "signatures": {"3": [1, 1, 0]}},  # not six numbers
        {"groups": [[3, 65]], "extra": 1},
    ])
    def test_malformed_links_are_rejected(self, raw: object) -> None:
        with pytest.raises(ValueError):
            parse_links(raw)

    def test_the_older_bare_list_is_still_read(self) -> None:
        assert parse_links([[3, 65], [62, 66]]) == Links(groups=((3, 65), (62, 66)))

    def test_signatures_survive_a_round_trip(self) -> None:
        annotation = _annotation(_track(3, 1, 5) + _track(65, 8, 9, x=30.25))
        links = _linked(annotation, [3, 65])
        assert parse_links(links.to_json()) == links
