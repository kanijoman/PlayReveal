"""Unit tests for the CVAT for video 1.1 bridge (playreveal/evaluation/cvat.py)."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

from playreveal.court.landmarks import COURT_LANDMARKS, LANDMARKS_BY_ID
from playreveal.evaluation.annotations import (
    AnnotatedBox,
    ClipAnnotation,
    TrackAttributes,
    TrackClass,
)
from playreveal.evaluation.cvat import (
    annotation_to_cvat_xml,
    court_label_update,
    cvat_labels,
    cvat_xml_to_annotation,
    export_mismatches,
    label_attribute_updates,
)
from playreveal.evaluation.cvat_template import NODE_NAMES, landmark_of

pytestmark = pytest.mark.unit

_N_FRAMES = 20


def _box(frame: int, track_id: int = 3, x: float = 10.0, cls: TrackClass = TrackClass.PLAYER) -> AnnotatedBox:
    return AnnotatedBox(frame=frame, track_id=track_id, x=x, y=20, w=30, h=60, cls=cls)


def _annotation() -> ClipAnnotation:
    return ClipAnnotation(
        clip_id="c1",
        boxes=[_box(1), _box(2, x=12), _box(3, x=14), _box(5, track_id=4, cls=TrackClass.BALL)],
        tracks={3: TrackAttributes(team="A", jersey="35", name="Marta Pérez")},
        keypoints={2: {"m_c": (640.0, 360.0), "cc_t": (640.5, 300.25)}},
    )


class TestRoundTrip:
    def test_export_then_import_preserves_boxes_attributes_and_keypoints(self) -> None:
        annotation = _annotation()
        xml = annotation_to_cvat_xml(annotation, n_frames=_N_FRAMES, width=1280, height=720)
        back = cvat_xml_to_annotation(xml, clip_id="c1", n_frames=_N_FRAMES)
        assert back.boxes == annotation.boxes
        assert back.tracks == annotation.tracks
        assert back.keypoints == annotation.keypoints

    def test_frames_are_zero_based_in_cvat(self) -> None:
        xml = annotation_to_cvat_xml(_annotation(), n_frames=_N_FRAMES, width=1280, height=720)
        root = ET.fromstring(xml)
        player = next(t for t in root.iter("track") if t.get("label") == "player")
        frames = [int(b.get("frame")) for b in player.iter("box") if b.get("outside") == "0"]
        assert frames == [0, 1, 2]
        assert root.findtext("meta/task/size") == str(_N_FRAMES)


def _cvat_xml(boxes: str, labels: str = "") -> str:
    return (
        "<annotations><version>1.1</version><meta><task><size>20</size>"
        f"<labels>{labels}</labels></task></meta>{boxes}</annotations>"
    )


class TestImportFromCvat:
    def test_boxes_between_keyframes_are_linearly_interpolated(self) -> None:
        xml = _cvat_xml(
            '<track id="0" label="player" source="manual">'
            '<box frame="0" keyframe="1" outside="0" occluded="0" xtl="0" ytl="0" xbr="10" ybr="20"/>'
            '<box frame="4" keyframe="1" outside="0" occluded="0" xtl="40" ytl="0" xbr="50" ybr="20"/>'
            '<box frame="5" keyframe="1" outside="1" occluded="0" xtl="40" ytl="0" xbr="50" ybr="20"/>'
            "</track>"
        )
        boxes = cvat_xml_to_annotation(xml, clip_id="c", n_frames=20).boxes
        assert [(b.frame, b.x) for b in boxes] == [(1, 0), (2, 10), (3, 20), (4, 30), (5, 40)]

    def test_track_without_outside_runs_to_the_last_frame(self) -> None:
        xml = _cvat_xml(
            '<track id="0" label="ball"><box frame="17" keyframe="1" outside="0" occluded="0" '
            'xtl="1" ytl="1" xbr="5" ybr="5"/></track>'
        )
        boxes = cvat_xml_to_annotation(xml, clip_id="c", n_frames=20).boxes
        assert [b.frame for b in boxes] == [18, 19, 20]
        assert {b.cls for b in boxes} == {TrackClass.BALL}

    def test_track_can_leave_and_come_back(self) -> None:
        xml = _cvat_xml(
            '<track id="2" label="referee">'
            '<box frame="0" keyframe="1" outside="0" occluded="0" xtl="0" ytl="0" xbr="10" ybr="20"/>'
            '<box frame="1" keyframe="1" outside="1" occluded="0" xtl="0" ytl="0" xbr="10" ybr="20"/>'
            '<box frame="3" keyframe="1" outside="0" occluded="1" xtl="0" ytl="0" xbr="10" ybr="20"/>'
            '<box frame="4" keyframe="1" outside="1" occluded="0" xtl="0" ytl="0" xbr="10" ybr="20"/>'
            "</track>"
        )
        boxes = cvat_xml_to_annotation(xml, clip_id="c", n_frames=20).boxes
        assert [(b.frame, b.visibility) for b in boxes] == [(1, 1.0), (4, 0.0)]

    def test_empty_attributes_mean_unknown(self) -> None:
        xml = _cvat_xml(
            '<track id="0" label="player"><box frame="0" keyframe="1" outside="0" occluded="0" '
            'xtl="0" ytl="0" xbr="10" ybr="20"><attribute name="team"></attribute>'
            '<attribute name="jersey">7</attribute></box>'
            '<box frame="1" keyframe="1" outside="1" occluded="0" xtl="0" ytl="0" xbr="10" ybr="20"/>'
            "</track>"
        )
        tracks = cvat_xml_to_annotation(xml, clip_id="c", n_frames=20).tracks
        assert tracks == {0: TrackAttributes(team=None, jersey="7")}

    def test_free_text_name_without_a_jersey_is_kept(self) -> None:
        xml = _cvat_xml(
            '<track id="0" label="player"><box frame="0" keyframe="1" outside="0" occluded="0" '
            'xtl="0" ytl="0" xbr="10" ybr="20"><attribute name="team">A</attribute>'
            '<attribute name="jersey"></attribute><attribute name="name">Ana M. Ñúñez</attribute></box>'
            '<box frame="1" keyframe="1" outside="1" occluded="0" xtl="0" ytl="0" xbr="10" ybr="20"/>'
            "</track>"
        )
        tracks = cvat_xml_to_annotation(xml, clip_id="c", n_frames=20).tracks
        assert tracks == {0: TrackAttributes(team="A", jersey=None, name="Ana M. Ñúñez")}
        assert tracks[0].name == "Ana M. Ñúñez"

    def test_a_name_typed_in_jersey_before_name_existed_moves_to_name(self) -> None:
        xml = _cvat_xml(
            '<track id="0" label="player"><box frame="0" keyframe="1" outside="0" occluded="0" '
            'xtl="0" ytl="0" xbr="10" ybr="20"><attribute name="jersey">Marta</attribute></box>'
            '<box frame="1" keyframe="1" outside="1" occluded="0" xtl="0" ytl="0" xbr="10" ybr="20"/>'
            "</track>"
        )
        tracks = cvat_xml_to_annotation(xml, clip_id="c", n_frames=20).tracks
        assert tracks == {0: TrackAttributes(jersey=None, name="Marta")}

    def test_unknown_label_is_rejected(self) -> None:
        xml = _cvat_xml('<track id="0" label="car"><box frame="0" keyframe="1" outside="0" '
                        'occluded="0" xtl="0" ytl="0" xbr="1" ybr="1"/></track>')
        with pytest.raises(ValueError, match="car"):
            cvat_xml_to_annotation(xml, clip_id="c", n_frames=20)

    def test_only_keyframe_court_points_are_ground_truth(self) -> None:
        xml = _cvat_xml(
            '<track id="9" label="court">'
            '<skeleton frame="0" keyframe="1" outside="0" z_order="0">'
            '<points label="m_c" keyframe="1" outside="0" occluded="0" points="100.0,200.0"/>'
            '<points label="cc_t" keyframe="1" outside="1" occluded="0" points="0,0"/>'
            "</skeleton>"
            '<skeleton frame="3" keyframe="0" outside="0" z_order="0">'
            '<points label="m_c" keyframe="0" outside="0" occluded="0" points="110.0,200.0"/>'
            "</skeleton></track>"
        )
        assert cvat_xml_to_annotation(xml, clip_id="c", n_frames=20).keypoints == {
            1: {"m_c": (100.0, 200.0)}
        }


def test_labels_cover_every_class_and_landmark() -> None:
    labels = {label["name"]: label for label in cvat_labels()}
    assert {"player", "referee", "ball", "hoop", "other_person", "court"} <= set(labels)
    assert {a["name"] for a in labels["player"]["attributes"]} == {"team", "jersey", "name"}
    court_points = {s["name"] for s in labels["court"]["sublabels"]}
    assert {landmark_of(name) for name in court_points} == set(LANDMARKS_BY_ID)


class TestCourtNodeNames:
    """CVAT shows each court node by a name a person can place (c_bl said nothing); the bench keeps the ids."""

    def test_every_landmark_has_its_own_readable_name(self) -> None:
        names = [NODE_NAMES[lm.id] for lm in COURT_LANDMARKS]
        assert len(set(names)) == len(COURT_LANDMARKS)
        assert not set(names) & set(LANDMARKS_BY_ID)
        assert NODE_NAMES["c_bl"] == "esquina izq. cerca" and NODE_NAMES["m_c"] == "centro"

    def test_the_court_skeleton_and_its_template_use_the_names(self) -> None:
        court = next(lab for lab in cvat_labels() if lab["name"] == "court")
        assert [s["name"] for s in court["sublabels"]] == [NODE_NAMES[lm.id] for lm in COURT_LANDMARKS]
        assert 'data-label-name="centro"' in court["svg"] and 'data-label-name="m_c"' not in court["svg"]

    def test_the_export_names_the_nodes_and_the_import_gives_back_the_ids(self) -> None:
        xml = annotation_to_cvat_xml(_annotation(), n_frames=_N_FRAMES, width=1280, height=720)
        labels = {p.get("label") for p in ET.fromstring(xml).iter("points")}
        assert "centro" in labels and not labels & set(LANDMARKS_BY_ID)
        assert cvat_xml_to_annotation(xml, clip_id="c1", n_frames=_N_FRAMES).keypoints == _annotation().keypoints

    @pytest.mark.parametrize(("label", "landmark"), [
        ("centro", "m_c"), ("triple der. centro", "3p_r_c"), ("m_c", "m_c"), ("otra cosa", None)])
    def test_a_node_label_gives_its_landmark_old_ids_included(self, label: str, landmark: str | None) -> None:
        assert landmark_of(label) == landmark


class TestCourtLabelUpdate:
    """Tasks created with the landmark ids as node names: one patch of the skeleton renames them."""

    _OLD = [(100 + i, lm.id) for i, lm in enumerate(COURT_LANDMARKS)]

    def test_every_node_is_renamed_keeping_its_id_and_the_stored_template(self) -> None:
        update = court_label_update(7, self._OLD, svg="<circle data-label-id='100'/>")
        assert update is not None and update["id"] == 7 and update["svg"] == "<circle data-label-id='100'/>"
        assert update["sublabels"][0] == {"id": 100, "name": "esquina izq. cerca", "type": "points"}
        assert [s["id"] for s in update["sublabels"]] == [i for i, _ in self._OLD]

    def test_a_task_already_renamed_needs_nothing(self) -> None:
        current = [(i, NODE_NAMES[name]) for i, name in self._OLD]
        assert court_label_update(7, current, svg="") is None

    def test_a_node_that_is_not_a_landmark_keeps_its_name(self) -> None:
        update = court_label_update(7, [(1, "c_bl"), (2, "extra")], svg="")
        assert update is not None and update["sublabels"][1] == {"id": 2, "name": "extra", "type": "points"}


def _keyframes(xml: str, label: str = "player") -> list[tuple[int, str]]:
    track = next(t for t in ET.fromstring(xml).iter("track") if t.get("label") == label)
    return [(int(b.get("frame", "-1")), b.get("outside", "")) for b in track.iter("box")]


class TestKeyframeSimplification:
    """SAM boxes are dense; correcting them in CVAT is only practical with sparse keyframes
    that CVAT interpolates, so export keeps the fewest keyframes within a pixel tolerance."""

    def _export(self, boxes: list[AnnotatedBox], tolerance: float) -> str:
        return annotation_to_cvat_xml(ClipAnnotation(clip_id="c1", boxes=boxes), n_frames=_N_FRAMES,
                                      width=1280, height=720, keyframe_tolerance_px=tolerance)

    def test_linear_motion_needs_only_its_end_keyframes(self) -> None:
        boxes = [_box(f, x=10.0 + 2 * f) for f in range(1, 11)]
        xml = self._export(boxes, tolerance=1.0)
        assert _keyframes(xml) == [(0, "0"), (9, "0"), (10, "1")]
        back = cvat_xml_to_annotation(xml, clip_id="c1", n_frames=_N_FRAMES)
        assert [round(b.x, 6) for b in back.boxes] == [b.x for b in boxes]

    def test_a_change_of_direction_keeps_its_keyframe(self) -> None:
        xs = [10, 20, 30, 40, 30, 20]
        xml = self._export([_box(f, x=x) for f, x in enumerate(xs, start=1)], tolerance=1.0)
        assert [f for f, outside in _keyframes(xml) if outside == "0"] == [0, 3, 5]

    def test_imported_boxes_stay_within_the_tolerance(self) -> None:
        xs = [10.0, 10.4, 11.1, 11.3, 12.2, 12.4, 13.5]
        boxes = [_box(f, x=x) for f, x in enumerate(xs, start=1)]
        xml = self._export(boxes, tolerance=0.5)
        back = cvat_xml_to_annotation(xml, clip_id="c1", n_frames=_N_FRAMES)
        assert len(_keyframes(xml)) < len(xs)
        assert max(abs(a.x - b.x) for a, b in zip(back.boxes, boxes, strict=True)) <= 0.5

    def test_gaps_and_visibility_changes_are_kept(self) -> None:
        boxes = [_box(1), _box(2), _box(3).model_copy(update={"visibility": 0.0}), _box(4).model_copy(
            update={"visibility": 0.0}), _box(7), _box(8)]
        xml = self._export(boxes, tolerance=5.0)
        # run ends and both sides of a visibility change stay keyframes
        assert _keyframes(xml) == [(0, "0"), (1, "0"), (2, "0"), (3, "0"), (4, "1"), (6, "0"), (7, "0"), (8, "1")]
        back = cvat_xml_to_annotation(xml, clip_id="c1", n_frames=_N_FRAMES)
        assert [(b.frame, b.visibility) for b in back.boxes] == [(b.frame, b.visibility) for b in boxes]

    def test_zero_tolerance_keeps_every_box_as_a_keyframe(self) -> None:
        boxes = [_box(f, x=10.0 + 2 * f) for f in range(1, 6)]
        assert len(_keyframes(self._export(boxes, tolerance=0.0))) == 6


class TestForcedKeyframeToleranceRegression:
    """A visibility change used to be added after RDP, splitting an already validated
    chord: x = (0, 0, 4, 3) with the change at index 1 rebuilt frame 3 at 1.5 instead of 4
    (2.5 px > 2 px). Fix: RDP runs within each sub-run between visibility changes."""

    def test_interpolation_error_stays_within_tolerance(self) -> None:
        boxes = [_box(f, x=x) for f, x in enumerate((0.0, 0.0, 4.0, 3.0), start=1)]
        boxes = [boxes[0]] + [b.model_copy(update={"visibility": 0.0}) for b in boxes[1:]]
        xml = annotation_to_cvat_xml(ClipAnnotation(clip_id="c1", boxes=boxes), n_frames=_N_FRAMES,
                                     width=1280, height=720, keyframe_tolerance_px=2.0)
        back = cvat_xml_to_annotation(xml, clip_id="c1", n_frames=_N_FRAMES)
        assert max(abs(a.x - b.x) for a, b in zip(back.boxes, boxes, strict=True)) <= 2.0


class TestLabelAttributeUpdates:
    """Tasks keep the labels they were created with: this is what an old task lacks."""

    _LEGACY = [(1, "player", ["team", "jersey"]), (2, "referee", ["team", "jersey"]),
               (5, "other_person", []), (9, "ball", []), (10, "court", [])]

    def test_an_old_task_only_lacks_the_new_attribute_on_people(self) -> None:
        updates = label_attribute_updates(self._LEGACY)
        assert [(u["id"], [a["name"] for a in u["attributes"]]) for u in updates] == [
            (1, ["name"]), (2, ["name"])]
        wanted = next(a for a in next(lab for lab in cvat_labels() if lab["name"] == "player")["attributes"]
                      if a["name"] == "name")
        assert updates[0]["attributes"] == [wanted]

    def test_a_task_that_is_up_to_date_needs_nothing(self) -> None:
        current = [(i, lab["name"], [a["name"] for a in lab.get("attributes", [])])
                   for i, lab in enumerate(cvat_labels(), start=1)]
        assert label_attribute_updates(current) == []

    def test_labels_the_task_does_not_have_are_not_created(self) -> None:
        assert label_attribute_updates([(1, "player", ["team", "jersey", "name"])]) == []


def _task_xml(*, name: str | None = "c1", size: int | None = 20, width: int = 1280, height: int = 720,
              tracks: str = "") -> str:
    declared = (f"<name>{name}</name>" if name else "") + (f"<size>{size}</size>" if size else "")
    return (f"<annotations><version>1.1</version><meta><task>{declared}<mode>interpolation</mode>"
            f"<original_size><width>{width}</width><height>{height}</height></original_size></task></meta>"
            f"{tracks}</annotations>")


class TestExportBelongsToTheClip:
    """#128: an export of another clip, or a longer one, must not replace a reviewed annotation."""

    @staticmethod
    def _mismatches(xml: str) -> list[str]:
        return export_mismatches(xml, clip_id="c1", n_frames=20, width=1280, height=720)

    def test_a_matching_export_has_no_mismatch(self) -> None:
        assert self._mismatches(_task_xml()) == []

    @pytest.mark.parametrize(
        ("fields", "mentions"),
        [
            ({"name": "zamora-domusa-1"}, ("zamora-domusa-1", "c1")),
            ({"size": 30}, ("30", "20")),
            ({"width": 640, "height": 360}, ("640", "1280")),
        ],
    )
    def test_each_declared_difference_is_reported(self, fields: dict[str, object], mentions: tuple[str, ...]) -> None:
        (problem,) = self._mismatches(_task_xml(**fields))
        assert all(text in problem for text in mentions)

    def test_what_the_file_does_not_declare_is_not_checked(self) -> None:
        """The XML of `annotation_to_cvat_xml` has no task name; a bare file has no meta at all."""
        assert self._mismatches(_task_xml(name=None, size=None)) == []
        assert self._mismatches("<annotations><version>1.1</version></annotations>") == []


class TestKeyframesBeyondTheClip:
    @staticmethod
    def _track(*boxes: str) -> str:
        return '<track id="7" label="player">' + "".join(boxes) + "</track>"

    @staticmethod
    def _key(frame: int, *, outside: int = 0) -> str:
        return (f'<box frame="{frame}" keyframe="1" outside="{outside}" occluded="0" '
                'xtl="0" ytl="0" xbr="10" ybr="20"/>')

    def test_a_keyframe_past_the_last_frame_is_an_error_not_a_silent_cut(self) -> None:
        """Regression: boxes past `n_frames` were dropped and the import still exited with 0."""
        xml = _task_xml(tracks=self._track(self._key(15), self._key(25)))
        with pytest.raises(ValueError, match=r"track 7.*frame 25.*20 frames"):
            cvat_xml_to_annotation(xml, clip_id="c1", n_frames=20)

    def test_the_closing_keyframe_right_after_the_last_frame_only_closes_the_track(self) -> None:
        xml = _task_xml(tracks=self._track(self._key(15), self._key(20, outside=1)))
        boxes = cvat_xml_to_annotation(xml, clip_id="c1", n_frames=20).boxes
        assert [b.frame for b in boxes] == [16, 17, 18, 19, 20]

    def test_a_closing_keyframe_far_beyond_the_clip_is_an_error_too_regression(self) -> None:
        """Review of #142: the closure was dropped before the check, so a box visible from frame 0 and closed at
        frame 9 imported as 1..6 in a clip of 6 without a word (an export of a longer video, with the size check
        skipped by --force)."""
        xml = _task_xml(tracks=self._track(self._key(0), self._key(9, outside=1)))
        with pytest.raises(ValueError, match=r"track 7.*frame 9.*6 frames"):
            cvat_xml_to_annotation(xml, clip_id="c1", n_frames=6)
