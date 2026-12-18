"""Unit tests for bench annotations (playreveal/evaluation/annotations.py)."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from playreveal.evaluation.annotations import (
    AnnotatedBox,
    AnnotatedEvent,
    ClipAnnotation,
    ClockReading,
    Segment,
    SegmentKind,
    TrackAttributes,
    TrackClass,
    load_annotation,
    save_annotation,
)

pytestmark = pytest.mark.unit


def _box(frame: int = 1, track_id: int = 1, cls: TrackClass = TrackClass.PLAYER) -> AnnotatedBox:
    return AnnotatedBox(frame=frame, track_id=track_id, x=10, y=20, w=30, h=60, cls=cls)


def _annotation(**overrides: object) -> ClipAnnotation:
    fields: dict[str, object] = {
        "clip_id": "g1-c1",
        "boxes": [_box(1, 1), _box(2, 1), _box(1, 7, TrackClass.BALL)],
        "tracks": {1: TrackAttributes(team="A", jersey="35")},
        "keypoints": {1: {"m_c": (640.0, 360.0), "cc_t": (640.0, 300.0)}},
        "segments": [
            Segment(start=1, end=5, kind=SegmentKind.LIVE),
            Segment(start=6, end=8, kind=SegmentKind.TRANSITION),
            Segment(start=9, end=10, kind=SegmentKind.REPLAY),
        ],
        "events": [AnnotatedEvent(frame=4, kind="shot")],
        "clock": [ClockReading(frame=2, period=1, clock_s=319.0, home=5, away=6)],
    }
    fields.update(overrides)
    return ClipAnnotation.model_validate(fields)


class TestRoundTrip:
    def test_save_then_load_returns_the_same_annotation(self, tmp_path: Path) -> None:
        annotation = _annotation()
        save_annotation(annotation, tmp_path)
        assert load_annotation(tmp_path, clip_id="g1-c1", n_frames=10) == annotation

    def test_tracks_file_is_mot_with_one_based_frames(self, tmp_path: Path) -> None:
        save_annotation(_annotation(), tmp_path)
        first = (tmp_path / "tracks.txt").read_text(encoding="utf-8").splitlines()[0].split(",")
        assert first[:2] == ["1", "1"]
        assert int(first[7]) == TrackClass.PLAYER

    def test_missing_optional_files_load_as_empty(self, tmp_path: Path) -> None:
        save_annotation(_annotation(), tmp_path)
        for name in ("tracks.json", "keypoints.json", "segments.json", "events.json", "clock.json"):
            (tmp_path / name).unlink()
        loaded = load_annotation(tmp_path, clip_id="g1-c1", n_frames=10)
        assert loaded.tracks == {} and loaded.keypoints == {}
        assert loaded.segments == [] and loaded.events == [] and loaded.clock == []
        assert len(loaded.boxes) == 3

    def test_missing_directory_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_annotation(tmp_path / "absent", clip_id="x", n_frames=10)


class TestValidation:
    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            ({"keypoints": {1: {"not_a_landmark": (1.0, 1.0)}}}, "not_a_landmark"),
            ({"tracks": {99: TrackAttributes()}}, "99"),
            ({"boxes": [_box(1, 1), _box(2, 1, TrackClass.REFEREE)]}, "class"),
            ({"boxes": [_box(1, 1), _box(1, 1)]}, "two boxes"),  # #130: one id twice in a frame
            (
                {"segments": [
                    Segment(start=1, end=5, kind=SegmentKind.LIVE),
                    Segment(start=5, end=6, kind=SegmentKind.REPLAY),
                ]},
                "overlap",
            ),
        ],
    )
    def test_inconsistent_annotation_is_rejected(
        self, overrides: dict[str, object], message: str
    ) -> None:
        with pytest.raises(ValidationError, match=message):
            _annotation(**overrides)

    def test_segment_end_before_start_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Segment(start=5, end=4, kind=SegmentKind.LIVE)

    def test_frames_are_one_based(self) -> None:
        with pytest.raises(ValidationError):
            AnnotatedEvent(frame=0, kind="shot")

    @pytest.mark.parametrize(
        "overrides",
        [
            {"events": [AnnotatedEvent(frame=11, kind="shot")]},
            {"boxes": [_box(11, 1)]},
            {"keypoints": {11: {"m_c": (1.0, 1.0)}}},
            {"segments": [Segment(start=9, end=11, kind=SegmentKind.LIVE)]},
            {"clock": [ClockReading(frame=11, period=1, clock_s=300.0)]},
        ],
    )
    def test_frames_beyond_the_clip_are_rejected_on_load(
        self, tmp_path: Path, overrides: dict[str, object]
    ) -> None:
        save_annotation(_annotation(**overrides), tmp_path)
        with pytest.raises(ValueError, match="frame"):
            load_annotation(tmp_path, clip_id="g1-c1", n_frames=10)

    def test_frame_of_segment_kind_lookup(self) -> None:
        annotation = _annotation()
        assert annotation.segment_kind(3) == SegmentKind.LIVE
        assert annotation.segment_kind(9) == SegmentKind.REPLAY
        assert annotation.segment_kind(42) is None


class TestSegmentCoverage:
    """#129: the declared segments must cover the clip, or what is not marked silently stops counting."""

    @pytest.mark.parametrize(
        ("segments", "gaps"),
        [
            ([Segment(start=1, end=5, kind=SegmentKind.LIVE), Segment(start=9, end=10, kind=SegmentKind.REPLAY)], "6-8"),
            ([Segment(start=4, end=6, kind=SegmentKind.REPLAY)], "1-3, 7-10"),  # only the replay marked: the natural thing
            ([Segment(start=1, end=8, kind=SegmentKind.LIVE)], "9-10"),
        ],
    )
    def test_segments_that_leave_frames_out_are_rejected_on_load(
        self, tmp_path: Path, segments: list[Segment], gaps: str
    ) -> None:
        save_annotation(_annotation(segments=segments), tmp_path)
        with pytest.raises(ValueError, match=gaps):
            load_annotation(tmp_path, clip_id="g1-c1", n_frames=10)

    def test_without_segments_there_is_nothing_to_cover(self, tmp_path: Path) -> None:
        save_annotation(_annotation(segments=[]), tmp_path)
        assert load_annotation(tmp_path, clip_id="g1-c1", n_frames=10).segments == []

    def test_segments_that_cover_the_clip_load(self, tmp_path: Path) -> None:
        save_annotation(_annotation(), tmp_path)
        assert len(load_annotation(tmp_path, clip_id="g1-c1", n_frames=10).segments) == 3


class TestHandEditedPartsAreStrict:
    """#127: a mistyped key in a hand-edited file must fail, not vanish on the next write."""

    @pytest.mark.parametrize(
        ("model", "fields"),
        [
            (Segment, {"start": 1, "end": 2, "kind": "live", "nota": "x"}),
            (AnnotatedEvent, {"frame": 4, "kind": "shot", "team": "Domusa"}),
            (ClockReading, {"frame": 2, "period": 1, "clock_s": 3.0, "shotclock_s": 18.0}),
            (TrackAttributes, {"team": "A", "role": "base"}),
        ],
    )
    def test_unknown_keys_are_rejected(self, model: type, fields: dict[str, object]) -> None:
        with pytest.raises(ValidationError, match="Extra inputs"):
            model.model_validate(fields)


class TestSaving:
    def test_saving_without_the_manual_parts_leaves_them_untouched(self, tmp_path: Path) -> None:
        save_annotation(_annotation(), tmp_path)
        manual = {"segments.json": b'[{"start":1,"end":10,"kind":"live"}]', "events.json": b"[]", "clock.json": b"[]"}
        for name, content in manual.items():
            (tmp_path / name).write_bytes(content)
        save_annotation(_annotation(boxes=[_box(1, 5)], tracks={}), tmp_path, manual=False)
        assert {name: (tmp_path / name).read_bytes() for name in manual} == manual
        assert [b.track_id for b in load_annotation(tmp_path, clip_id="g1-c1", n_frames=10).boxes] == [5]

    def test_a_failed_save_keeps_the_previous_annotation_whole(self, tmp_path: Path) -> None:
        """Regression: tracks.txt was rewritten before tracks.json failed (ids no longer matched)."""
        before = _annotation()
        save_annotation(before, tmp_path)
        broken = _annotation(boxes=[_box(1, 1), _box(4, 1)], tracks={1: TrackAttributes(name="\ud800")})
        with pytest.raises(UnicodeEncodeError):
            save_annotation(broken, tmp_path)
        assert load_annotation(tmp_path, clip_id="g1-c1", n_frames=10) == before


class TestClockReading:
    """The game clock ground truth comes from the arena scoreboard, never from the
    broadcast score graphic (it can lag behind the real clock)."""

    @pytest.mark.parametrize(
        "fields",
        [
            {"frame": 1, "period": 0, "clock_s": 10.0},
            {"frame": 1, "period": 1, "clock_s": -1.0},
            {"frame": 1, "period": 1, "clock_s": 10.0, "shot_clock_s": -0.5},
            {"frame": 1, "period": 1, "clock_s": 10.0, "home": -1},
        ],
    )
    def test_impossible_readings_are_rejected(self, fields: dict[str, object]) -> None:
        with pytest.raises(ValidationError):
            ClockReading.model_validate(fields)

    def test_score_and_shot_clock_are_optional(self) -> None:
        reading = ClockReading(frame=3, period=2, clock_s=0.0)
        assert reading.home is None and reading.away is None and reading.shot_clock_s is None


class TestTrackName:
    """`name` is a free-text identity; `jersey` stays a number so it can match a roster."""

    @pytest.mark.parametrize(
        ("fields", "expected"),
        [
            ({"jersey": "7"}, TrackAttributes(jersey="7")),
            ({"jersey": "Marta Pérez"}, TrackAttributes(name="Marta Pérez")),  # legacy: name typed in jersey
            ({"jersey": "Marta", "name": "Marta Pérez"}, TrackAttributes(jersey="Marta", name="Marta Pérez")),
            ({"jersey": "7", "name": "Marta Pérez"}, TrackAttributes(jersey="7", name="Marta Pérez")),
            ({"name": "Marta Pérez"}, TrackAttributes(name="Marta Pérez")),
            ({"jersey": ""}, TrackAttributes()),
        ],
    )
    def test_a_non_numeric_jersey_is_a_name_written_in_the_wrong_field(
        self, fields: dict[str, str], expected: TrackAttributes
    ) -> None:
        assert TrackAttributes.model_validate(fields) == expected

    def test_name_survives_save_and_load(self, tmp_path: Path) -> None:
        annotation = ClipAnnotation(
            clip_id="c1",
            boxes=[AnnotatedBox(frame=1, track_id=1, x=0, y=0, w=10, h=20, cls=TrackClass.PLAYER)],
            tracks={1: TrackAttributes(team="A", name="Marta Pérez")},
        )
        save_annotation(annotation, tmp_path)
        assert load_annotation(tmp_path, clip_id="c1", n_frames=10).tracks == annotation.tracks
