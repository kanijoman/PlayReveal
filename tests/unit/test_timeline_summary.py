"""What the report lists of an analysis (playreveal/metrics/summary.py, #118).

Symptom: the page of the report downloaded the timeline, 120 MB for ten minutes of video, and drew a row for every pair
of people in every frame: fifteen thousand a minute.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from playreveal.config import Phase1Config
from playreveal.detection.models import DetectionClass
from playreveal.export.models import (
    EnrichedTrackRecord,
    GameTimeline,
    ProximityRecord,
    Replay,
    TrackSummary,
)
from playreveal.export.track_exporter import TrackExporter
from playreveal.metrics.summary import summarise, summary_of
from tests.unit.test_quality import _make_enriched, _make_timeline

pytestmark = pytest.mark.unit

_GAP_S = Phase1Config().proximity_max_gap_s


def _seen(track: int, frames: range, speed: float | None = 2.0, **fields: object) -> list[EnrichedTrackRecord]:
    return [_make_enriched(track_id=track, frame_idx=n, ts_ms=40.0 * n, **fields).model_copy(update={"velocity_ms": speed})
            for n in frames]


def _close(a: int, b: int, frames: range, distance_m: float = 2.0, fps: float = 25.0, late_ms: float = 0.0) -> list[ProximityRecord]:
    return [ProximityRecord(track_id_a=a, track_id_b=b, frame_idx=n, timestamp_ms=1000 * n / fps + late_ms, distance_m=distance_m)
            for n in frames]


def _timeline(records: list[EnrichedTrackRecord], pairs: list[ProximityRecord] | None = None, **fields: object) -> GameTimeline:
    return _make_timeline(records).model_copy(update={"proximity_records": pairs or [], **fields})


class TestTracks:
    def test_each_one_is_a_row_in_order_of_appearance(self) -> None:
        records = [*_seen(7, range(5, 9)), *_seen(3, range(2, 4)), *_seen(-1, range(3, 4), detection_class=DetectionClass.BALL)]
        assert summarise(_timeline(records), _GAP_S).tracks == [
            TrackSummary(track_id=3, detection_class=DetectionClass.PLAYER, first_timestamp_ms=80.0, frame_count=2, avg_velocity_ms=2.0),
            TrackSummary(track_id=-1, detection_class=DetectionClass.BALL, first_timestamp_ms=120.0, frame_count=1, avg_velocity_ms=2.0),
            TrackSummary(track_id=7, detection_class=DetectionClass.PLAYER, first_timestamp_ms=200.0, frame_count=4, avg_velocity_ms=2.0),
        ]

    @pytest.mark.parametrize(("speeds", "mean"), [
        ([None, 4.0, 6.0], 5.0), ([None], None), ([None, 0.0], 0.0),  # a speed not measured is not 0, and a 0 is (#144)
    ])
    def test_the_mean_speed_is_that_of_the_measured_ones(self, speeds: list[float | None], mean: float | None) -> None:
        records = [record for n, speed in enumerate(speeds) for record in _seen(1, range(n, n + 1), speed)]
        [track] = summarise(_timeline(records), _GAP_S).tracks
        assert (track.avg_velocity_ms, track.frame_count) == (mean, len(speeds))

    def test_what_is_seen_in_a_replay_is_not_of_the_match(self) -> None:
        """Who is only there is nobody new, and who goes on into one is not seen for longer (#19)."""
        replay = Replay(first_frame_idx=10, last_frame_idx=19, start_ms=400.0, end_ms=760.0)
        records = [*_seen(1, range(5, 15), 3.0), *_seen(2, range(10, 20)), *_seen(3, range(15, 25))]
        tracks = summarise(_timeline(records, replays=[replay]), _GAP_S).tracks
        assert [(t.track_id, t.first_timestamp_ms, t.frame_count) for t in tracks] == [(1, 200.0, 5), (3, 800.0, 5)]


class TestProximity:
    def test_two_who_stay_close_are_one_row_with_the_closest_they_get(self) -> None:
        pairs = [*_close(1, 2, range(10, 20), 3.0), *_close(1, 2, range(20, 21), 1.5), *_close(1, 2, range(21, 30), 2.0)]
        [stretch] = summarise(_timeline([], pairs), _GAP_S).proximity
        assert (stretch.track_id_a, stretch.track_id_b) == (1, 2)
        assert (stretch.start_ms, stretch.end_ms, stretch.min_distance_m) == (400.0, 1160.0, 1.5)

    @pytest.mark.parametrize("fps", [12.5, 25.0, 50.0])
    def test_they_may_part_for_a_moment_and_not_for_longer(self, fps: float) -> None:
        """Two people around the limit are in and out of it all the time."""
        moment = int(_GAP_S * fps)
        def rows(next_one: int) -> int:
            pairs = [*_close(1, 2, range(5), fps=fps), *_close(1, 2, range(next_one, next_one + 5), fps=fps)]
            return len(summarise(_timeline([], pairs, fps=fps), _GAP_S).proximity)
        assert (rows(4 + moment), rows(4 + moment + 1)) == (1, 2)

    def test_the_time_that_a_video_skips_goes_by_too(self) -> None:
        """Its frames may be further apart than usual: what counts is when each one is, not how many there are between."""
        pairs = [*_close(1, 2, range(5)), *_close(1, 2, range(5, 10), late_ms=600.0)]
        found = summarise(_timeline([], pairs), _GAP_S).proximity
        assert [(s.start_ms, s.end_ms) for s in found] == [(0.0, 160.0), (800.0, 960.0)]

    def test_each_pair_has_its_own_in_order_of_time(self) -> None:
        pairs = [pair for n in range(50) for pair in [*_close(1, 2, range(n, n + 1)), *(_close(1, 3, range(n, n + 1)) if n < 9 else []),
                                                      *(_close(2, 3, range(n, n + 1)) if n > 30 else [])]]
        found = summarise(_timeline([], pairs), _GAP_S).proximity
        assert [(s.track_id_a, s.track_id_b, s.start_ms, s.end_ms) for s in found] == [
            (1, 2, 0.0, 1960.0), (1, 3, 0.0, 320.0), (2, 3, 1240.0, 1960.0)]

    def test_nobody_seen_is_nothing_to_list(self) -> None:
        summary = summarise(_timeline([]), _GAP_S)
        assert (summary.tracks, summary.proximity) == ([], [])


class TestKeptSummary:
    @staticmethod
    def _analysis(folder: Path, track: int = 1, *, kept: bool = True) -> tuple[GameTimeline, Path]:
        timeline, exporter = _timeline(_seen(track, range(5)), _close(track, 9, range(5))), TrackExporter(output_dir=folder)
        if kept:
            exporter.export_summary(summarise(timeline, _GAP_S))
        return timeline, exporter.export_json(timeline)

    def test_it_is_read_without_the_timeline(self, tmp_path: Path) -> None:
        timeline, path = self._analysis(tmp_path)
        path.write_text("too long to read", encoding="utf-8")
        assert summary_of(path, _GAP_S) == summarise(timeline, _GAP_S)

    def test_an_analysis_from_before_it_was_kept_has_one_too(self, tmp_path: Path) -> None:
        timeline, path = self._analysis(tmp_path, kept=False)
        assert summary_of(path, _GAP_S) == summarise(timeline, _GAP_S)

    def test_that_of_a_new_analysis_replaces_the_old_one(self, tmp_path: Path) -> None:
        import os

        _, path = self._analysis(tmp_path)
        assert [t.track_id for t in summary_of(path, _GAP_S).tracks] == [1]
        self._analysis(tmp_path, track=4)
        os.utime(path, ns=(0, path.stat().st_mtime_ns + 10**9))  # an analysis takes longer than the tick of the clock
        assert [t.track_id for t in summary_of(path, _GAP_S).tracks] == [4]
