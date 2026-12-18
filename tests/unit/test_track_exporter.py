"""Unit tests for TrackExporter and GameTimeline serialisation."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import pytest

from playreveal.court.models import CourtPoint
from playreveal.detection.models import BoundingBox, DetectionClass
from playreveal.export.models import EnrichedTrackRecord, GameTimeline, ProximityRecord
from playreveal.export.track_exporter import TrackExporter
from playreveal.tracking.models import TrackState

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_record(
    track_id: int = 1,
    frame_idx: int = 0,
    detection_class: DetectionClass = DetectionClass.PLAYER,
) -> EnrichedTrackRecord:
    return EnrichedTrackRecord(
        track_id=track_id,
        frame_idx=frame_idx,
        timestamp_ms=float(frame_idx * 40),
        bbox=BoundingBox(x_min=100.0, y_min=200.0, x_max=160.0, y_max=320.0),
        court_pos=CourtPoint(x_m=5.0, y_m=3.0),
        confidence=0.85,
        track_state=TrackState.CONFIRMED,
        detection_class=detection_class,
        velocity_ms=1.2,
        acceleration_ms2=0.1,
        heading_deg=45.0,
        is_stationary=False,
    )


def _make_timeline(
    records: list[EnrichedTrackRecord] | None = None,
) -> GameTimeline:
    return GameTimeline(
        video_path="test_video.mp4",
        processed_at=datetime(2026, 4, 10, 12, 0, 0),
        fps=25.0,
        total_frames=100,
        records=records if records is not None else [_make_record()],
        proximity_records=[],
    )


# ---------------------------------------------------------------------------
# TrackExporter tests
# ---------------------------------------------------------------------------


class TestTrackExporterJson:
    def test_export_json_creates_file(self, tmp_path: Path) -> None:
        exporter = TrackExporter(tmp_path)
        timeline = _make_timeline()

        path = exporter.export_json(timeline)

        assert path.exists()
        assert path.name == "timeline.json"

    def test_export_json_is_valid_json(self, tmp_path: Path) -> None:
        exporter = TrackExporter(tmp_path)
        path = exporter.export_json(_make_timeline())

        data = json.loads(path.read_text(encoding="utf-8"))
        assert "records" in data
        assert data["fps"] == 25.0
        assert data["total_frames"] == 100

    def test_export_json_contains_record_fields(self, tmp_path: Path) -> None:
        exporter = TrackExporter(tmp_path)
        path = exporter.export_json(_make_timeline([_make_record(track_id=7, frame_idx=3)]))

        data = json.loads(path.read_text(encoding="utf-8"))
        assert len(data["records"]) == 1
        rec = data["records"][0]
        assert rec["track_id"] == 7
        assert rec["frame_idx"] == 3
        assert "court_pos" in rec

    def test_export_json_creates_output_dir_if_missing(self, tmp_path: Path) -> None:
        subdir = tmp_path / "nested" / "output"
        exporter = TrackExporter(subdir)

        path = exporter.export_json(_make_timeline())

        assert path.exists()
        assert subdir.is_dir()


class TestTimelineKeepsNonAsciiPaths:
    def test_a_video_path_outside_cp1252_round_trips_as_utf8_regression(self, tmp_path: Path) -> None:
        """Symptom (Windows): `C:/partidos/Łódź.mp4` raised UnicodeEncodeError after the whole video was
        processed, and an accented path was written in cp1252 and unreadable as UTF-8."""
        timeline = _make_timeline().model_copy(update={"video_path": "C:/partidos/Łódź-Cáceres.mp4"})
        path = TrackExporter(tmp_path).export_json(timeline)
        assert json.loads(path.read_text(encoding="utf-8"))["video_path"] == "C:/partidos/Łódź-Cáceres.mp4"


class TestTrackExporterCsv:
    def test_export_csv_creates_file(self, tmp_path: Path) -> None:
        exporter = TrackExporter(tmp_path)

        path = exporter.export_csv(_make_timeline())

        assert path.exists()
        assert path.name == "tracks.csv"

    def test_export_csv_has_expected_header_columns(self, tmp_path: Path) -> None:
        exporter = TrackExporter(tmp_path)
        path = exporter.export_csv(_make_timeline([_make_record()]))

        with path.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            fieldnames = reader.fieldnames or []

        expected = {
            "track_id", "frame_idx", "timestamp_ms",
            "court_x_m", "court_y_m",
            "velocity_ms", "acceleration_ms2", "heading_deg",
            "is_stationary", "confidence", "track_state", "detection_class",
        }
        assert expected.issubset(set(fieldnames)), (
            f"Missing CSV columns: {expected - set(fieldnames)}"
        )

    def test_export_csv_empty_timeline_creates_empty_file(self, tmp_path: Path) -> None:
        exporter = TrackExporter(tmp_path)
        timeline = _make_timeline(records=[])

        path = exporter.export_csv(timeline)

        assert path.exists()
        assert path.read_text(encoding="utf-8") == ""

    def test_export_csv_row_count_matches_records(self, tmp_path: Path) -> None:
        records = [_make_record(track_id=i, frame_idx=i) for i in range(5)]
        exporter = TrackExporter(tmp_path)
        path = exporter.export_csv(_make_timeline(records))

        with path.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))

        assert len(rows) == 5

    def test_export_csv_court_coords_are_correct(self, tmp_path: Path) -> None:
        record = _make_record()  # court_pos = (5.0, 3.0)
        exporter = TrackExporter(tmp_path)
        path = exporter.export_csv(_make_timeline([record]))

        with path.open(newline="", encoding="utf-8") as fh:
            row = next(csv.DictReader(fh))

        assert float(row["court_x_m"]) == pytest.approx(5.0)
        assert float(row["court_y_m"]) == pytest.approx(3.0)


# ---------------------------------------------------------------------------
# GameTimeline.to_csv_rows tests
# ---------------------------------------------------------------------------


class TestGameTimelineToCsvRows:
    def test_to_csv_rows_empty_returns_empty_list(self) -> None:
        timeline = _make_timeline(records=[])
        assert timeline.to_csv_rows() == []

    def test_to_csv_rows_field_names(self) -> None:
        timeline = _make_timeline([_make_record()])
        rows = timeline.to_csv_rows()
        assert len(rows) == 1
        keys = set(rows[0].keys())
        assert "track_id" in keys
        assert "court_x_m" in keys
        assert "velocity_ms" in keys
        assert "detection_class" in keys

    def test_to_csv_rows_detection_class_is_string(self) -> None:
        timeline = _make_timeline([_make_record(detection_class=DetectionClass.BALL)])
        rows = timeline.to_csv_rows()
        assert rows[0]["detection_class"] == "BALL"

    def test_proximity_record_from_pair_round_trip(self) -> None:
        from playreveal.signals.derivator import ProximityPair

        pair = ProximityPair(track_id_a=1, track_id_b=2, frame_idx=5, distance_m=2.5)
        rec = ProximityRecord.from_pair(pair, timestamp_ms=200.0)
        assert rec.track_id_a == 1
        assert rec.track_id_b == 2
        assert rec.distance_m == pytest.approx(2.5)
        assert rec.timestamp_ms == pytest.approx(200.0)
