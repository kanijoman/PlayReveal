"""What is written of an analysis, and reading it back (playreveal/export/track_exporter.py)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from polars.testing import assert_frame_equal

from playreveal.detection.models import DetectionClass
from playreveal.export.track_exporter import TrackExporter, read_timeline
from playreveal.identification.models import Team, TeamKit
from tests.tables import Row, ball, close, rec, timeline

pytestmark = pytest.mark.unit

_UNKNOWN = {"place": None, "velocity_ms": None, "heading_deg": None, "is_stationary": None}


class TestTheTimeline:
    def test_it_is_read_back_as_it_was(self, tmp_path: Path) -> None:
        """What is not known too: a place that was null came back as (0, 0), which is a corner of the court (#20), and a
        speed as 0 (#144)."""
        known = timeline([rec(7, 3, velocity_ms=1.2), rec(7, 4, **_UNKNOWN), ball(4, (600, 300), ball_in_flight=True)],
                         [close(2, 7, 3, 1.5)], replays=[range(4, 6)])
        path = TrackExporter(tmp_path / "nested" / "output").export_timeline(known)
        found = read_timeline(path)
        assert path == tmp_path / "nested" / "output" / "timeline.json" and found.model_dump() == known.model_dump()
        assert_frame_equal(found.records, known.records)
        assert_frame_equal(found.proximity, known.proximity)

    def test_the_json_says_what_the_tables_do_not(self, tmp_path: Path) -> None:
        """Those of a match have more than two million rows: they are files of their own (#17)."""
        written = TrackExporter(tmp_path).export_timeline(timeline(
            [rec(1, 3)], total_frames=100, replays=[range(2, 4)], teams=[TeamKit(team=Team.A, shirt="#ffffff", shorts="#000000")]))
        assert json.loads(written.read_text(encoding="utf-8")) == {
            "video_path": "match.mp4", "processed_at": "2026-12-28T00:00:00Z", "fps": 25.0, "total_frames": 100,
            "court_length_m": None, "court_width_m": None,
            "replays": [{"first_frame_idx": 2, "last_frame_idx": 3, "start_ms": 80.0, "end_ms": 120.0}],
            "teams": [{"team": "A", "shirt": "#ffffff", "shorts": "#000000"}]}

    def test_a_video_path_outside_cp1252_round_trips_as_utf8_regression(self, tmp_path: Path) -> None:
        """Symptom (Windows): `C:/partidos/Łódź.mp4` raised UnicodeEncodeError after the whole video was
        processed, and an accented path was written in cp1252 and unreadable as UTF-8."""
        path = TrackExporter(tmp_path).export_timeline(timeline(video_path="C:/partidos/Łódź-Cáceres.mp4"))
        assert read_timeline(path).video_path == "C:/partidos/Łódź-Cáceres.mp4"

    def test_one_that_could_not_be_written_whole_is_not_there(self, tmp_path: Path) -> None:
        """Its JSON goes last: whoever finds it finds its tables too."""
        (tmp_path / "proximity.parquet").mkdir()  # as a full disk: this one cannot be written
        with pytest.raises(OSError, match="proximity"):
            TrackExporter(tmp_path).export_timeline(timeline([rec()]))
        assert not (tmp_path / "timeline.json").exists()


class TestTheCsv:
    @staticmethod
    def _written(folder: Path, *seen: Row, **fields: object) -> list[dict[str, str]]:
        with TrackExporter(folder).export_csv(timeline(seen, **fields)).open(newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))

    def test_a_row_says_all_but_the_box_with_three_decimals(self, tmp_path: Path) -> None:
        [row] = self._written(tmp_path, rec(7, 3, (5.12345, 3.0), team=Team.B, velocity_ms=1.2, acceleration_ms2=0.1, heading_deg=45.0,
                                            is_stationary=False))
        assert row == {
            "frame_idx": "3", "timestamp_ms": "120.000", "track_id": "7", "track_state": "CONFIRMED", "team": "B", "detection_class": "PLAYER",
            "confidence": "0.900", "in_replay": "false", "court_x_m": "5.123", "court_y_m": "3.000", "velocity_ms": "1.200",
            "acceleration_ms2": "0.100", "heading_deg": "45.000", "is_stationary": "false", "is_in_court": "true",
            "ball_in_flight": "false", "interpolated": "false"}

    def test_what_is_not_known_is_an_empty_cell(self, tmp_path: Path) -> None:
        """#144, #20: neither a speed of 0 nor the corner of the court."""
        [row] = self._written(tmp_path, rec(1, 0, **_UNKNOWN))
        assert {name for name, value in row.items() if value == ""} == {
            "team", "court_x_m", "court_y_m", "velocity_ms", "heading_deg", "is_stationary"}

    def test_the_rows_are_those_of_the_records_and_say_which_are_of_a_replay(self, tmp_path: Path) -> None:
        """Whoever counts them has to know that it had already happened (#19)."""
        rows = self._written(tmp_path, *(ball(n, (600, 300)) for n in range(5)), replays=[range(2, 4)])
        assert [(row["frame_idx"], row["in_replay"]) for row in rows] == [
            ("0", "false"), ("1", "false"), ("2", "true"), ("3", "true"), ("4", "false")]
        assert {row["detection_class"] for row in rows} == {DetectionClass.BALL.value}

    def test_with_nobody_seen_it_has_only_the_names_of_the_columns(self, tmp_path: Path) -> None:
        assert self._written(tmp_path) == []
        assert (tmp_path / "tracks.csv").read_text(encoding="utf-8").startswith("frame_idx,timestamp_ms,track_id,")
