"""The files of an analysis: its timeline, a CSV of who was seen and the summary that the report lists.

Single responsibility: I/O only — no transformation logic.
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from playreveal.export.models import GameTimeline, TimelineSummary
from playreveal.tables import BOX

TIMELINE_FILE, SUMMARY_FILE = "timeline.json", "summary.json"
_RECORDS_FILE, _PROXIMITY_FILE = "records.parquet", "proximity.parquet"  # the tables of the timeline, next to it


class TrackExporter:
    """Writes a GameTimeline to disk in multiple formats."""

    def __init__(self, output_dir: Path) -> None:
        self._output_dir = output_dir

    def _file(self, name: str) -> Path:
        self._output_dir.mkdir(parents=True, exist_ok=True)
        return self._output_dir / name

    def export_timeline(self, timeline: GameTimeline) -> Path:
        """Write the timeline and return the path of its JSON, the last one: if it is there, so are its tables."""
        timeline.records.write_parquet(self._file(_RECORDS_FILE))
        timeline.proximity.write_parquet(self._file(_PROXIMITY_FILE))
        path = self._file(TIMELINE_FILE)
        path.write_text(timeline.model_dump_json(indent=2), encoding="utf-8")
        return path

    def export_summary(self, summary: TimelineSummary) -> Path:
        """Serialise what is listed of the timeline, so that reading it does not take reading the timeline."""
        path = self._file(SUMMARY_FILE)
        path.write_text(summary.model_dump_json(), encoding="utf-8")
        return path

    def export_csv(self, timeline: GameTimeline) -> Path:
        """Who was seen and where, for a spreadsheet: all the columns but the box, a value not known as an empty cell."""
        path = self._file("tracks.csv")
        timeline.records.drop(BOX).write_csv(path, float_precision=3)
        return path


def read_timeline(path: Path) -> GameTimeline:
    """The timeline whose JSON is that file, with the tables next to it."""
    return GameTimeline(
        **json.loads(path.read_text(encoding="utf-8")),
        records=pl.read_parquet(path.with_name(_RECORDS_FILE)), proximity=pl.read_parquet(path.with_name(_PROXIMITY_FILE)),
    )
