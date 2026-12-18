"""Track exporter: serialises a GameTimeline to JSON and CSV.

Single responsibility: I/O only — no transformation logic.
"""

from __future__ import annotations

import csv
from pathlib import Path

from playreveal.export.models import GameTimeline


class TrackExporter:
    """Writes a GameTimeline to disk in multiple formats."""

    def __init__(self, output_dir: Path) -> None:
        self._output_dir = output_dir

    def export_json(self, timeline: GameTimeline) -> Path:
        """Serialise to JSON and return the written path."""
        self._output_dir.mkdir(parents=True, exist_ok=True)
        path = self._output_dir / "timeline.json"
        path.write_text(timeline.model_dump_json(indent=2), encoding="utf-8")
        return path

    def export_csv(self, timeline: GameTimeline) -> Path:
        """Serialise track records to CSV and return the written path."""
        self._output_dir.mkdir(parents=True, exist_ok=True)
        path = self._output_dir / "tracks.csv"
        rows = timeline.to_csv_rows()
        if not rows:
            path.write_text("", encoding="utf-8")
            return path
        fieldnames = list(rows[0].keys())
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        return path
