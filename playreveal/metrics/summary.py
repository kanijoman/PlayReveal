"""What the report lists of an analysis: who was seen and who was close to whom, in the live play (#118).

A timeline has a record of each one in every frame: too many to send to a web page, let alone to draw.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import polars as pl

from playreveal.export.models import GameTimeline, ProximityStretch, TimelineSummary, TrackSummary
from playreveal.export.track_exporter import SUMMARY_FILE


def summarise(timeline: GameTimeline, max_gap_s: float) -> TimelineSummary:
    """The summary of a timeline. A pair apart for no longer than *max_gap_s* is still the same stretch."""
    tracks = _tracks(timeline.records.filter(~pl.col("in_replay")))
    stretches = _stretches(timeline.proximity, 1000 * max_gap_s)  # none in a replay, where nobody has a position
    return TimelineSummary(tracks=[TrackSummary(**row) for row in tracks.iter_rows(named=True)],
                           proximity=[ProximityStretch(**row) for row in stretches.iter_rows(named=True)],
                           teams=timeline.teams)


def _tracks(live: pl.DataFrame) -> pl.DataFrame:
    return live.group_by("track_id").agg(
        pl.col("detection_class", "team").first(), first_timestamp_ms=pl.col("timestamp_ms").min(), frame_count=pl.len(),
        avg_velocity_ms=pl.col("velocity_ms").mean(),
    ).sort("first_timestamp_ms", "track_id")


def _stretches(pairs: pl.DataFrame, max_gap_ms: float) -> pl.DataFrame:
    """The rows of each pair as one, or as several where more than *max_gap_ms* go by from a row to the next."""
    pair, when = ("track_id_a", "track_id_b"), pl.col("timestamp_ms")
    parted = (when.diff() > max_gap_ms).fill_null(False).cum_sum().over(pair)
    return pairs.sort("timestamp_ms").with_columns(run=parted).group_by(*pair, "run").agg(
        start_ms=when.min(), end_ms=when.max(), min_distance_m=pl.col("distance_m").min(),
    ).drop("run").sort("start_ms", *pair)


def summary_of(timeline: Path) -> TimelineSummary:
    """The summary written next to the timeline of that file."""
    path = timeline.with_name(SUMMARY_FILE)
    return _read(path, path.stat().st_mtime_ns)


@lru_cache(maxsize=2)  # whoever looks at a report goes from a page to the next
def _read(path: Path, _written_ns: int) -> TimelineSummary:
    return TimelineSummary.model_validate_json(path.read_text(encoding="utf-8"))
