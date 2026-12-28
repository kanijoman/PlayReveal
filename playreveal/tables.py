"""What is known of who is in a video, as tables: a row for each person, or the ball, in each frame (#17).

A match has more than two million of them, that as objects took gigabytes. Null is what is not known, here and in every
file written from them: whoever reads it must skip it and never take it for 0 (#20, #144).
"""

from __future__ import annotations

from collections.abc import Iterable

import polars as pl

from playreveal.court.models import OFFICIAL_COURT, CourtSize
from playreveal.detection.models import DetectionBatch, DetectionClass
from playreveal.tracking.models import TrackState

BOX = ("x_min", "y_min", "x_max", "y_max")  # px of the video

# Which rows are of the ball, and which of a player.
IS_BALL = pl.col("detection_class") == DetectionClass.BALL
IS_PLAYER = pl.col("detection_class") == DetectionClass.PLAYER

_FRAME = {"frame_idx": pl.Int32()}  # of those processed, which may be fewer than those of the file
_WHAT = {"detection_class": pl.Enum(DetectionClass), "confidence": pl.Float32(), **dict.fromkeys(BOX, pl.Float32())}

# What the detector finds.
DETECTIONS = pl.Schema({**_FRAME, **_WHAT})

# The same with a number for each one, the same for as long as they are followed; `BALL_TRACK_ID` is the ball.
TRACKS = pl.Schema({
    **_FRAME, "timestamp_ms": pl.Float64(), "track_id": pl.Int32(), "track_state": pl.Enum(TrackState), **_WHAT,
})

# Where each one stands and how they move.
RECORDS = pl.Schema({
    **TRACKS,
    # It is seen in a replay, which has already happened: without a place nor a speed, and whoever counts leaves it out (#19).
    "in_replay": pl.Boolean(),
    # Not known if the frame does not see the court, or for a ball in the air.
    "court_x_m": pl.Float32(),
    "court_y_m": pl.Float32(),
    # Nor these for someone seen too briefly, or that would be faster than anybody runs (#194).
    "velocity_ms": pl.Float32(),
    "acceleration_ms2": pl.Float32(),  # 0 if the speed is not known
    "heading_deg": pl.Float32(),  # 0 along the court (x), 90 across it (y)
    "is_stationary": pl.Boolean(),
    "is_in_court": pl.Boolean(),  # within its lines, or not known. Those outside stay, to see who leaves it and when
    # Of the ball: in nobody's hands (#36), and a guess between two detections instead of one of them (#104).
    "ball_in_flight": pl.Boolean(),
    "interpolated": pl.Boolean(),
})

# The records while they are put together, with what is needed only then: in which stretch of frames in a row that see
# the court (`VideoCourt.stretch_of`) and, for the ball, who has it.
DRAFT = pl.Schema({**RECORDS, "stretch": pl.Int32(), "holder": pl.Int32()})

# Two players close to each other in a frame, the smaller number first.
PROXIMITY = pl.Schema({
    "frame_idx": pl.Int32(), "timestamp_ms": pl.Float64(), "track_id_a": pl.Int32(), "track_id_b": pl.Int32(), "distance_m": pl.Float32(),
})


def as_table(table: pl.DataFrame, schema: pl.Schema) -> pl.DataFrame:
    """The columns of that *schema*, in its order and of its types."""
    return table.select(pl.col(name).cast(kind) for name, kind in schema.items())


def in_court(margin_m: float = 0.0, court: CourtSize = OFFICIAL_COURT) -> pl.Expr:
    """Whether the place of a record is on a *court* of that size (the lines are part of it) or no more than *margin_m* outside it; null
    if it is not known."""
    return (pl.col("court_x_m").is_between(-margin_m, court.length_m + margin_m)
            & pl.col("court_y_m").is_between(-margin_m, court.width_m + margin_m))


def detections_of(batches: Iterable[DetectionBatch]) -> pl.DataFrame:
    """What was found in some frames, in the same order."""
    rows = [(d.frame_idx, d.detection_class.value, d.confidence, d.bbox.x_min, d.bbox.y_min, d.bbox.x_max, d.bbox.y_max)
            for batch in batches for d in batch.detections]
    return pl.DataFrame(rows, schema=DETECTIONS, orient="row")
