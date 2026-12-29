"""Convert the current pipeline's GameTimeline into bench predictions.

Pipeline frame indices count the resampled stream (timeline.fps is its effective
fps); the bench counts source frames from 1, so index i maps to source frame
round(i · clip.fps / timeline.fps) + 1.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from playreveal.detection.models import DetectionClass
from playreveal.evaluation.annotations import AnnotatedBox, TrackClass
from playreveal.evaluation.bench import BenchClip
from playreveal.evaluation.predictions import ClipPrediction, RunStats
from playreveal.export.models import GameTimeline
from playreveal.tables import BOX

# The pipeline injects the ball with track_id -1; MOT ids must be non-negative.
BALL_TRACK_ID = 1_000_000
_CLASS = {DetectionClass.PLAYER: TrackClass.PLAYER, DetectionClass.REFEREE: TrackClass.REFEREE,
          DetectionClass.OTHER: TrackClass.OTHER_PERSON, DetectionClass.BALL: TrackClass.BALL}


def _source_frame(frame_idx: int, clip_fps: float, timeline_fps: float) -> int:
    return round(frame_idx * clip_fps / timeline_fps) + 1


def timeline_to_prediction(
    timeline: GameTimeline,
    *,
    clip: BenchClip,
    homography: np.ndarray | None = None,
    run: RunStats | None = None,
) -> ClipPrediction:
    detected = timeline.records.filter(
        ~pl.col("interpolated"),  # a guess between two detections is not a prediction to score
        pl.col("x_max") > pl.col("x_min"), pl.col("y_max") > pl.col("y_min"))
    boxes = [
        AnnotatedBox(
            frame=_source_frame(frame_idx, clip.fps, timeline.fps), track_id=BALL_TRACK_ID if track_id < 0 else track_id,
            x=x_min, y=y_min, w=x_max - x_min, h=y_max - y_min,
            cls=_CLASS[DetectionClass(what)])
        for frame_idx, track_id, what, x_min, y_min, x_max, y_max
        in detected.select("frame_idx", "track_id", "detection_class", *BOX).iter_rows()
    ]
    teams = dict(detected.drop_nulls("team").select("track_id", "team").unique().iter_rows())
    homographies: dict[int, list[list[float]]] = {}
    if homography is not None:
        matrix = np.asarray(homography, dtype=float).tolist()
        homographies = {
            _source_frame(i, clip.fps, timeline.fps): matrix for i in range(timeline.total_frames)
        }
    return ClipPrediction(clip_id=clip.id, boxes=boxes, homographies=homographies, teams=teams, run=run)
