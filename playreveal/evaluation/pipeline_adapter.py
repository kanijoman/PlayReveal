"""Convert the current pipeline's GameTimeline into bench predictions.

Pipeline frame indices count the resampled stream (timeline.fps is its effective
fps); the bench counts source frames from 1, so index i maps to source frame
round(i · clip.fps / timeline.fps) + 1.
"""

from __future__ import annotations

import numpy as np

from playreveal.detection.models import DetectionClass
from playreveal.evaluation.annotations import AnnotatedBox, TrackClass
from playreveal.evaluation.bench import BenchClip
from playreveal.evaluation.predictions import ClipPrediction, RunStats
from playreveal.export.models import GameTimeline

# The pipeline injects the ball with track_id -1; MOT ids must be non-negative.
BALL_TRACK_ID = 1_000_000


def _source_frame(frame_idx: int, clip_fps: float, timeline_fps: float) -> int:
    return round(frame_idx * clip_fps / timeline_fps) + 1


def timeline_to_prediction(
    timeline: GameTimeline,
    *,
    clip: BenchClip,
    homography: np.ndarray | None = None,
    run: RunStats | None = None,
) -> ClipPrediction:
    boxes: list[AnnotatedBox] = []
    for rec in timeline.records:
        if rec.interpolated:  # a guess between two detections is not a prediction to score
            continue
        w, h = rec.bbox.x_max - rec.bbox.x_min, rec.bbox.y_max - rec.bbox.y_min
        if w <= 0 or h <= 0:
            continue
        is_ball = rec.detection_class == DetectionClass.BALL
        boxes.append(
            AnnotatedBox(
                frame=_source_frame(rec.frame_idx, clip.fps, timeline.fps),
                track_id=BALL_TRACK_ID if rec.track_id < 0 else rec.track_id,
                x=rec.bbox.x_min, y=rec.bbox.y_min, w=w, h=h,
                cls=TrackClass.BALL if is_ball else TrackClass.PLAYER,
            )
        )
    homographies: dict[int, list[list[float]]] = {}
    if homography is not None:
        matrix = np.asarray(homography, dtype=float).tolist()
        homographies = {
            _source_frame(i, clip.fps, timeline.fps): matrix for i in range(timeline.total_frames)
        }
    return ClipPrediction(clip_id=clip.id, boxes=boxes, homographies=homographies, run=run)
