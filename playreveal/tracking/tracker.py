"""Who is who from frame to frame: ByteTrack, from the supervision library, on what was detected in a whole video."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import polars as pl
import supervision as sv

from playreveal.config import Phase1Config
from playreveal.tables import BOX, IS_BALL, TRACKS, as_table
from playreveal.tracking.models import BALL_TRACK_ID, TrackState


@dataclass(frozen=True)
class TrackerConfig:
    max_age: int = 60
    min_hits: int = 3
    # Maximum association cost 1 - IoU * confidence (ByteTrack's minimum_matching_threshold,
    # library default 0.8). It is a cost, not a minimum IoU: 0.4 would reject any pair
    # under 0.6 confidence even for a motionless box.
    matching_threshold: float = 0.8
    # Minimum confidence for a detection to open a new track.
    track_activation_threshold: float = 0.45
    # fps of the frames processed; ByteTrack scales lost_track_buffer by it.
    frame_rate: float = 25.0


def tracker_config(cfg: Phase1Config, fps: float) -> TrackerConfig:
    """What the settings ask for in a video that is processed at *fps*, which may not be those of its file."""
    return TrackerConfig(
        max_age=cfg.tracker_max_age, min_hits=cfg.tracker_min_hits, matching_threshold=cfg.tracker_matching_threshold,
        track_activation_threshold=cfg.track_activation_threshold, frame_rate=fps)


# ByteTrack opens tracks only from ``track_activation_threshold + 0.1`` (its det_thresh).
_BYTETRACK_NEW_TRACK_MARGIN = 0.1


def follow_everyone(
    detections: pl.DataFrame, instants: np.ndarray, config: TrackerConfig,
    progress_cb: Callable[[int, int], None] | None = None,
) -> pl.DataFrame:
    """The *detections* of a video with the number of whoever each one is (`tables.TRACKS`), in the order of its frames.

    *instants* are those of all the frames (ms), because those in which nobody is seen go by too. The ball is not
    followed, a single thing, tiny and seen for moments: it is the best one of each frame. *progress_cb* is given the frames
    done and how many there are.
    """
    people = _followed(detections.filter(~IS_BALL), len(instants), config, progress_cb)
    balls = detections.filter(IS_BALL).sort("confidence", descending=True, maintain_order=True)
    ball = balls.unique("frame_idx", keep="first", maintain_order=True).with_columns(
        track_id=pl.lit(BALL_TRACK_ID), track_state=pl.lit(TrackState.CONFIRMED.value))
    everyone = pl.concat([as_table(seen.with_columns(timestamp_ms=pl.Series(instants[seen["frame_idx"].to_numpy()])), TRACKS)
                          for seen in (people, ball)])
    return everyone.sort("frame_idx", maintain_order=True)


def _followed(
    people: pl.DataFrame, frames: int, config: TrackerConfig, progress_cb: Callable[[int, int], None] | None
) -> pl.DataFrame:
    """Those of the *people* that ByteTrack follows, each with the number of their track and its state."""
    tracker = _byte_track(config)
    boxes, confidence = people.select(BOX).to_numpy(), people["confidence"].to_numpy()
    first = np.searchsorted(people["frame_idx"].to_numpy(), np.arange(frames + 1))
    rows, numbers = [np.empty(0, int)], [np.empty(0, int)]  # of those followed in each frame
    for frame in range(frames):
        here = np.arange(first[frame], first[frame + 1])
        found = tracker.update_with_detections(sv.Detections(boxes[here], confidence=confidence[here], data={"row": here}))
        if len(found):
            rows.append(np.asarray(found.data["row"], int))
            numbers.append(np.asarray(found.tracker_id, int))
        if progress_cb is not None:
            progress_cb(frame + 1, frames)
    followed = people[np.concatenate(rows)].with_columns(track_id=pl.Series(np.concatenate(numbers)))
    times_seen = pl.int_range(1, pl.len() + 1).over("track_id")
    return followed.with_columns(
        # Nobody goes from player to referee: they are what they were the first time.
        detection_class=pl.col("detection_class").first().over("track_id"),
        track_state=pl.when(times_seen < config.min_hits).then(pl.lit(TrackState.TENTATIVE.value))
        .otherwise(pl.lit(TrackState.CONFIRMED.value)),
    )


def _byte_track(config: TrackerConfig) -> sv.ByteTrack:
    return sv.ByteTrack(
        # Compensate the library's +0.1 so the configured value is the one that opens a track.
        track_activation_threshold=max(0.0, config.track_activation_threshold - _BYTETRACK_NEW_TRACK_MARGIN),
        lost_track_buffer=config.max_age,
        minimum_matching_threshold=config.matching_threshold,
        frame_rate=config.frame_rate,
    )
