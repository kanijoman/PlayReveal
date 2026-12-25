"""From the video of a match to its camera (#187): the keyframes it is calibrated with, read and labelled."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Protocol

import numpy as np

from playreveal.camera.calibration import MIN_KEYFRAMES, MatchCamera, calibrate_match
from playreveal.config import CameraConfig, Phase1Config
from playreveal.court.matching import grey_picture
from playreveal.ingestion.video_reader import VideoReader


class LineModel(Protocol):
    """What sees the court lines in a frame (`court.court_models.CourtLineModel`)."""

    def labels(self, bgr: np.ndarray) -> np.ndarray: ...


def keyframe_numbers(total: int, fps: float, cfg: CameraConfig) -> list[int]:
    """The frames (from 0) of a video of *total* to calibrate the match with, spread over all of it."""
    wanted = max(MIN_KEYFRAMES, math.ceil(total / (cfg.keyframe_every_s * fps)))
    count = min(total, wanted, cfg.max_keyframes)
    return [int((i + 0.5) * total / count) for i in range(count)]


def calibrate_video(
    video: VideoReader, lines: LineModel, cfg: Phase1Config, progress_cb: Callable[[int, int], None] | None = None
) -> MatchCamera:
    """The camera of the match in *video*; raises CourtNotFoundError when its court cannot be placed.

    *progress_cb* receives the keyframes read so far and how many there are.
    """
    numbers = keyframe_numbers(video.metadata.total_frames, video.metadata.fps, cfg.camera)
    grays, labels = [], []
    for _, bgr in video.pictures_at(numbers):
        grays.append(grey_picture(bgr, cfg.court_tracking))
        labels.append(lines.labels(bgr))
        if progress_cb is not None:
            progress_cb(len(grays), len(numbers))
    return calibrate_match(grays, labels, cfg.camera, cfg.court_tracking)
