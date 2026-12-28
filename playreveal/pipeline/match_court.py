"""Which court the analysis of a video stands on (#20): the one its camera sees or, failing that, one marked by hand."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path

import numpy as np

from playreveal.broadcast.pictures import PictureLog
from playreveal.broadcast.replays import find_replays
from playreveal.camera.calibration import CourtNotFoundError, MatchCamera
from playreveal.camera.path import CameraPath
from playreveal.config import Phase1Config
from playreveal.court.coordinates import VideoCourt, still_court
from playreveal.court.models import HomographyMatrix
from playreveal.court.propagation import is_shot_cut
from playreveal.ingestion.video_reader import VideoReader
from playreveal.metrics.quality import CalibrationSource
from playreveal.pipeline.match_camera import match_camera
from playreveal.pipeline.watching import Part


@dataclass(frozen=True)
class MatchCourt:
    """What is known of the court before going through the video: one of the two, or nothing."""

    camera: MatchCamera | None = None  # found in the video
    by_hand: HomographyMatrix | None = None  # from points of one frame: the same for all of them

    @property
    def source(self) -> CalibrationSource | None:
        if self.camera is not None:
            return CalibrationSource.AUTOMATIC
        return None if self.by_hand is None else CalibrationSource.MANUAL

    def across(self, parts: Sequence[Part], video: VideoReader, cfg: Phase1Config) -> tuple[VideoCourt, list[range]]:
        """The court in each frame of a *video* that has gone by in those *parts*, and which of them are replays, where
        nobody stands anywhere: that has already been seen (#19)."""
        log, cuts = PictureLog(video.effective_fps, cfg.replays), [number for part in parts for number in part.cuts.tolist()]
        for part in parts:
            log.add(part._asdict(), len(part.instants))
        size = len(parts[0].instants)
        cuts += [size * number for number, (before, part) in enumerate(pairwise(parts), start=1)
                 if len(part.ends) and is_shot_cut(before.ends[-1], part.ends[0], cfg.court_tracking)]
        court = self._court(parts, frozenset(cuts), log.frames, (video.metadata.width, video.metadata.height))
        replays = find_replays(log, court.cuts, cfg.replays, cfg.court_tracking)
        return court.without(replays), replays

    def _court(self, parts: Sequence[Part], cuts: frozenset[int], frames: int, frame_size: tuple[int, int]) -> VideoCourt:
        if self.camera is None:
            return VideoCourt(cuts=cuts) if self.by_hand is None else still_court(self.by_hand, frames, cuts)
        views = replace(self.camera.views, rotations=np.concatenate([part.rotations for part in parts]),
                        focals=np.concatenate([part.focals for part in parts]))
        return CameraPath(np.concatenate([part.placed for part in parts]), views, tuple(sorted(cuts))).court(frame_size)

    def verdict(self, court: VideoCourt, live_frames: int) -> dict[str, object]:
        """What the quality report says of the calibration, once the video has gone by."""
        return {
            "calibration_source": self.source,
            "calibration_validated": None if self.camera is None else True,
            "calibration_score": None if self.camera is None else self.camera.score,
            "court_frames_ratio": len(court.frames) / live_frames if live_frames else 0.0,
        }


def find_match_court(
    video: VideoReader, cfg: Phase1Config, by_hand: HomographyMatrix | None, errors: list[str], folder: Path,
    progress_cb: Callable[[int, int], None] | None = None,
) -> MatchCourt:
    """The camera of the match, found in its video; if it is not, the court marked *by_hand*, if any.

    An analysis without positions still says who was seen and when, so not finding the court only leaves in
    *errors* why and what it means. *folder* and *progress_cb* are those of `match_camera`.
    """
    if cfg.auto_calibration:
        try:
            return MatchCourt(camera=match_camera(video, cfg, folder, progress_cb))
        except (CourtNotFoundError, FileNotFoundError) as why:  # the latter, of the weights of the line model
            errors.append(f"No se ha encontrado la pista en el vídeo: {why}")
        if by_hand is not None:
            errors.append("Se usa la calibración marcada a mano, que solo vale mientras la cámara no se mueva")
    if by_hand is None:
        errors.append("Sin calibración de la pista: el análisis no da posiciones, distancias ni velocidades")
    return MatchCourt(by_hand=by_hand)
