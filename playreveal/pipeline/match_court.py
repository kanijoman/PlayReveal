"""Which court the analysis of a video stands on (#20): the one its camera sees or, failing that, one marked by hand."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from playreveal.broadcast.pictures import PictureLog
from playreveal.broadcast.replays import find_replays
from playreveal.camera.calibration import CourtNotFoundError, MatchCamera
from playreveal.camera.path import follow
from playreveal.camera.video import calibrate_video
from playreveal.config import Phase1Config
from playreveal.court.coordinates import VideoCourt, still_court
from playreveal.court.court_models import CourtLineModel
from playreveal.court.matching import grey_picture
from playreveal.court.models import HomographyMatrix
from playreveal.court.propagation import shot_starts
from playreveal.ingestion.video_reader import VideoFrame, VideoReader
from playreveal.metrics.quality import CalibrationSource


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

    def watch(
        self, frames: Iterable[VideoFrame], video: VideoReader, cfg: Phase1Config
    ) -> tuple[VideoCourt, list[range]]:
        """The court in each of the *frames* of the video, in order, and which of them are replays, where nobody stands
        anywhere: that has already been seen (#19). It goes through all of them even without a court, so that whoever
        gives them can do their own work on each in the same pass."""
        log = PictureLog(video.effective_fps, cfg.replays)
        grays = log.watch(grey_picture(frame.bgr, cfg.court_tracking) for frame in frames)
        if self.camera is not None:
            path = follow(self.camera, grays, video.effective_fps)
            court = path.court((video.metadata.width, video.metadata.height))
        else:
            cuts = frozenset(shot_starts(grays, cfg.court_tracking))  # and with them, every frame has gone by
            court = VideoCourt(cuts=cuts) if self.by_hand is None else still_court(self.by_hand, log.frames, cuts)
        replays = find_replays(log, court.cuts, cfg.replays, cfg.court_tracking)
        return court.without(replays), replays

    def verdict(self, court: VideoCourt, live_frames: int) -> dict[str, object]:
        """What the quality report says of the calibration, once the video has gone by."""
        return {
            "calibration_source": self.source,
            "calibration_validated": None if self.camera is None else True,
            "calibration_score": None if self.camera is None else self.camera.score,
            "court_frames_ratio": len(court.frames) / live_frames if live_frames else 0.0,
        }


def find_match_court(
    video: VideoReader, cfg: Phase1Config, by_hand: HomographyMatrix | None, errors: list[str],
    progress_cb: Callable[[int, int], None] | None = None,
) -> MatchCourt:
    """The camera of the match, found in its video; if it is not, the court marked *by_hand*, if any.

    An analysis without positions still says who was seen and when, so not finding the court only leaves in
    *errors* why and what it means. *progress_cb* is that of `calibrate_video`.
    """
    if cfg.auto_calibration:
        lines = CourtLineModel(cfg.court_models.line_weights, cfg.court_models, cfg.device)
        try:
            return MatchCourt(camera=calibrate_video(video, lines, cfg, progress_cb))
        except (CourtNotFoundError, FileNotFoundError) as why:  # the latter, of the weights of the line model
            errors.append(f"No se ha encontrado la pista en el vídeo: {why}")
        if by_hand is not None:
            errors.append("Se usa la calibración marcada a mano, que solo vale mientras la cámara no se mueva")
    if by_hand is None:
        errors.append("Sin calibración de la pista: el análisis no da posiciones, distancias ni velocidades")
    return MatchCourt(by_hand=by_hand)
