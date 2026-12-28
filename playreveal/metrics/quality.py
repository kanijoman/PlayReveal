"""Video quality analyser: computes QA metrics from a GameTimeline.

Stateless — all computation derives from the GameTimeline data structure. Only the live play is judged: replays
are not play to see (#19).
"""

from __future__ import annotations

import enum
from collections.abc import Sequence

import polars as pl
from pydantic import BaseModel

from playreveal.config import Phase1Config
from playreveal.export.models import GameTimeline, Replay
from playreveal.tables import IS_BALL, IS_PLAYER


class CalibrationSource(enum.StrEnum):
    """Where the court positions of an analysis come from."""

    AUTOMATIC = "automatic"  # the camera of the match, found in its video and followed in every frame
    MANUAL = "manual"  # points marked by hand on one frame: they hold while the camera is still


class QualityReport(BaseModel):
    """Summary of processing quality for a single video. What is judged are its live frames: all but the replays."""

    video_path: str
    total_frames: int
    # Replays found (several in a row are one), their frames and what they last (#19).
    replay_count: int = 0
    replay_frames: int = 0
    replay_seconds: float = 0.0
    avg_detections_per_frame: float
    frames_below_min_players: int
    track_id_switch_count: int
    ball_visibility_ratio: float
    avg_track_confidence: float
    # Share of the frames inside each player track's life (first to last detection) with no detection.
    lost_track_ratio: float
    # Where the positions come from (None: there are none, or the report is from before #20), the share of
    # the frames that have them and, if the court was found in the video, that of its lines in their place.
    calibration_source: CalibrationSource | None = None
    court_frames_ratio: float | None = None
    calibration_score: float | None = None
    # What the court measures, as in the timeline.
    court_length_m: float | None = None
    court_width_m: float | None = None
    # Whether that calibration is verified. One marked by hand is when it passes the leave-one-out
    # check (#153): the API, which has the points, says so. None: unknown, or no calibration. False: the
    # positions, distances and speeds rest on a mapping that was not verified.
    calibration_validated: bool | None = None

    @property
    def live_frames(self) -> int:
        return self.total_frames - self.replay_frames

    def is_acceptable(self, config: Phase1Config) -> bool:
        """Return True if the pipeline output meets the quality thresholds of *config*."""
        low_coverage_ratio = (
            self.frames_below_min_players / self.live_frames if self.live_frames > 0 else 1.0
        )
        return (
            low_coverage_ratio < config.quality_max_low_coverage_ratio
            and self.avg_track_confidence >= config.quality_min_avg_confidence
            and self.lost_track_ratio < config.quality_max_lost_ratio
        )

    def summary(self) -> str:
        return (
            f"Frames: {self.total_frames} | "
            f"Replays: {self.replay_count} ({self.replay_seconds:.0f} s) | "
            f"Avg detections/frame: {self.avg_detections_per_frame:.1f} | "
            f"Below-min frames: {self.frames_below_min_players} | "
            f"ID switches: {self.track_id_switch_count} | "
            f"Ball visible: {self.ball_visibility_ratio:.0%} | "
            f"Avg conf: {self.avg_track_confidence:.2f} | "
            f"Lost ratio: {self.lost_track_ratio:.0%}"
        )


class VideoQualityAnalyzer:
    """Computes QualityReport from a GameTimeline. No external dependencies."""

    def analyze(self, timeline: GameTimeline, config: Phase1Config) -> QualityReport:
        live = timeline.records.filter(~pl.col("in_replay"))
        total = timeline.live_frames
        players = live.filter(IS_PLAYER, pl.col("is_in_court"))
        # Frames with no player count too: they are the ones the analysis failed on.
        frames_ok = players.group_by("frame_idx").len().filter(pl.col("len") >= config.min_players_per_frame).height
        ball_frames = live.filter(IS_BALL, ~pl.col("interpolated"))["frame_idx"].n_unique()
        return QualityReport(
            video_path=timeline.video_path,
            total_frames=timeline.total_frames,
            court_length_m=timeline.court_length_m,
            court_width_m=timeline.court_width_m,
            replay_count=len(timeline.replays),
            replay_frames=timeline.replay_frames,
            replay_seconds=timeline.replay_frames / timeline.fps,
            avg_detections_per_frame=players.height / total if total > 0 else 0.0,
            frames_below_min_players=max(total - frames_ok, 0),
            track_id_switch_count=_id_switches(players),
            ball_visibility_ratio=min(ball_frames / total, 1.0) if total > 0 else 0.0,
            avg_track_confidence=live.select(pl.col("confidence").mean()).item() or 0.0,
            lost_track_ratio=_lost_track_ratio(live.filter(IS_PLAYER), timeline.replays),
        )


def _lost_track_ratio(players: pl.DataFrame, replays: Sequence[Replay]) -> float:
    """Live frames inside the life of each track (first to last detection) with no detection, over those lives."""
    lives = players.group_by("track_id").agg(first=pl.col("frame_idx").min(), last=pl.col("frame_idx").max()).select("first", "last")
    span = sum(last - first + 1 - sum(len(replay.frames) for replay in replays if first < replay.first_frame_idx < last)
               for first, last in lives.iter_rows())
    return 1 - players.height / span if span else 0.0


def _id_switches(players: pl.DataFrame) -> int:
    """An estimate of how many change their number: those who appear in a frame, up to as many as have disappeared from the
    last one with somebody in it."""
    order = pl.col("frame_idx").rank("dense").cast(pl.Int64)
    goes_on = pl.col("order").diff().over("track_id") == 1
    by_frame = players.sort("frame_idx").with_columns(order=order).with_columns(goes_on=goes_on).group_by("order").agg(
        here=pl.len(), still=pl.col("goes_on").sum()).sort("order")
    switched = pl.min_horizontal("here", pl.col("here").shift()) - pl.col("still")
    return int(by_frame.select(switched.slice(1).sum()).item())
