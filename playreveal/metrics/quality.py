"""Video quality analyser: computes QA metrics from a GameTimeline.

Stateless — all computation derives from the GameTimeline data structure. Only the live play is judged: replays
are not play to see (#19).
"""

from __future__ import annotations

import enum
from collections import Counter
from collections.abc import Iterable, Sequence

from pydantic import BaseModel

from playreveal.config import Phase1Config
from playreveal.detection.models import DetectionClass
from playreveal.export.models import EnrichedTrackRecord, GameTimeline, Replay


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


def _lost_track_ratio(player_records: Iterable[EnrichedTrackRecord], replays: Sequence[Replay]) -> float:
    """Live frames inside the life of each track (first to last detection) with no detection, over those lives."""
    frames_by_track: dict[int, list[int]] = {}
    for r in player_records:
        frames_by_track.setdefault(r.track_id, []).append(r.frame_idx)
    span = lost = 0
    for frames in frames_by_track.values():
        first, last = min(frames), max(frames)
        life = last - first + 1 - sum(len(replay.frames) for replay in replays if first < replay.first_frame_idx < last)
        span += life
        lost += life - len(set(frames))
    return lost / span if span else 0.0


class VideoQualityAnalyzer:
    """Computes QualityReport from a GameTimeline. No external dependencies."""

    def analyze(self, timeline: GameTimeline, config: Phase1Config) -> QualityReport:
        replayed = timeline.replayed_frames()
        records = [r for r in timeline.records if r.frame_idx not in replayed]
        total = timeline.total_frames - len(replayed)
        player_records = [
            r for r in records
            if r.detection_class == DetectionClass.PLAYER and r.is_in_court
        ]
        players_per_frame: Counter[int] = Counter(r.frame_idx for r in player_records)
        # Frames with no player count too: they are the ones the analysis failed on.
        frames_ok = sum(1 for c in players_per_frame.values() if c >= config.min_players_per_frame)
        frames_below = max(total - frames_ok, 0)
        avg_per_frame = len(player_records) / total if total > 0 else 0.0

        ball_frames = {
            r.frame_idx for r in records
            if r.detection_class == DetectionClass.BALL and not r.interpolated
        }
        ball_ratio = min(len(ball_frames) / total, 1.0) if total > 0 else 0.0

        avg_conf = sum(r.confidence for r in records) / len(records) if records else 0.0
        lost_ratio = _lost_track_ratio(
            (r for r in records if r.detection_class == DetectionClass.PLAYER), timeline.replays)

        id_switches = self._count_id_switches(player_records)

        return QualityReport(
            video_path=timeline.video_path,
            total_frames=timeline.total_frames,
            replay_count=len(timeline.replays),
            replay_frames=len(replayed),
            replay_seconds=len(replayed) / timeline.fps,
            avg_detections_per_frame=avg_per_frame,
            frames_below_min_players=frames_below,
            track_id_switch_count=id_switches,
            ball_visibility_ratio=ball_ratio,
            avg_track_confidence=avg_conf,
            lost_track_ratio=lost_ratio,
        )

    def _count_id_switches(self, player_records: list) -> int:  # type: ignore[type-arg]
        """Estimate ID switches by counting track_id changes per frame sequence."""
        if not player_records:
            return 0
        # Group by frame and count unique IDs; large drops suggest ID switches.
        frame_ids: dict[int, set[int]] = {}
        for r in player_records:
            frame_ids.setdefault(r.frame_idx, set()).add(r.track_id)

        sorted_frames = sorted(frame_ids.keys())
        switches = 0
        for i in range(1, len(sorted_frames)):
            prev_ids = frame_ids[sorted_frames[i - 1]]
            curr_ids = frame_ids[sorted_frames[i]]
            appeared = curr_ids - prev_ids
            disappeared = prev_ids - curr_ids
            switches += min(len(appeared), len(disappeared))
        return switches
