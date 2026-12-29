"""What is left of the records once the ball is resolved and the short tracks and the people out of play go."""

from __future__ import annotations

import polars as pl

from playreveal.config import Phase1Config
from playreveal.court.models import OFFICIAL_COURT, CourtSize
from playreveal.detection.models import DetectionClass
from playreveal.tracking.ball_interpolation import interpolate_ball
from playreveal.tracking.ball_state import resolve_ball_contact
from playreveal.tracking.play_filter import filter_in_play


def filter_short_tracks(records: pl.DataFrame, min_track_frames: int) -> pl.DataFrame:
    """The *records* without the tracks seen in fewer than *min_track_frames*: in the live play and in the replays, each
    on its own, because the same number may go on from one to the other."""
    return records.filter(pl.len().over("track_id", "in_replay") >= min_track_frames)


def clean_records(
    records: pl.DataFrame, *, fps: float, cfg: Phase1Config, court: CourtSize = OFFICIAL_COURT
) -> pl.DataFrame:
    """The *records* (`tables.DRAFT`) with the gaps of the ball filled and without short tracks nor people out of play, in
    the order of their frames."""
    resolved = resolve_ball_contact(records, fps=fps, config=cfg.ball_contact)
    kept = filter_short_tracks(interpolate_ball(resolved, fps=fps, cfg=cfg, court=court), cfg.min_track_frames)
    if cfg.drop_out_of_play:
        kept = kept.filter(pl.col("detection_class") != DetectionClass.OTHER)
        kept = filter_in_play(kept, fps=fps, config=cfg.play_filter, court=court)
    return kept.sort("frame_idx", maintain_order=True)
