"""From what was seen in a video, once it has gone by, to its timeline."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from playreveal.config import Phase1Config
from playreveal.court.coordinates import VideoCourt
from playreveal.export.models import GameTimeline, Replay
from playreveal.identification.models import TeamKit
from playreveal.signals.enrichment import enrich_video
from playreveal.signals.proximity import close_pairs
from playreveal.tables import RECORDS, as_table
from playreveal.tracking.cleaning import clean_records


def timeline_of(
    video_path: Path, fps: float, tracks: pl.DataFrame, instants: np.ndarray, court: VideoCourt, replays: Sequence[range],
    cfg: Phase1Config, teams: Sequence[TeamKit] = (),
) -> GameTimeline:
    """The timeline of a video from the *tracks* of whoever is seen in it (`tables.IDENTIFIED`) and the *court* they stand on.

    *instants* are those of the frames that were processed (ms), which may be fewer than the container announced.
    """
    records = clean_records(enrich_video(tracks, court, replays, fps=fps, cfg=cfg.motion), fps=fps, cfg=cfg, court=court.size)
    length_m, width_m = court.size if len(court.frames) else (None, None)
    return GameTimeline(
        video_path=str(video_path),
        processed_at=datetime.now(UTC),
        fps=fps,
        total_frames=len(instants),
        court_length_m=length_m,
        court_width_m=width_m,
        replays=[Replay(first_frame_idx=replay[0], last_frame_idx=replay[-1], start_ms=instants[replay[0]],
                        end_ms=instants[replay[-1]]) for replay in replays],
        teams=list(teams),
        records=as_table(records, RECORDS),
        proximity=close_pairs(records, cfg.proximity_max_distance_m),
    )
