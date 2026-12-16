"""Keep only the people who are in play: drop bench, coaches, table staff and crowd (#70).

The decision is per track and in time, never per frame: a player may leave the court
for a few seconds (throw-in, chase after the ball) and substitutions change who is in
play during the game. A track is in play while a centred window of its positions is
mostly inside the court polygon widened by a margin, with hysteresis (enter above one
share, leave below a lower one). Needs calibrated positions (court metres).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from playreveal.config import PlayFilterConfig
from playreveal.court.models import COURT_LENGTH_M, COURT_WIDTH_M
from playreveal.detection.models import DetectionClass
from playreveal.export.models import EnrichedTrackRecord


def _on_court(rec: EnrichedTrackRecord, margin: float) -> bool:
    return (-margin <= rec.court_pos.x_m <= COURT_LENGTH_M + margin
            and -margin <= rec.court_pos.y_m <= COURT_WIDTH_M + margin)


def _window_share(frames: np.ndarray, flags: np.ndarray, size: int) -> np.ndarray:
    """Share of True flags among the records within *size* frames centred on each record.

    The window is measured in frames, not records: ByteTrack recovers an id after detection
    gaps without emitting records for the absence, so N records are not N frames of time.
    """
    half = size / 2
    lo = np.searchsorted(frames, frames - half, side="left")
    hi = np.searchsorted(frames, frames + half, side="right")
    cumulative = np.concatenate(([0.0], np.cumsum(flags)))
    share: np.ndarray = (cumulative[hi] - cumulative[lo]) / (hi - lo)
    return share


def _in_play_mask(share: np.ndarray, enter: float, leave: float) -> np.ndarray:
    mask = np.zeros(len(share), dtype=bool)
    playing = False
    for i, value in enumerate(share):
        playing = value >= enter if not playing else value >= leave
        mask[i] = playing
    return mask


def filter_in_play(
    records: Sequence[EnrichedTrackRecord], *, fps: float, config: PlayFilterConfig | None = None
) -> list[EnrichedTrackRecord]:
    """Records of the people in play, in input order. The ball is never filtered.

    *fps* is the effective rate of the processed stream (frame_idx counts its frames).
    """
    cfg = config or PlayFilterConfig()
    size = max(1, round(cfg.window_s * fps))
    by_track: dict[int, list[int]] = defaultdict(list)
    for i, rec in enumerate(records):
        if rec.detection_class != DetectionClass.BALL:
            by_track[rec.track_id].append(i)
    dropped: set[int] = set()
    for indices in by_track.values():
        indices.sort(key=lambda i: records[i].frame_idx)
        frames = np.array([records[i].frame_idx for i in indices], dtype=float)
        flags = np.array([_on_court(records[i], cfg.margin_m) for i in indices], dtype=float)
        mask = _in_play_mask(_window_share(frames, flags, size), cfg.enter_fraction, cfg.exit_fraction)
        dropped.update(i for i, keep in zip(indices, mask, strict=True) if not keep)
    return [rec for i, rec in enumerate(records) if i not in dropped]
