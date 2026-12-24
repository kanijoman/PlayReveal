"""Keep only the people who are in play: drop bench, coaches, table staff and crowd (#70).

The decision is per track and in time, never per frame: a player may leave the court
for a few seconds (throw-in, chase after the ball) and substitutions change who is in
play during the game. A track is in play while a centred window of its positions is
mostly inside the court polygon widened by a margin, with hysteresis (enter above one
share, leave below a lower one). The frames where a position is not known say nothing:
they go with the last one that is, and a track never placed on the court stays.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Sequence

import numpy as np

from playreveal.config import PlayFilterConfig
from playreveal.detection.models import DetectionClass
from playreveal.export.models import EnrichedTrackRecord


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
    """Records of the people in play, or not known to be out of it, in input order. The ball is never filtered.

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
        dropped.update(_out_of_play(records, sorted(indices, key=lambda i: records[i].frame_idx), size, cfg))
    return [rec for i, rec in enumerate(records) if i not in dropped]


def _out_of_play(
    records: Sequence[EnrichedTrackRecord], indices: Sequence[int], size: int, cfg: PlayFilterConfig
) -> Iterator[int]:
    """Which of the records of one track, given by their indices in the order of their frames, are out of play."""
    placed = {i: place.is_in_court(cfg.margin_m) for i in indices if (place := records[i].court_pos) is not None}
    if not placed:
        return
    frames = np.array([records[i].frame_idx for i in placed], dtype=float)
    share = _window_share(frames, np.array(list(placed.values()), dtype=float), size)
    playing = dict(zip(placed, _in_play_mask(share, cfg.enter_fraction, cfg.exit_fraction).tolist(), strict=True))
    keep = next(iter(playing.values()))
    for i in indices:
        keep = playing.get(i, keep)
        if not keep:
            yield i
