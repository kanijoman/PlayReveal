"""Ball in hand vs in flight (#36).

The floor homography only holds for points on the floor. A ball at a player's hands is
where the player stands (to within an arm), so it takes the holder's court position and moves like
them; a ball in the air has no floor position at all, so it is flagged and carries neither a position
nor a speed instead of those of its floor projection. Needs calibrated positions.

Held = the ball stays inside the same player's (widened) image box long enough; a pass
that merely crosses a defender's box in the image does not qualify.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Sequence

from playreveal.config import BallContactConfig
from playreveal.detection.models import DetectionClass
from playreveal.export.models import EnrichedTrackRecord

_IN_FLIGHT: dict[str, object] = {
    "ball_in_flight": True, "court_pos": None, "is_in_court": True,
    "velocity_ms": None, "acceleration_ms2": 0.0, "heading_deg": None, "is_stationary": None,
}
_OF_THE_HOLDER = ("court_pos", "is_in_court", "velocity_ms", "acceleration_ms2", "heading_deg", "is_stationary")


def players_by_frame(records: Iterable[EnrichedTrackRecord]) -> dict[int, list[EnrichedTrackRecord]]:
    """The records of the players of each frame; one without any is left out."""
    players: dict[int, list[EnrichedTrackRecord]] = defaultdict(list)
    for r in records:
        if r.detection_class == DetectionClass.PLAYER:
            players[r.frame_idx].append(r)
    return players


def in_the_hands_of(holder: EnrichedTrackRecord, ball: EnrichedTrackRecord) -> EnrichedTrackRecord:
    """*ball* exactly where its holder stands, moving like them."""
    return ball.model_copy(update={name: getattr(holder, name) for name in _OF_THE_HOLDER})


def _holder(ball: EnrichedTrackRecord, players: Sequence[EnrichedTrackRecord], margin_frac: float) -> int | None:
    """Index in *players* of the player whose widened box contains the ball centre (nearest centre)."""
    cx, cy = ball.bbox.center
    best: tuple[float, int] | None = None
    for i, p in enumerate(players):
        m = margin_frac * p.bbox.height
        if p.bbox.x_min - m <= cx <= p.bbox.x_max + m and p.bbox.y_min - m <= cy <= p.bbox.y_max + m:
            px, py = p.bbox.center
            dist = math.hypot(cx - px, cy - py)
            if best is None or dist < best[0]:
                best = (dist, i)
    return None if best is None else best[1]


def _held_flags(candidates: list[tuple[int, int | None]], min_frames: int, gap_frames: int) -> list[bool]:
    """Per ball record (in frame order): is it part of a long enough run on one player?

    *candidates* is (frame, holder track id or None). A run continues while the holder is the
    same and the frames are at most *gap_frames* apart.
    """
    flags = [False] * len(candidates)
    start = 0
    for i in range(1, len(candidates) + 1):
        broken = (i == len(candidates) or candidates[i][1] != candidates[start][1]
                  or candidates[i][0] - candidates[i - 1][0] > gap_frames)
        if broken:
            holder = candidates[start][1]
            if holder is not None and candidates[i - 1][0] - candidates[start][0] + 1 >= min_frames:
                flags[start:i] = [True] * (i - start)
            start = i
    return flags


def _frames_at_least(seconds: float, fps: float) -> int:
    """Whole frames that last at least *seconds* (float noise ignored: 0.3 s at 10 fps is 3)."""
    return max(1, math.ceil(seconds * fps - 1e-9))


def _frames_at_most(seconds: float, fps: float) -> int:
    """Whole frames that last at most *seconds*."""
    return max(1, math.floor(seconds * fps + 1e-9))


def resolve_ball_contact(
    records: Sequence[EnrichedTrackRecord], *, fps: float, config: BallContactConfig | None = None,
) -> list[EnrichedTrackRecord]:
    """Records with the ball placed at its holder, moving like them, or flagged `ball_in_flight` (input order kept)."""
    cfg = config or BallContactConfig()
    players = players_by_frame(records)
    ball_idx = sorted((i for i, r in enumerate(records) if r.detection_class == DetectionClass.BALL),
                      key=lambda i: records[i].frame_idx)
    holders: list[EnrichedTrackRecord | None] = []
    for i in ball_idx:
        frame_players = players.get(records[i].frame_idx, [])
        k = _holder(records[i], frame_players, cfg.margin_frac)
        holders.append(None if k is None else frame_players[k])
    min_frames, gap_frames = _frames_at_least(cfg.min_contact_s, fps), _frames_at_most(cfg.gap_s, fps)
    candidates = [(records[i].frame_idx, h.track_id if h else None) for i, h in zip(ball_idx, holders, strict=True)]
    flags = _held_flags(candidates, min_frames, gap_frames)
    out = list(records)
    for i, holder, held in zip(ball_idx, holders, flags, strict=True):
        out[i] = (in_the_hands_of(holder, records[i]) if held and holder is not None
                  else records[i].model_copy(update=_IN_FLIGHT))
    return out
