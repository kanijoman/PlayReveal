"""Which shots of a broadcast are replays (#19): those that show again, in order, what an earlier shot did.

A replay is the same recording, a little slower or faster and without the score bar: each of its pictures is almost
one of the play, and the next ones follow. In live play nobody is ever again where they all were.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from itertools import groupby, pairwise

import numpy as np

from playreveal.broadcast.pictures import PictureLog, SmallPictures
from playreveal.config import CourtTrackingConfig, ReplayConfig


def find_replays(log: PictureLog, cuts: Iterable[int], cfg: ReplayConfig, track: CourtTrackingConfig) -> list[range]:
    """The frames of the replays of a video that has gone by, each with the graphics that lead to it and leave it.

    *cuts* are the first frames of its shots after the first. Several replays in a row are one stretch.
    """
    shots = [range(first, end) for first, end in pairwise([0, *sorted(cuts), log.frames])]
    if len(shots) < 2:
        return []
    pictures, again = log.small_pictures(track), []
    for shot in shots:
        numbers = range(-(-shot.start // log.step), -(-shot.stop // log.step))  # of the small pictures in it
        too_short = len(shot) < cfg.min_shot_s * log.fps
        again.append(None if too_short else _Shot(pictures, numbers, log.own_step, cfg).share_seen_before() >= cfg.min_share)
    return _stretches(shots, again)


def _stretches(shots: Sequence[range], again: Sequence[bool | None]) -> list[range]:
    """The shots that are seen again, joined to those next to them that are too short to tell (None)."""
    stretches = []
    for live, group in groupby(zip(shots, again, strict=True), key=lambda pair: pair[1] is False):
        together = list(group)
        if not live and any(seen for _, seen in together):
            stretches.append(range(together[0][0].start, together[-1][0].stop))
    return stretches


class _Shot:
    """The pictures of a shot that are looked for in the earlier ones: those where something moves."""

    def __init__(self, pictures: SmallPictures, numbers: range, own_step: int, cfg: ReplayConfig) -> None:
        self._pictures, self._cfg, self._limit = pictures, cfg, numbers.start
        self._numbers = np.arange(numbers.start, numbers.stop, cfg.look_every)
        self._own = pictures.own_change(self._numbers, own_step)
        self._moving = self._own >= cfg.min_own_change

    def share_seen_before(self) -> float:
        """Of them, the share that goes on, in order, with the pictures of an earlier shot."""
        if self._limit == 0 or not self._moving.any():
            return 0.0
        twins, change = self._pictures.most_alike(self._numbers, self._limit)
        change = np.divide(change, self._own, out=np.ones_like(change), where=self._moving)
        seen = np.zeros(len(self._numbers), bool)
        for start in np.flatnonzero(change < self._cfg.max_change).tolist():
            if not seen[start]:
                chain = {start: change[start], **self._follow(start, twins[start], -1), **self._follow(start, twins[start], 1)}
                if len(chain) >= self._cfg.min_chain and np.mean(list(chain.values())) < self._cfg.max_mean_change:
                    seen[list(chain)] = True
        return float(seen.sum() / self._moving.sum())

    def _follow(self, start: int, twin: int, way: int) -> dict[int, float]:
        """The pictures after one of them (or before, if *way* is -1) that go on with those after its twin, and how much
        each changes for what it changes by itself."""
        slowest, fastest = (max(1, round(speed * self._cfg.look_every)) for speed in self._cfg.speeds)
        found: dict[int, float] = {}
        at = start + way
        while 0 <= at < len(self._numbers) and self._moving[at]:
            ahead = twin + way * np.arange(slowest, fastest + 1)
            ahead = ahead[(ahead >= 0) & (ahead < self._limit)]
            if not len(ahead):
                break
            change = self._pictures.changed(self._numbers[at], ahead) / self._own[at]
            if change.min() >= self._cfg.max_change:
                break
            twin, found[at] = ahead[change.argmin()], change.min()
            at += way
        return found
