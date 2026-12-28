"""The pictures of a whole video, kept very small while it goes by, to tell later which of them had been seen before (#19)."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping

import numpy as np

from playreveal.config import CourtTrackingConfig, ReplayConfig
from playreveal.court.overlay import static_overlay_mask

_SIZE = (80, 45)  # px: with 64 x 36 a replay was lost and live play looked more like itself
_BLOCK = 5  # px: a picture is looked for by the means of squares of this side
_HIDDEN = 0.25  # a small pixel is of a graphic from this share of it
_BATCH = 256  # pictures looked for at a time


class SmallPictures:
    """Pictures of a video taken at regular intervals, by their number, compared without the burnt-in graphics."""

    def __init__(self, pixels: np.ndarray, visible: np.ndarray, levels: int) -> None:
        self._pixels, self._visible, self._levels = pixels.reshape(len(pixels), -1), visible.ravel(), levels
        self._looks = _looks(pixels, visible)

    def changed(self, first: np.ndarray | int, second: np.ndarray) -> np.ndarray:
        """The share of the picture that is not the same in *first* as in each of *second*."""
        before, after = self._pixels[first], self._pixels[second]
        differs = np.maximum(before, after) - np.minimum(before, after) > self._levels
        return np.asarray((differs & self._visible).sum(axis=-1) / max(1, self._visible.sum()))

    def own_change(self, numbers: np.ndarray, away: int) -> np.ndarray:
        """How much each picture changes by itself: against the one *away* before it or after, the one more like it."""
        change = np.ones(len(numbers))
        for other in (numbers - away, numbers + away):
            there = (other >= 0) & (other < len(self._pixels))
            change[there] = np.minimum(change[there], self.changed(numbers[there], other[there]))
        return change

    def most_alike(self, numbers: np.ndarray, limit: int) -> tuple[np.ndarray, np.ndarray]:
        """The picture before *limit* that is the most like each one, and the share that changes between them."""
        batches = np.split(numbers, range(_BATCH, len(numbers), _BATCH))
        best = np.concatenate([(self._looks[batch] @ self._looks[:limit].T).argmax(axis=1) for batch in batches])
        near = np.clip(best[:, None] + np.arange(-2, 3), 0, limit - 1)  # the means are coarse: it may be the next one
        change = np.stack([self.changed(numbers, others) for others in near.T], axis=1)
        closest = change.argmin(axis=1)[:, None]
        return np.take_along_axis(near, closest, axis=1)[:, 0], np.take_along_axis(change, closest, axis=1)[:, 0]


def _looks(pixels: np.ndarray, visible: np.ndarray) -> np.ndarray:
    """The means of the squares of each picture as a direction: neither its brightness nor its contrast count."""
    height, width = visible.shape
    rows, columns = height // _BLOCK, width // _BLOCK
    weight = visible.reshape(rows, _BLOCK, columns, _BLOCK).sum(axis=(1, 3))
    used = weight > _BLOCK**2 / 2
    looks = np.empty((len(pixels), int(used.sum())), np.float32)
    for start in range(0, len(pixels), _BATCH):
        squares = (pixels[start : start + _BATCH] * visible).reshape(-1, rows, _BLOCK, columns, _BLOCK)
        looks[start : start + _BATCH] = squares.sum(axis=(2, 4), dtype=np.float32)[:, used] / weight[used]
    looks -= looks.mean(axis=1, keepdims=True)
    looks /= np.linalg.norm(looks, axis=1, keepdims=True) + 1e-6
    return looks


class PictureLog:
    """What is kept of a video while it goes by: a small picture every so often, and a few whole ones.

    If it goes by in parts, each has a log of its own, that *first*, the number of its first frame, and *total*, those that
    all the video should have, keep in step with the others; `add` puts them together in the log of the video (#17).
    """

    def __init__(self, fps: float, cfg: ReplayConfig, *, first: int = 0, total: int = 0) -> None:
        self.fps, self.frames = fps, first  # the number of the next one
        self.step = max(1, round(cfg.picture_every_s * fps))  # frames from one small picture to the next
        self.own_step = max(1, round(cfg.own_change_s * fps / self.step))  # pictures to where its own change is measured
        self._cfg = cfg
        self._pixels = bytearray()
        self._views: dict[int, np.ndarray] = {}  # by their number
        self._view_step = max(1, round(cfg.graphics_every_s * fps))
        while total > cfg.graphics_views * self._view_step:
            self._view_step *= 2

    def watch(self, grays: Iterable[np.ndarray]) -> Iterator[np.ndarray]:
        """The grey pictures of the video, given in order, as they come: each once it is noted down."""
        import cv2  # noqa: PLC0415 (lazy)

        for grey in grays:
            if self.frames % self.step == 0:
                self._pixels += cv2.resize(grey, _SIZE, interpolation=cv2.INTER_AREA).tobytes()
            if self.frames % self._view_step == 0:
                self._views[self.frames] = grey
                self._spread()
            self.frames += 1
            yield grey

    def kept(self) -> dict[str, np.ndarray]:
        """All that `add` needs to know of the frames gone by."""
        return {"small": self._small(), "views": np.array(list(self._views.values())), "view_numbers": np.array(list(self._views), int)}

    def add(self, kept: Mapping[str, np.ndarray], frames: int) -> None:
        """The next *frames* have gone by, of which another log has *kept* that."""
        self._pixels += kept["small"].tobytes()
        self._views.update(zip(kept["view_numbers"].tolist(), kept["views"], strict=True))
        self._spread()
        self.frames += frames

    def _spread(self) -> None:
        """Leave as many whole pictures as asked for at the most, all as far apart."""
        while len(self._views) > self._cfg.graphics_views:
            self._view_step *= 2
            self._views = {number: view for number, view in self._views.items() if number % self._view_step == 0}

    def _small(self) -> np.ndarray:
        return np.frombuffer(self._pixels, np.uint8).reshape(-1, _SIZE[1], _SIZE[0])

    def small_pictures(self, track: CourtTrackingConfig) -> SmallPictures:
        """Those kept so far. *track* says how the burnt-in graphics are told from the hall."""
        return SmallPictures(self._small(), self._visible(track), self._cfg.changed_levels)

    def _visible(self, track: CourtTrackingConfig) -> np.ndarray:
        """The small pixels that no graphic covers: all of them if nothing tells the graphics from the hall."""
        import cv2  # noqa: PLC0415 (lazy)

        hidden = static_overlay_mask(list(self._views.values()), track)
        if hidden is None:
            return np.ones(_SIZE[::-1], bool)
        covered = cv2.resize(hidden.astype(np.float32), _SIZE, interpolation=cv2.INTER_AREA) >= _HIDDEN
        gap = np.ones(self._cfg.graphics_gap[::-1], np.uint8)
        return np.asarray(cv2.morphologyEx(covered.astype(np.uint8), cv2.MORPH_CLOSE, gap) == 0)
