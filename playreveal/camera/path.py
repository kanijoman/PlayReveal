"""Where the camera looks in every frame of a video, once it is calibrated (#187).

Placing a frame on the keyframes takes a tenth of a second, so only some are: one every so often and both
sides of each cut. In between the camera is taken to turn and zoom smoothly: on the bench that is 1 cm away
from placing every frame with the camera at rest, and 5 to 7 cm in the fastest turns.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import islice, pairwise

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from playreveal.camera.calibration import MatchCamera
from playreveal.camera.model import CameraViews
from playreveal.config import CourtTrackingConfig, seconds_to_frames
from playreveal.court.matching import FrameFeatures
from playreveal.court.propagation import is_shot_cut

_THREADS, _AHEAD = 8, 16  # frames whose features are extracted at once: they do not depend on each other


@dataclass(frozen=True)
class CameraPath:
    """The camera in the frames of a video where it is known."""

    frames: np.ndarray  # m, their numbers from 0, in order
    views: CameraViews  # one per frame
    cuts: tuple[int, ...]  # first frame of every shot after the first


def follow(camera: MatchCamera, grays: Iterable[np.ndarray], fps: float) -> CameraPath:
    """The camera in every frame of a video, given in order as grey pictures of the analysis size.

    Frames that do not show the hall from where the camera stands, and those of a shot whose samples are too
    far apart to suppose how it got from one to the next, are left out.
    """
    cuts: list[int] = []
    placed = _placed(camera, _samples(grays, seconds_to_frames(camera.cfg.sample_every_s, fps), camera.track, cuts))
    gap = max(1, int(camera.cfg.sample_max_gap_s * fps))
    shots = [_between([n for n in placed if start <= n < end], placed, gap)
             for start, end in pairwise([0, *cuts, max(placed, default=0) + 1])]
    known = [shot for shot in shots if shot is not None]
    if not known:
        return CameraPath(np.empty(0, dtype=int), camera.views.take([]), tuple(cuts))
    return CameraPath(np.concatenate([frames for frames, _ in known]), _joined([views for _, views in known]), tuple(cuts))


def _placed(camera: MatchCamera, samples: Iterator[tuple[int, np.ndarray]]) -> dict[int, CameraViews]:
    """The camera in the samples that show the hall, looked for around where it was in the one before."""
    placed: dict[int, CameraViews] = {}
    near = None
    for number, features in _features_ahead(camera, samples):
        near = camera.locate(features, near)
        if near is not None:
            placed[number] = near
    return placed


def _samples(
    grays: Iterable[np.ndarray], step: int, track: CourtTrackingConfig, cuts: list[int]
) -> Iterator[tuple[int, np.ndarray]]:
    """The frames to place: one in *step*, the first of each shot and its last. Adds the cuts it goes by to *cuts*."""
    number, last, before = -1, -step, None
    for number, grey in enumerate(grays):  # noqa: B007 (used after the loop)
        if before is not None and is_shot_cut(before, grey, track):
            cuts.append(number)
            if last < number - 1:
                yield number - 1, before
            last = number - step
        if number - last >= step:
            yield number, grey
            last = number
        before = grey
    if before is not None and last < number:
        yield number, before


def _features_ahead(
    camera: MatchCamera, samples: Iterator[tuple[int, np.ndarray]]
) -> Iterator[tuple[int, FrameFeatures]]:
    with ThreadPoolExecutor(_THREADS) as pool:
        while batch := list(islice(samples, _AHEAD)):
            features = pool.map(camera.see, [grey for _, grey in batch])
            yield from zip([number for number, _ in batch], features, strict=True)


def _between(
    samples: Sequence[int], placed: dict[int, CameraViews], gap: int
) -> tuple[np.ndarray, CameraViews] | None:
    """Every frame of one shot from its first sample to its last, but for those between two over *gap* apart."""
    if not samples:
        return None
    views, at = _joined([placed[n] for n in samples]), np.array(samples)
    if len(at) == 1:
        return at, views
    every = np.arange(at[0], at[-1] + 1)
    after = np.searchsorted(at, every).clip(1)
    frames = every[np.isin(every, at) | (at[after] - at[after - 1] <= gap)]
    middle = Rotation.from_matrix(views.rotations[len(at) // 2])
    turns = (Rotation.from_matrix(views.rotations) * middle.inv()).as_rotvec()
    smooth = PchipInterpolator(at, np.column_stack([turns, np.log(views.focals)]))(frames)
    rotations = (Rotation.from_rotvec(smooth[:, :3]) * middle).as_matrix()
    return frames, CameraViews(rotations, np.exp(smooth[:, 3]), views.position, views.lens, views.size)


def _joined(views: Sequence[CameraViews]) -> CameraViews:
    first = views[0]
    return CameraViews(np.concatenate([v.rotations for v in views]), np.concatenate([v.focals for v in views]),
                       first.position, first.lens, first.size)
