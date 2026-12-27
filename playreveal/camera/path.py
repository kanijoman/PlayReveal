"""Where the camera looks in every frame of a video, once it is calibrated (#187).

Placing a frame on the keyframes takes a tenth of a second, so only some are: one every so often and both
sides of each cut. In between the camera is taken to turn and zoom smoothly: in a match that is 0.6 cm away
from placing every frame, and 2.9 cm in the worst hundredth of them (#193).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from playreveal.camera.calibration import MatchCamera
from playreveal.camera.model import CameraViews, to_floor
from playreveal.config import CourtTrackingConfig
from playreveal.court.coordinates import VideoCourt
from playreveal.court.matching import FrameFeatures
from playreveal.court.models import CourtPoint
from playreveal.court.propagation import is_shot_cut
from playreveal.tracking.models import TrackSnapshot
from playreveal.utils.iteration import in_batches

_THREADS, _AHEAD = 8, 16  # frames whose features are extracted at once: they do not depend on each other


@dataclass(frozen=True)
class CameraPath:
    """The camera in the frames of a video where it is known."""

    frames: np.ndarray  # m, their numbers from 0, in order
    views: CameraViews  # one per frame
    cuts: tuple[int, ...]  # first frame of every shot after the first

    def court(self, frame_size: tuple[int, int]) -> VideoCourt:
        """The court in those frames, for what is seen in a video of *frame_size* (width and height, px)."""
        zoom = np.array(self.views.size) / frame_size
        return VideoCourt({number: SeenCourt(self.views, row, zoom) for row, number in enumerate(self.frames.tolist())},
                          frozenset(self.cuts))


@dataclass(frozen=True)
class SeenCourt:
    """The court as the camera sees it in one frame (a `court.coordinates.FrameCourt`)."""

    views: CameraViews
    row: int  # of the frame among them
    zoom: np.ndarray  # from the pixels of the video to those of the views, along each side

    def tracks_to_court(self, snapshots: Sequence[TrackSnapshot]) -> dict[int, CourtPoint]:
        """Where each one stands, by track id; those seen above the horizon are left out."""
        if not snapshots:
            return {}
        feet = np.array([s.bbox.foot_point() for s in snapshots]) * self.zoom
        places = to_floor(self.views.take([self.row]), feet).tolist()
        return {s.track_id: CourtPoint(x_m=x, y_m=y) for s, (x, y) in zip(snapshots, places, strict=True) if x == x}


def follow(camera: MatchCamera, grays: Iterable[np.ndarray], fps: float) -> CameraPath:
    """The camera in every frame of a video, given in order as grey pictures of the analysis size.

    Frames that do not show the hall from where the camera stands are left out, and so are those between them
    and the closest samples that do: the graphic that wipes the picture hides the jump to another shot.
    """
    cuts: list[int] = []
    step = max(1, round(camera.cfg.sample_every_s * fps))  # to the nearest: videos say 24.9989 fps
    samples = _samples(grays, step, camera.track, cuts)
    known = [_between(run) for run in _runs(_located(camera, samples), cuts)]
    if not known:
        return CameraPath(np.empty(0, dtype=int), camera.views.take([]), tuple(cuts))
    return CameraPath(np.concatenate([frames for frames, _ in known]), _joined([views for _, views in known]), tuple(cuts))


def _located(camera: MatchCamera, samples: Iterator[tuple[int, np.ndarray]]) -> dict[int, CameraViews | None]:
    """The camera in every sample, looked for around where it was in the one before; None where it is not found."""
    located: dict[int, CameraViews | None] = {}
    near = None
    for number, features in _features_ahead(camera, samples):
        near = located[number] = camera.locate(features, near)
    return located


def _runs(located: Mapping[int, CameraViews | None], cuts: Iterable[int]) -> list[dict[int, CameraViews]]:
    """The samples where the camera is found one after the other, with no cut in between."""
    runs: list[dict[int, CameraViews]] = [{}]
    starts = set(cuts)
    for number, views in located.items():
        if views is None or number in starts:
            runs.append({})
        if views is not None:
            runs[-1][number] = views
    return [run for run in runs if run]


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
        for batch in in_batches(samples, _AHEAD):
            features = pool.map(camera.see, [grey for _, grey in batch])
            yield from zip([number for number, _ in batch], features, strict=True)


def _between(run: Mapping[int, CameraViews]) -> tuple[np.ndarray, CameraViews]:
    """Every frame from the first sample of a run to its last."""
    at, views = np.array(list(run)), _joined(list(run.values()))
    if len(at) == 1:
        return at, views
    frames = np.arange(at[0], at[-1] + 1)
    middle = Rotation.from_matrix(views.rotations[len(at) // 2])
    turns = (Rotation.from_matrix(views.rotations) * middle.inv()).as_rotvec()
    smooth = PchipInterpolator(at, np.column_stack([turns, np.log(views.focals)]))(frames)
    rotations = (Rotation.from_rotvec(smooth[:, :3]) * middle).as_matrix()
    return frames, CameraViews(rotations, np.exp(smooth[:, 3]), views.position, views.lens, views.size)


def _joined(views: Sequence[CameraViews]) -> CameraViews:
    first = views[0]
    return CameraViews(np.concatenate([v.rotations for v in views]), np.concatenate([v.focals for v in views]),
                       first.position, first.lens, first.size)
