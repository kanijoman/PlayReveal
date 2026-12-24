"""The camera of a match from points of the court that a person marked in a few of its keyframes (#188).

For the halls whose lines the model does not know yet. The marks of one keyframe say where the camera stands,
the links to the others take it to all of them, and then everything is adjusted at once, the marks in the place
of the lines. The pictures that the line model learns a new hall from are labelled with this camera.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from playreveal.camera.adjust import (
    Equations,
    Evidence,
    UsualLens,
    adjust,
    free_unknowns,
    least_squares,
    unknowns_of,
)
from playreveal.camera.calibration import (
    CourtNotFoundError,
    MatchCamera,
    check_place,
    join_keyframes,
    look_at,
)
from playreveal.camera.keyframe_map import KeyframeMap, Motions
from playreveal.camera.links import LinkEvidence, pack_links
from playreveal.camera.model import CameraViews, by_unknowns, project
from playreveal.config import CameraConfig, CourtTrackingConfig
from playreveal.court.homography import has_well_spread_quad

_BEHIND_PX = 1e3  # how far off a mark counts when the camera would have it behind


@dataclass(frozen=True)
class FrameMarks:
    """Points of the court marked in one keyframe."""

    court: np.ndarray  # k x 2, m
    pixels: np.ndarray  # k x 2, those of `camera.model.project`: from the top left corner, at the analysis size


@dataclass(frozen=True)
class MarkedPoints:
    """The marks as evidence for the solver: beyond a few *scale_px* a mark counts as a wrong one."""

    view: np.ndarray  # k, the one each of them was marked in
    points: np.ndarray  # k x 3, m
    pixels: np.ndarray  # k x 2
    scale_px: float

    def _look(self, views: CameraViews) -> tuple[CameraViews, np.ndarray, np.ndarray, np.ndarray]:
        """The view of each mark, where it sees the point (k x 1 x 2), how far off (k x 2), and if in front of it."""
        own = views.take(self.view)
        seen, in_front = project(own, self.points[:, None])
        return own, seen, seen[:, 0] - self.pixels, in_front[:, 0]

    def distances(self, views: CameraViews) -> np.ndarray:
        """Pixels from each mark to where the camera has its point."""
        _, _, off, in_front = self._look(views)
        return np.where(in_front, np.linalg.norm(off, axis=1), _BEHIND_PX)

    def cost(self, views: CameraViews) -> float:
        return float(np.log1p((self.distances(views) / self.scale_px) ** 2).sum())

    def equations(self, views: CameraViews) -> Equations:
        own, seen, off, in_front = self._look(views)
        axes = [by_unknowns(own, self.points[:, None], seen, np.broadcast_to(axis, seen.shape)) for axis in np.eye(2)]
        weight = in_front / (self.scale_px**2 + (off**2).sum(axis=1))
        return least_squares(unknowns_of(self.view, len(views)), np.concatenate(axes, axis=1), off,
                             np.repeat(weight[:, None], 2, axis=1))


def pack_marks(marks: Mapping[int, FrameMarks]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The marks of every view in arrays, as `MarkedPoints` takes them."""
    view = np.concatenate([np.full(len(m.court), row) for row, m in marks.items()])
    court = np.concatenate([m.court for m in marks.values()])
    return view, np.column_stack([court, np.zeros(len(court))]), np.concatenate([m.pixels for m in marks.values()])


def calibrate_marked(
    grays: Sequence[np.ndarray], marks: Mapping[int, FrameMarks], cfg: CameraConfig, track: CourtTrackingConfig
) -> MatchCamera:
    """The camera of a match as `calibration.calibrate_match` gives it, from the *marks* in some of its keyframes (by
    their number) instead of their lines. Raises CourtNotFoundError when they do not say where the camera is."""
    features, size, hidden = look_at(grays, track)
    found, motions = join_keyframes(features, size, cfg, track)
    camera = camera_from_marks(found, motions, marks, cfg, track)
    row = found.rows()
    placed = MarkedPoints(*pack_marks({row[k]: m for k, m in marks.items() if k in row}), 1.0).distances(camera)
    return MatchCamera(found.members, [features[i] for i in found.members], camera, float((placed < cfg.agree_px).mean()),
                       hidden, cfg, track)


def camera_from_marks(
    found: KeyframeMap, motions: Motions, marks: Mapping[int, FrameMarks], cfg: CameraConfig, track: CourtTrackingConfig
) -> CameraViews:
    """The camera in the keyframes of *found*, in court axes; *motions* and *marks* go by the number of a keyframe.

    Raises CourtNotFoundError when the marks do not say where the camera is.
    """
    row = found.rows()
    given = {row[keyframe]: m for keyframe, m in marks.items() if keyframe in row}
    enough = {view: m for view, m in given.items() if has_well_spread_quad(m.court, track.anchor_min_triangle_m2)}
    starts = [start for view, m in enough.items() for start in _starts(found.views, view, m, cfg)]
    if not starts:
        raise CourtNotFoundError("hacen falta cuatro puntos, sin tres en la misma recta, en algún fotograma clave")
    packed, links = pack_marks(given), pack_links(found.own(motions), found.views.size, cfg)
    camera = min(starts, key=MarkedPoints(*packed, cfg.marks_stages_px[0][0]).cost)
    free = free_unknowns(len(camera), position=True, lens=True)
    for mark_px, link_px in cfg.marks_stages_px:
        evidence: list[Evidence] = [LinkEvidence(links, link_px), MarkedPoints(*packed, mark_px), UsualLens(cfg.marks_usual_lens)]
        camera = adjust(camera, evidence, free, cfg)
    check_place(camera, cfg)
    return camera


def _starts(views: CameraViews, row: int, marks: FrameMarks, cfg: CameraConfig) -> list[CameraViews]:
    """The whole map as the marks of one of its views place it, for each focal tried."""
    starts = []
    for zoom in np.geomspace(*cfg.marks_zooms, cfg.marks_starts):
        pose = _pose(marks.court, marks.pixels - np.array(views.size) / 2, float(views.focals[row] * zoom))
        if pose is not None:
            turn = views.rotations[row].T @ pose[0]
            starts.append(CameraViews(views.rotations @ turn, views.focals * zoom, pose[1], 0.0, views.size))
    return starts


def _pose(court: np.ndarray, pixels: np.ndarray, focal: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Rotation and position of a camera of that focal that sees those points of the floor at those pixels, from the
    centre of the picture; None when it would be under the floor."""
    import cv2  # noqa: PLC0415 (lazy)

    matrix, _ = cv2.findHomography(court, pixels, 0)
    if matrix is None:
        return None
    seen = np.diag([1 / focal, 1 / focal, 1.0]) @ matrix
    seen = seen / np.sqrt(np.linalg.norm(seen[:, 0]) * np.linalg.norm(seen[:, 1]))
    seen = seen * np.sign((seen @ np.append(court.mean(axis=0), 1))[2])  # what it sees is in front of it
    left, _, right = np.linalg.svd(np.column_stack([seen[:, 0], seen[:, 1], np.cross(seen[:, 0], seen[:, 1])]))
    rotation = left @ np.diag([1.0, 1.0, np.linalg.det(left @ right)]) @ right
    position = -rotation.T @ seen[:, 2]
    return (rotation, position) if position[2] > 0 else None
