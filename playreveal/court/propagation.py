"""Carry a court homography from an anchored frame to its neighbours with image features (#20).

The anchor is a frame whose image -> court homography is known (manual points). Between two frames
the camera motion is a homography of the pixels, estimated from features that stay on the court
(RANSAC discards the players, who move against it); chaining those motions from the anchor registers
the court on the frames around it. The chain ends at a shot cut or when a motion cannot be trusted:
a registration that is not known is better than one that is wrong.

Matrices map image pixels to court metres. Frames are grey images of the resolution the anchor uses.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from playreveal.config import CourtTrackingConfig

_LK_WINDOW = (21, 21)
_LK_PYRAMID_LEVELS = 3
_HISTOGRAM_BINS = 64
_FEATURE_QUALITY = 0.01
_MIN_MATCHES = 4  # a homography needs four correspondences


@dataclass(frozen=True)
class FrameMotion:
    """Homography moving the pixels of the first frame onto the second, and how well it was backed."""

    matrix: np.ndarray
    inliers: int
    inlier_ratio: float


def static_overlay_mask(grays: Sequence[np.ndarray], cfg: CourtTrackingConfig) -> np.ndarray | None:
    """Pixels of burnt-in graphics (score bar, logo): the ones that do not change while the camera moves.

    True where a feature must not be taken. None when the clip cannot tell graphics from court: too
    few frames, or a camera that hardly moves (most of the picture is static).
    """
    import cv2

    if len(grays) < cfg.overlay_min_frames:
        return None
    picks = np.unique(np.linspace(0, len(grays) - 1, min(len(grays), cfg.overlay_sample_frames)).astype(int))
    spread = np.stack([grays[i] for i in picks]).astype(np.float32).std(axis=0)
    still = (spread < cfg.overlay_max_std).astype(np.uint8)
    if still.mean() > cfg.overlay_max_fraction:
        return None
    still = cv2.morphologyEx(still, cv2.MORPH_OPEN, np.ones((cfg.overlay_open_px,) * 2, np.uint8))
    still = cv2.dilate(still, np.ones((cfg.overlay_dilate_px,) * 2, np.uint8))
    return still.astype(bool)


def _track_features(
    prev: np.ndarray, cur: np.ndarray, cfg: CourtTrackingConfig, overlay: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """Features of *prev* with where they are in *cur*, keeping those that track forward and back."""
    import cv2

    if overlay is not None and overlay.shape != prev.shape:
        raise ValueError(f"overlay mask is {overlay.shape} but the frames are {prev.shape}")
    empty = np.empty((0, 2), np.float32)
    allowed = None if overlay is None else (~overlay).astype(np.uint8) * 255
    start = cv2.goodFeaturesToTrack(
        prev, cfg.max_features, _FEATURE_QUALITY, cfg.min_feature_distance_px, mask=allowed
    )
    if start is None:
        return empty, empty
    moved, ok_fwd, _ = cv2.calcOpticalFlowPyrLK(
        prev, cur, start, None, winSize=_LK_WINDOW, maxLevel=_LK_PYRAMID_LEVELS
    )
    back, ok_back, _ = cv2.calcOpticalFlowPyrLK(
        cur, prev, moved, None, winSize=_LK_WINDOW, maxLevel=_LK_PYRAMID_LEVELS
    )
    round_trip = np.linalg.norm((start - back).reshape(-1, 2), axis=1)
    keep = (ok_fwd.ravel() == 1) & (ok_back.ravel() == 1) & (round_trip <= cfg.max_round_trip_px)
    return start.reshape(-1, 2)[keep], moved.reshape(-1, 2)[keep]


def estimate_motion(
    prev: np.ndarray, cur: np.ndarray, cfg: CourtTrackingConfig, overlay: np.ndarray | None = None
) -> FrameMotion | None:
    """Homography from *prev* to *cur* (grey frames), or None when it cannot be trusted.

    *overlay* (see `static_overlay_mask`) marks pixels that must not give features.
    """
    import cv2

    src, dst = _track_features(prev, cur, cfg, overlay)
    if len(src) < max(_MIN_MATCHES, cfg.min_inliers):
        return None
    matrix, mask = cv2.findHomography(src, dst, cv2.RANSAC, cfg.ransac_threshold_px)
    if matrix is None or mask is None:
        return None
    inliers = int(mask.sum())
    ratio = inliers / len(src)
    if inliers < cfg.min_inliers or ratio < cfg.min_inlier_ratio:
        return None
    return FrameMotion(matrix=np.asarray(matrix, dtype=np.float64), inliers=inliers, inlier_ratio=ratio)


def is_shot_cut(prev: np.ndarray, cur: np.ndarray, cfg: CourtTrackingConfig) -> bool:
    """True when the grey histograms of two consecutive frames barely correlate (another camera)."""
    import cv2

    hists = [cv2.calcHist([img], [0], None, [_HISTOGRAM_BINS], [0, 256]) for img in (prev, cur)]
    correlation = cv2.compareHist(hists[0], hists[1], cv2.HISTCMP_CORREL)
    return not correlation >= cfg.cut_min_correlation  # a flat histogram gives NaN: also a cut


def propagate(
    anchor: np.ndarray,
    frames: Sequence[tuple[int, np.ndarray]],
    cfg: CourtTrackingConfig,
    overlay: np.ndarray | None = None,
) -> dict[int, np.ndarray]:
    """Homography of each frame reached from the anchor, which is the first of *frames*.

    *frames* are (index, grey image) in the order to walk: ascending to go forward in time,
    descending to go back. The walk stops at the first cut or untrusted motion. *overlay* is the
    static graphics mask of the clip.
    """
    if not frames:
        return {}
    result: dict[int, np.ndarray] = {frames[0][0]: np.array(anchor, dtype=np.float64)}
    current = result[frames[0][0]]
    for (_, prev), (index, cur) in zip(frames, frames[1:], strict=False):
        motion = None if is_shot_cut(prev, cur, cfg) else estimate_motion(prev, cur, cfg, overlay)
        if motion is None:
            break
        current = current @ np.linalg.inv(motion.matrix)
        current = current / current[2, 2]
        result[index] = current
    return result
