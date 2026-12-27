"""Carry a court homography from an anchored frame to its neighbours with image features (#20).

The anchor is a frame whose image -> court homography is known (manual points). Between two frames
the camera motion is a homography of the pixels, estimated from features that stay on the court
(RANSAC discards the players, who move against it); chaining those motions from the anchor registers
the court on the frames around it. The chain ends at a shot cut or when a motion cannot be trusted:
a registration that is not known is better than one that is wrong.

Matrices map image pixels to court metres. Frames are grey images of the resolution the anchor uses.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import TypeVar

import numpy as np

from playreveal.config import CourtTrackingConfig
from playreveal.court.matching import (
    FrameFeatures,
    FrameMotion,
    agreed_motion,
    extract_features,
    match_frames,
)

_LK_WINDOW = (21, 21)
_LK_PYRAMID_LEVELS = 3
_FEATURE_QUALITY = 0.01
_MIN_MATCHES = 4  # a homography needs four correspondences
_T = TypeVar("_T")

__all__ = ["FrameMotion", "estimate_motion", "is_shot_cut", "propagate", "shot_starts"]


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

    *overlay* (see `overlay.static_overlay_mask`) marks pixels that must not give features.
    """
    src, dst = _track_features(prev, cur, cfg, overlay)
    if len(src) < max(_MIN_MATCHES, cfg.min_inliers):
        return None
    motion = agreed_motion(src, dst, cfg.ransac_threshold_px)
    if motion is None or motion.inliers < cfg.min_inliers or motion.inlier_ratio < cfg.min_inlier_ratio:
        return None
    return motion


def is_shot_cut(prev: np.ndarray, cur: np.ndarray, cfg: CourtTrackingConfig) -> bool:
    """True when two consecutive frames, seen very small, have little in common: another shot, or a graphic wiping it.

    Their histograms do not tell (#193): all the shots of a hall have the same greys, and what changes them is
    a translucent graphic over one.
    """
    before, now = (_small_picture(grey, cfg.cut_picture_width) for grey in (prev, cur))
    contrast = np.linalg.norm(before) * np.linalg.norm(now)
    if contrast == 0:  # one of them is of a single grey: only another one like it is the same
        return bool(before.any() or now.any())
    return bool(before @ now < cfg.cut_min_correlation * contrast)


def shot_starts(grays: Iterable[np.ndarray], cfg: CourtTrackingConfig) -> Iterator[int]:
    """The first frame (from 0) of every shot of a video after the first one."""
    before = None
    for number, grey in enumerate(grays):
        if before is not None and is_shot_cut(before, grey, cfg):
            yield number
        before = grey


def _small_picture(grey: np.ndarray, width: int) -> np.ndarray:
    """The picture at that width, as a vector of differences from its mean: its brightness does not count."""
    import cv2

    height = max(1, round(grey.shape[0] * width / grey.shape[1]))
    small = cv2.resize(grey, (width, height), interpolation=cv2.INTER_AREA).astype(np.float64).ravel()
    return np.asarray(small - small.mean())


@dataclass(frozen=True)
class _Keyframe:
    """A registered frame later frames can be matched against: its court and its features."""

    matrix: np.ndarray
    features: FrameFeatures


def _from_keyframes(
    cur: np.ndarray, keyframes: list[_Keyframe], cfg: CourtTrackingConfig, overlay: np.ndarray | None
) -> tuple[np.ndarray, FrameFeatures, int] | None:
    """Court of *cur* from its best match with the anchor or a recent keyframe: (matrix, features, inliers)."""
    features = extract_features(cur, cfg, overlay)
    best: tuple[np.ndarray, int] | None = None
    for key in _keep_recent(keyframes, cfg.keyframe_window):
        motion = match_frames(key.features, features, cfg)
        if motion is not None and (best is None or motion.inliers > best[1]):
            matrix = key.matrix @ np.linalg.inv(motion.matrix)
            best = (matrix / matrix[2, 2], motion.inliers)
    return None if best is None else (best[0], features, best[1])


def _keep_recent(keyframes: list[_T], window: int) -> list[_T]:
    """The anchor and the latest *window* - 1 keyframes: the only ones `_from_keyframes` tries."""
    return [keyframes[0], *keyframes[max(1, len(keyframes) - window + 1) :]]


def propagate(
    anchor: np.ndarray,
    frames: Sequence[tuple[int, np.ndarray]],
    cfg: CourtTrackingConfig,
    overlay: np.ndarray | None = None,
) -> dict[int, np.ndarray]:
    """Homography of each frame reached from the anchor, which is the first of *frames*.

    *frames* are (index, grey image) in the order to walk: ascending to go forward in time,
    descending to go back. Each frame is matched with local features against the anchor and the
    latest keyframes (`CourtTrackingConfig.use_keyframes`), so the error does not pile up along the
    walk; when that fails, with the motion from the previous frame. The walk stops at the first cut
    or untrusted motion. *overlay* is the static graphics mask of the clip.
    """
    if not frames:
        return {}
    first = frames[0][0]
    result: dict[int, np.ndarray] = {first: np.array(anchor, dtype=np.float64)}
    current = result[first]
    keyframes = [_Keyframe(current, extract_features(frames[0][1], cfg, overlay))] if cfg.use_keyframes else []
    for (_, prev), (index, cur) in zip(frames, frames[1:], strict=False):
        if is_shot_cut(prev, cur, cfg):
            break
        placed = _from_keyframes(cur, keyframes, cfg, overlay) if keyframes else None
        if placed is not None:
            current = placed[0]
            if placed[2] < cfg.keyframe_min_inliers:  # the view has moved on from the keyframes: a new one
                keyframes = _keep_recent([*keyframes, _Keyframe(current, placed[1])], cfg.keyframe_window)
        else:
            motion = estimate_motion(prev, cur, cfg, overlay)
            if motion is None:
                break
            current = current @ np.linalg.inv(motion.matrix)
            current = current / current[2, 2]
        result[index] = current
    return result
