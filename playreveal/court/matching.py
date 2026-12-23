"""Registering one frame against another with local features (#168).

A broadcast camera only pans, tilts and zooms, so two frames of a shot are related by a homography of
their pixels whatever the scene (court, stands and boards alike) and however far apart they are.
Matching a frame directly with a frame whose court is known gives the court there without chaining
small motions, which pile up their errors.

Matrices map the pixels of the first frame onto the second. Frames are grey images.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from playreveal.config import CourtTrackingConfig

_MIN_MATCHES = 4  # a homography needs four correspondences


@dataclass(frozen=True)
class FrameMotion:
    """Homography moving the pixels of the first frame onto the second, and the matches that back it."""

    matrix: np.ndarray
    first: np.ndarray  # k x 2, matched points of the first frame that agree with the homography
    second: np.ndarray  # and where the second one sees them
    inlier_ratio: float  # share of the matches that agree

    @property
    def inliers(self) -> int:
        return len(self.first)


def agreed_motion(first: np.ndarray, second: np.ndarray, threshold_px: float) -> FrameMotion | None:
    """The homography most of the matched points (k x 2 each) agree on (RANSAC), or None without one."""
    import cv2

    matrix, mask = cv2.findHomography(first, second, cv2.RANSAC, threshold_px)
    if matrix is None or mask is None:
        return None
    agree = mask.ravel().astype(bool)
    return FrameMotion(np.asarray(matrix, dtype=np.float64), first[agree], second[agree], float(agree.mean()))


@dataclass(frozen=True)
class FrameFeatures:
    """Keypoints (x, y) of a frame and their descriptors, row by row."""

    points: np.ndarray
    descriptors: np.ndarray


def grey_picture(bgr: np.ndarray, cfg: CourtTrackingConfig) -> np.ndarray:
    """A frame of the video as everything here takes it: grey, `analysis_width` wide (never enlarged)."""
    import cv2

    grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    scale = cfg.analysis_width / bgr.shape[1]
    if scale >= 1:
        return grey
    return cv2.resize(grey, (cfg.analysis_width, round(bgr.shape[0] * scale)), interpolation=cv2.INTER_AREA)


def extract_features(grey: np.ndarray, cfg: CourtTrackingConfig, overlay: np.ndarray | None) -> FrameFeatures:
    """Local features of *grey*, none on the pixels flagged in *overlay* (burnt-in graphics)."""
    import cv2

    if overlay is not None and overlay.shape != grey.shape:
        raise ValueError(f"overlay mask is {overlay.shape} but the frame is {grey.shape}")
    allowed = None if overlay is None else (~overlay).astype(np.uint8) * 255
    detector = (
        cv2.SIFT_create(nfeatures=cfg.feature_count)  # type: ignore[attr-defined]
        if cfg.feature_detector == "sift"
        else cv2.ORB_create(nfeatures=cfg.feature_count, fastThreshold=cfg.orb_fast_threshold)  # type: ignore[attr-defined]
    )
    keypoints, descriptors = detector.detectAndCompute(grey, allowed)
    if descriptors is None or not keypoints:
        return FrameFeatures(np.empty((0, 2), np.float32), np.empty((0, 0), np.float32))
    return FrameFeatures(np.array([k.pt for k in keypoints], np.float32), descriptors)


def match_frames(first: FrameFeatures, second: FrameFeatures, cfg: CourtTrackingConfig) -> FrameMotion | None:
    """Homography from the frame of *first* to that of *second*, or None when it cannot be trusted."""
    import cv2

    if len(first.points) < _MIN_MATCHES or len(second.points) < 2:
        return None
    norm = cv2.NORM_L2 if cfg.feature_detector == "sift" else cv2.NORM_HAMMING
    pairs = cv2.BFMatcher(norm).knnMatch(first.descriptors, second.descriptors, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < cfg.match_ratio * p[1].distance]
    src = first.points[[m.queryIdx for m in good]]
    dst = second.points[[m.trainIdx for m in good]]
    motion = _backed_motion(src, dst, cfg)
    if motion is not None and _is_a_graphic(motion, min(len(first.points), len(second.points)), cfg):
        moved = np.linalg.norm(dst - src, axis=1) > cfg.ransac_threshold_px
        motion = _backed_motion(src[moved], dst[moved], cfg)
    return motion


def _backed_motion(src: np.ndarray, dst: np.ndarray, cfg: CourtTrackingConfig) -> FrameMotion | None:
    """The motion that enough of the matched points agree on."""
    if len(src) < max(_MIN_MATCHES, cfg.match_min_inliers):
        return None
    motion = agreed_motion(src, dst, cfg.ransac_threshold_px)
    if motion is None or motion.inliers < cfg.match_min_inliers or motion.inlier_ratio < cfg.match_min_inlier_ratio:
        return None
    return motion


def _is_a_graphic(motion: FrameMotion, features: int, cfg: CourtTrackingConfig) -> bool:
    """True when nothing moves, but only a few points of the picture say so: the score or a logo, not the hall."""
    moved_px = np.median(np.linalg.norm(motion.second - motion.first, axis=1))
    return bool(moved_px < cfg.still_max_px and motion.inliers < cfg.still_min_share * features)
