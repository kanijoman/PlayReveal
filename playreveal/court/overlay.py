"""Graphics burnt into the picture: the score bar, the logo of the channel (#164, #186).

They do not move with the camera, so their corners say «no motion» to whatever registers one frame on
another, and two views of opposite ends of the court look like the same one. What gives them away is
their edges: once the camera has moved, only what is burnt in keeps the same edge on the same pixel.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from playreveal.config import CourtTrackingConfig

_THUMBNAIL = (64, 36)  # px: enough to tell two views apart


def static_overlay_mask(grays: Sequence[np.ndarray], cfg: CourtTrackingConfig) -> np.ndarray | None:
    """True on the pixels of burnt-in graphics, where no feature must be taken.

    None when the frames cannot tell graphics from court: too few different views (a camera that hardly
    moves), or most of the picture looking fixed. Graphics may be off the air in some of the frames.
    """
    import cv2  # noqa: PLC0415 (lazy)

    views = _different_views(grays, cfg)
    if len(views) < cfg.overlay_min_frames:
        return None
    edges = _steady_edges([grays[i] for i in views], cfg)
    filled = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((cfg.overlay_close_px,) * 2, np.uint8))
    _, blobs, stats, _ = cv2.connectedComponentsWithStats(filled)
    graphics = stats[:, cv2.CC_STAT_AREA] >= cfg.overlay_min_blob_px
    graphics[0] = False  # the background
    grown = cv2.dilate(graphics[blobs].astype(np.uint8), np.ones((cfg.overlay_dilate_px,) * 2, np.uint8))
    mask: np.ndarray = grown.astype(bool)
    return mask if mask.mean() <= cfg.overlay_max_fraction else None


def _different_views(grays: Sequence[np.ndarray], cfg: CourtTrackingConfig) -> list[int]:
    """Indices of frames whose pictures differ from each other, from the most typical one outwards.

    A camera that rests does not fill the sample with the same view, which would look burnt in.
    """
    import cv2  # noqa: PLC0415 (lazy)

    if not grays:
        return []
    thumbs = np.stack([cv2.resize(g, _THUMBNAIL, interpolation=cv2.INTER_AREA) for g in grays]).astype(np.float32)
    picks = [int(np.abs(thumbs - np.median(thumbs, axis=0)).mean(axis=(1, 2)).argmin())]
    change = np.abs(thumbs - thumbs[picks[0]]).mean(axis=(1, 2))
    while len(picks) < cfg.overlay_sample_frames and change.max() >= cfg.overlay_min_change:
        picks.append(int(change.argmax()))
        change = np.minimum(change, np.abs(thumbs - thumbs[picks[-1]]).mean(axis=(1, 2)))
    return sorted(picks)


def _steady_edges(grays: Sequence[np.ndarray], cfg: CourtTrackingConfig) -> np.ndarray:
    """Pixels (uint8 0/1) with the same strong edge in most frames, which a moving scene does not have."""
    import cv2  # noqa: PLC0415 (lazy)

    gradients = np.stack([
        np.stack([cv2.Sobel(g, cv2.CV_16S, 1, 0), cv2.Sobel(g, cv2.CV_16S, 0, 1)]) for g in grays
    ]).astype(np.float32)
    typical = np.median(gradients, axis=0)
    strength = np.linalg.norm(typical, axis=0)
    deviation = np.median(np.linalg.norm(gradients - typical, axis=1), axis=0)
    steady = (strength > cfg.overlay_min_edge) & (deviation < cfg.overlay_max_deviation * strength)
    return np.asarray(steady, np.uint8)
