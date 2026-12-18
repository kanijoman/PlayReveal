"""Jersey colour extractor — crops the upper region of a player bbox and
samples the dominant HSV colour.

Single responsibility: pixel-level feature extraction. No ML, no tracking.
"""

from __future__ import annotations

import logging

import numpy as np

from playreveal.config import JerseyColorConfig
from playreveal.detection.models import BoundingBox, Detection
from playreveal.identification.hsv import circular_mean_hue, circular_std_hue
from playreveal.identification.models import JerseyColor, PlayerColorSample
from playreveal.ingestion.video_reader import VideoFrame

logger = logging.getLogger(__name__)


class JerseyColorExtractor:
    """Extracts the dominant jersey colour from a player bounding box.

    The crop covers only the upper `jersey_region_ratio` of the bbox height,
    avoiding shorts and shoes which would pollute the colour sample.
    """

    def __init__(
        self,
        jersey_region_ratio: float = 0.6,
        min_region_px: int = 200,
        thresholds: JerseyColorConfig | None = None,
    ) -> None:
        self._ratio = jersey_region_ratio
        self._min_px = min_region_px
        self._t = thresholds or JerseyColorConfig()

    def extract(self, frame_bgr: np.ndarray, bbox: BoundingBox) -> JerseyColor | None:
        """Extract jersey colour from a single bbox. Returns None if region too small."""
        crop = self._crop_jersey_region(frame_bgr, bbox)
        if crop is None:
            return None
        return self._dominant_hsv(crop)

    def extract_batch(
        self, frame: VideoFrame, detections: list[Detection]
    ) -> list[PlayerColorSample]:
        """Extract colours for all player detections in a frame."""
        samples: list[PlayerColorSample] = []
        for det in detections:
            color = self.extract(frame.bgr, det.bbox)
            if color is None:
                continue
            samples.append(
                PlayerColorSample(
                    track_id=-1,  # track_id not available at detection time
                    frame_idx=frame.index,
                    bbox=det.bbox,
                    color=color,
                )
            )
        return samples

    def _crop_jersey_region(self, frame_bgr: np.ndarray, bbox: BoundingBox) -> np.ndarray | None:
        h_img, w_img = frame_bgr.shape[:2]
        x1 = max(0, int(bbox.x_min))
        y1 = max(0, int(bbox.y_min))
        x2 = min(w_img, int(bbox.x_max))
        jersey_height = int(bbox.height * self._ratio)
        y2 = min(h_img, y1 + jersey_height)

        if (x2 - x1) * (y2 - y1) < self._min_px:
            return None
        region = frame_bgr[y1:y2, x1:x2]
        if region.size == 0:
            return None
        return region

    def _dominant_hsv(self, region_bgr: np.ndarray) -> JerseyColor:
        """Return the dominant jersey HSV colour using priority-based pixel selection.

        The crop is contaminated by court background and other elements.
        A priority hierarchy isolates the actual jersey colour:

        1. **Achromatic-bright pixels** (S<50, V>180 by default) — white jerseys.
           The teal court floor is S≈55-65, so S<50 cleanly excludes it.
        2. **Very-dark pixels** (V<80) — black/dark jerseys.
        3. **Chromatic fallback** — cluster high-saturation pixels (S>50) and
           return the *most-saturated* centre, which is more likely to be the
           coloured jersey than the less-saturated background.
        """
        import cv2  # noqa: PLC0415 (lazy)

        hsv = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        pixels = hsv.reshape(-1, 3)
        n = len(pixels)

        # Priority 1: achromatic-bright → white jersey.
        t = self._t
        white_mask = (pixels[:, 1] < t.white_max_saturation) & (pixels[:, 2] > t.white_min_value)
        if white_mask.sum() >= max(n * t.white_min_share, 10):
            wp = pixels[white_mask]
            return JerseyColor(
                h_mean=circular_mean_hue(wp[:, 0]),
                s_mean=float(np.median(wp[:, 1])),
                v_mean=float(np.median(wp[:, 2])),
                h_std=circular_std_hue(wp[:, 0]),
            )

        # Priority 2: very-dark pixels → black/dark jersey.
        dark_mask = pixels[:, 2] < t.dark_max_value
        if dark_mask.sum() >= max(n * t.dark_min_share, 10):
            dp = pixels[dark_mask]
            return JerseyColor(
                h_mean=circular_mean_hue(dp[:, 0]),
                s_mean=float(np.median(dp[:, 1])),
                v_mean=float(np.median(dp[:, 2])),
                h_std=circular_std_hue(dp[:, 0]),
            )

        # Priority 3: coloured jersey — take the top-50%-by-saturation pixels and
        # return their saturation-weighted median.  Pure numpy: O(N log N) per crop
        # vs ~3 ms for KMeans(k=2, n_init=3); identical accuracy on clearly
        # chromatic jerseys (basketball, football).
        chromatic = pixels[pixels[:, 1] > t.chromatic_min_saturation]
        fit_px = chromatic if len(chromatic) >= 10 else pixels

        # Sort descending by saturation and keep the upper half (cap at 200 px)
        order = fit_px[:, 1].argsort()[::-1]
        top_half = fit_px[order[: max(1, min(t.chromatic_max_samples, len(fit_px) // 2))]]

        weights = top_half[:, 1].astype(np.float64) + 1e-6  # avoid zero-weight
        w_sum = weights.sum()
        h_mean = circular_mean_hue(top_half[:, 0], weights)  # hue is circular: red wraps 179 → 0
        s_mean = float((top_half[:, 1] * weights).sum() / w_sum)
        v_mean = float((top_half[:, 2] * weights).sum() / w_sum)
        h_std = circular_std_hue(top_half[:, 0])
        return JerseyColor(h_mean=h_mean, s_mean=s_mean, v_mean=v_mean, h_std=h_std)
