"""Jersey colour extractor — crops the upper region of a player bbox and
samples the dominant HSV colour.

Single responsibility: pixel-level feature extraction. No ML, no tracking.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

from playreveal.detection.models import BoundingBox, Detection
from playreveal.identification.models import JerseyColor, PlayerColorSample
from playreveal.ingestion.video_reader import VideoFrame

logger = logging.getLogger(__name__)


class JerseyColorExtractor:
    """Extracts the dominant jersey colour from a player bounding box.

    The crop covers only the upper `jersey_region_ratio` of the bbox height,
    avoiding shorts and shoes which would pollute the colour sample.
    """

    def __init__(self, jersey_region_ratio: float = 0.6, min_region_px: int = 200) -> None:
        self._ratio = jersey_region_ratio
        self._min_px = min_region_px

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

        1. **Achromatic-bright pixels** (S<50, V>180) — white jerseys.
           The teal court floor is S≈55-65, so S<50 cleanly excludes it.
        2. **Very-dark pixels** (V<80) — black/dark jerseys.
        3. **Chromatic fallback** — cluster high-saturation pixels (S>50) and
           return the *most-saturated* centre, which is more likely to be the
           coloured jersey than the less-saturated background.
        """
        hsv = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        pixels = hsv.reshape(-1, 3)
        n = len(pixels)

        # Priority 1: achromatic-bright → white jersey.
        white_mask = (pixels[:, 1] < 50) & (pixels[:, 2] > 180)
        if white_mask.sum() >= max(n * 0.15, 10):
            wp = pixels[white_mask]
            return JerseyColor(
                h_mean=float(np.median(wp[:, 0])),
                s_mean=float(np.median(wp[:, 1])),
                v_mean=float(np.median(wp[:, 2])),
                h_std=float(np.std(wp[:, 0])),
            )

        # Priority 2: very-dark pixels → black/dark jersey.
        dark_mask = pixels[:, 2] < 80
        if dark_mask.sum() >= max(n * 0.10, 10):
            dp = pixels[dark_mask]
            return JerseyColor(
                h_mean=float(np.median(dp[:, 0])),
                s_mean=float(np.median(dp[:, 1])),
                v_mean=float(np.median(dp[:, 2])),
                h_std=float(np.std(dp[:, 0])),
            )

        # Priority 3: coloured jersey — cluster chromatic pixels and take the
        # most-saturated centre (higher S = less likely to be court or skin).
        try:
            from sklearn.cluster import KMeans

            chromatic_mask = pixels[:, 1] > 50
            fit_px = pixels[chromatic_mask] if chromatic_mask.sum() >= 20 else pixels
            if len(fit_px) > 500:
                rng = np.random.default_rng(42)
                fit_px = fit_px[rng.choice(len(fit_px), 500, replace=False)]

            km = KMeans(n_clusters=2, random_state=42, n_init=3)
            labels = km.fit_predict(fit_px)
            # Most-saturated centre is more distinctive from background.
            best_idx = int(km.cluster_centers_[:, 1].argmax())
            centre = km.cluster_centers_[best_idx]
            h_vals = fit_px[labels == best_idx, 0]
            return JerseyColor(
                h_mean=float(centre[0]),
                s_mean=float(centre[1]),
                v_mean=float(centre[2]),
                h_std=float(np.std(h_vals)),
            )
        except Exception:
            # Fallback: per-channel median.
            return JerseyColor(
                h_mean=float(np.median(pixels[:, 0])),
                s_mean=float(np.median(pixels[:, 1])),
                v_mean=float(np.median(pixels[:, 2])),
                h_std=float(np.std(pixels[:, 0])),
            )
