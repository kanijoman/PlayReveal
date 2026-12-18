"""Dominant jersey colours of a video, for the team-assignment step.

Seeks to a few frames (5 %-95 % of the video), detects people with the configured detector and
clusters the jersey colours. The API runs it in the background (``playreveal/api/extraction_task.py``);
nothing here knows about the database or HTTP.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from playreveal.config import Phase1Config
from playreveal.detection.detector import PlayerDetector, RoboflowPlayerDetector
from playreveal.identification.color_extractor import JerseyColorExtractor
from playreveal.identification.models import PlayerColorSample
from playreveal.identification.team_clusterer import InsufficientSamplesError, TeamClusterer
from playreveal.ingestion.preprocessor import FramePreprocessor
from playreveal.utils.numpy_fallbacks import _kmeans_numpy

logger = logging.getLogger(__name__)


class ExtractionError(Exception):
    """The colours could not be extracted; the message says why and is shown to the user."""


class ExtractionCancelledError(Exception):
    """Raised by extract_colors_with_detection when the cancel flag is set."""


def compute_n_samples(total_frames: int, color_sample_frames: int) -> int:
    """Return frames to sample: capped at max(20, total_frames//2) to avoid over-processing.

    For a 160-frame video with color_sample_frames=150 this returns 80 instead of 150,
    preventing YOLO from running on every single frame.
    """
    if total_frames <= 0:
        return color_sample_frames
    return min(color_sample_frames, max(20, total_frames // 2))


def seek_targets(total_frames: int, n_samples: int) -> list[int]:
    """Return frame indices evenly spread across 5%–95% of the video."""
    if total_frames > 0 and n_samples > 1:
        start_f = total_frames * 0.05
        end_f = total_frames * 0.95
        step = (end_f - start_f) / (n_samples - 1)
        return [
            max(0, min(total_frames - 1, round(start_f + i * step)))
            for i in range(n_samples)
        ]
    return list(range(n_samples))


def collect_jersey_samples(
    cap: object,
    target_indices: list[int],
    fps: float,
    preprocessor: FramePreprocessor,
    detector: PlayerDetector | RoboflowPlayerDetector,
    extractor: JerseyColorExtractor,
    progress_cb: Callable[[float], None],
    cancel_check: Callable[[], bool] | None,
) -> list[PlayerColorSample]:
    """Iterate over target_indices, decode each frame, extract jersey HSV samples.

    Raises ExtractionCancelledError if cancel_check returns True.
    """
    import cv2  # lazy — already imported in caller, but needed for type narrowing

    from playreveal.ingestion.video_reader import VideoFrame

    n_samples = len(target_indices)
    samples: list[PlayerColorSample] = []
    for i, frame_idx in enumerate(target_indices):
        if i % 10 == 0 and cancel_check is not None and cancel_check():
            raise ExtractionCancelledError()

        cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_idx))  # type: ignore[attr-defined]
        ok, bgr = cap.read()  # type: ignore[attr-defined]
        if not ok:
            continue

        frame = VideoFrame(
            index=frame_idx,
            timestamp_ms=float(frame_idx * 1000.0 / fps),
            bgr=bgr,
        )
        processed = preprocessor.process(frame)
        batch = detector.detect(processed)
        players = batch.players() + batch.referees()
        if players:
            samples.extend(extractor.extract_batch(frame, players))

        if i % 10 == 0:
            pct = round(100.0 * (i + 1) / n_samples, 1)
            progress_cb(min(pct, 99.0))
    return samples


def extract_colors_with_detection(
    video_path: str,
    cfg: Phase1Config,
    progress_cb: Callable[[float], None],
    cancel_check: Callable[[], bool] | None = None,
) -> list[list[float]]:
    """Extract jersey HSV centroids using YOLO detections + JerseyColorExtractor.

    Seeks directly to target frame indices (5%–95% of the video) so that only
    n_samples frames are decoded — not the entire video.  On a 160-frame short
    clip this caps processing at ~80 frames instead of 160; on a 90-minute match
    at ~150 seeks instead of 135 000 sequential decodes.

    Falls back to sample_jersey_colors when the detector finds no players.
    Raises ExtractionError if no colours can be obtained at all.
    Raises ExtractionCancelledError if cancel_check() returns True.
    """
    import cv2  # lazy — heavy import, avoid at module-load time

    # ── Detector setup (mirrors Phase1Pipeline._build_components) ──────────
    if cfg.roboflow_model_id:
        import os

        api_key = os.getenv("ROBOFLOW_API_KEY", "")
        if not api_key:
            raise RuntimeError("roboflow_model_id is set but ROBOFLOW_API_KEY env var is missing")
        detector: PlayerDetector | RoboflowPlayerDetector = RoboflowPlayerDetector(
            model_id=cfg.roboflow_model_id,
            api_key=api_key,
            confidence_threshold=cfg.confidence_threshold,
        )
    else:
        detector = PlayerDetector(
            model_path=cfg.model_path,
            confidence_threshold=cfg.confidence_threshold,
            device=cfg.device,
        )
    detector.load()  # ModelLoadError must not degrade into pixel sampling
    preprocessor = FramePreprocessor(target_size=cfg.target_frame_size)
    extractor = JerseyColorExtractor(
        jersey_region_ratio=cfg.jersey_region_ratio,
        min_region_px=cfg.min_jersey_region_px,
        thresholds=cfg.jersey_color,
    )

    # ── Video metadata ──────────────────────────────────────────────────────
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # .ts and live-recording containers often report total_frames=0 in OpenCV.
    # Seek to the end to estimate duration, then rewind.
    if total_frames <= 0:
        cap.set(cv2.CAP_PROP_POS_AVI_RATIO, 1.0)
        duration_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)  # rewind to start
        total_frames = max(0, int(duration_ms / 1000.0 * fps))

    n_samples = compute_n_samples(total_frames, cfg.color_sample_frames)
    target_indices = seek_targets(total_frames, n_samples)

    logger.debug(
        "Color extraction (seek-based): total_frames=%d n_samples=%d targets[0]=%s targets[-1]=%s",
        total_frames,
        n_samples,
        target_indices[0] if target_indices else None,
        target_indices[-1] if target_indices else None,
    )

    try:
        samples = collect_jersey_samples(
            cap, target_indices, fps, preprocessor, detector, extractor,
            progress_cb, cancel_check,
        )
    finally:
        cap.release()

    if not samples:
        logger.warning("No player detections in %s; falling back to pixel sampling", video_path)
        result = sample_jersey_colors(
            video_path, n_frames=n_samples, n_clusters=cfg.n_team_clusters
        )
        progress_cb(100.0)
        return result

    try:
        clusterer = TeamClusterer(n_clusters=cfg.n_team_clusters)
        cluster_result = clusterer.fit(samples)
        progress_cb(100.0)
        return [c.as_array() for c in cluster_result.cluster_centers]
    except InsufficientSamplesError:
        logger.warning("Insufficient samples for TeamClusterer; falling back to pixel sampling")
        result = sample_jersey_colors(
            video_path, n_frames=n_samples, n_clusters=cfg.n_team_clusters
        )
        progress_cb(100.0)
        return result


def sample_jersey_colors(video_path: str, n_frames: int = 30, n_clusters: int = 3) -> list[list[float]]:
    """Sample player-zone pixels from N frames and cluster them into HSV centroids.

    Uses sklearn KMeans when available (better initialisation via k-means++),
    falling back to the pure-numpy implementation if sklearn cannot be imported.
    """
    import cv2  # lazy — heavy import, avoid at module-load time
    import numpy as np

    cap = cv2.VideoCapture(video_path)
    try:
        total = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        if total < 1:
            raise ExtractionError("The video could not be read (no frames found)")

        start_frame = int(total * 0.10)
        end_frame = int(total * 0.90)
        step = max(1, (end_frame - start_frame) // n_frames)

        samples: list[np.ndarray] = []
        for i in range(n_frames):
            frame_idx = start_frame + i * step
            if frame_idx >= end_frame:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_idx))
            ok, frame = cap.read()
            if not ok:
                continue
            h, w = frame.shape[:2]
            # Player bodies typically appear in the middle vertical band of the frame.
            roi = frame[int(h * 0.25): int(h * 0.80), int(w * 0.05): int(w * 0.95)]
            hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
            # Keep only pixels with enough colour (exclude court floor, shadows, whites near 0 sat).
            mask = (hsv_roi[:, 1] > 35) & (hsv_roi[:, 2] > 45)
            filtered = hsv_roi[mask]
            if len(filtered) == 0:
                continue
            # Subsample to cap memory usage.
            idx = np.random.default_rng(42).choice(len(filtered), min(300, len(filtered)), replace=False)
            samples.append(filtered[idx])
    finally:
        cap.release()

    if not samples:
        raise ExtractionError("No coloured pixels were found in the sampled frames")

    all_pixels = np.vstack(samples)
    if len(all_pixels) < n_clusters * 5:
        raise ExtractionError("Too few coloured pixels to tell the team colours apart")

    try:
        from playreveal.identification.hsv import cluster_hsv
        centres, _labels, _inertia = cluster_hsv(all_pixels, n_clusters=n_clusters, n_init=10)
        return [center.tolist() for center in centres]
    except ImportError:
        logger.warning("sklearn not available, using pure-numpy KMeans fallback")
    except Exception:
        logger.exception("sklearn KMeans failed, using pure-numpy fallback")

    centers = _kmeans_numpy(all_pixels, n_clusters=n_clusters)
    return [row.tolist() for row in centers]
