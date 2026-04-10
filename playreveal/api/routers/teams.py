"""Router: team identification (POST /extract, GET /, POST /assign)."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status
from sqlalchemy.orm import Session

from playreveal.api.dependencies import config, db_session
from playreveal.api.schemas import AssignTeamsRequest, ExtractionStatusResponse, TeamClusterResponse
from playreveal.config import Phase1Config
from playreveal.db.models import GameSession, GameStatus, TeamCluster
from playreveal.db.session import SessionLocal

# These module-level names are importable by tests for patching.
# Actual heavy objects (cv2, sklearn, torch) are lazily imported inside functions.
from playreveal.detection.detector import PlayerDetector, RoboflowPlayerDetector
from playreveal.identification.color_extractor import JerseyColorExtractor
from playreveal.identification.models import PlayerColorSample
from playreveal.identification.team_clusterer import (
    InsufficientSamplesError,
    TeamClusterer,
)
from playreveal.ingestion.preprocessor import FramePreprocessor
from playreveal.utils.serialization import parse_hsv as _parse_hsv

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/games/{game_id}/teams", tags=["teams"])


class _ExtractionCancelledError(Exception):
    """Raised by _extract_colors_with_detection when the cancel flag is set."""


def _compute_n_samples(total_frames: int, color_sample_frames: int) -> int:
    """Return frames to sample: capped at max(20, total_frames//2) to avoid over-processing.

    For a 160-frame video with color_sample_frames=150 this returns 80 instead of 150,
    preventing YOLO from running on every single frame.
    """
    if total_frames <= 0:
        return color_sample_frames
    return min(color_sample_frames, max(20, total_frames // 2))


def _get_game_or_404(game_id: str, session: Session) -> GameSession:
    game = session.get(GameSession, game_id)
    if game is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Game not found")
    return game


def _kmeans_numpy(pixels: np.ndarray, n_clusters: int, max_iter: int = 100, n_init: int = 5) -> np.ndarray:
    """Pure-numpy K-means, avoids sklearn which has an ABI mismatch in this env.

    Returns centroid array of shape (n_clusters, D).
    """
    import numpy as np

    rng = np.random.default_rng(42)
    best_centers: np.ndarray | None = None
    best_inertia = float("inf")

    for _ in range(n_init):
        idx = rng.choice(len(pixels), n_clusters, replace=False)
        centers = pixels[idx].astype(np.float64)
        labels = np.zeros(len(pixels), dtype=np.intp)

        for _ in range(max_iter):
            # (N, K, D) broadcast — works well for small K and moderate N
            diffs = pixels[:, np.newaxis, :].astype(np.float64) - centers[np.newaxis, :, :]
            sq_dists = (diffs ** 2).sum(axis=2)          # (N, K)
            new_labels = sq_dists.argmin(axis=1)          # (N,)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for k in range(n_clusters):
                mask = labels == k
                if mask.any():
                    centers[k] = pixels[mask].mean(axis=0)

        inertia = float(sum(
            float(((pixels[labels == k].astype(np.float64) - centers[k]) ** 2).sum())
            for k in range(n_clusters)
        ))
        if inertia < best_inertia:
            best_inertia = inertia
            best_centers = centers.copy()

    assert best_centers is not None
    return best_centers


def _seek_targets(total_frames: int, n_samples: int) -> list[int]:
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


def _collect_jersey_samples(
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

    Raises _ExtractionCancelledError if cancel_check returns True.
    """
    import cv2  # lazy — already imported in caller, but needed for type narrowing

    from playreveal.ingestion.video_reader import VideoFrame

    n_samples = len(target_indices)
    samples: list[PlayerColorSample] = []
    for i, frame_idx in enumerate(target_indices):
        if i % 10 == 0 and cancel_check is not None and cancel_check():
            raise _ExtractionCancelledError()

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


def _extract_colors_with_detection(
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

    Falls back to _sample_jersey_colors when the detector finds no players.
    Raises _ExtractionCancelledError if cancel_check() returns True.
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
    preprocessor = FramePreprocessor(target_size=cfg.target_frame_size)
    extractor = JerseyColorExtractor(
        jersey_region_ratio=cfg.jersey_region_ratio,
        min_region_px=cfg.min_jersey_region_px,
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

    n_samples = _compute_n_samples(total_frames, cfg.color_sample_frames)
    target_indices = _seek_targets(total_frames, n_samples)

    logger.debug(
        "Color extraction (seek-based): total_frames=%d n_samples=%d targets[0]=%s targets[-1]=%s",
        total_frames,
        n_samples,
        target_indices[0] if target_indices else None,
        target_indices[-1] if target_indices else None,
    )

    try:
        samples = _collect_jersey_samples(
            cap, target_indices, fps, preprocessor, detector, extractor,
            progress_cb, cancel_check,
        )
    finally:
        cap.release()

    if not samples:
        logger.warning("No player detections in %s; falling back to pixel sampling", video_path)
        result = _sample_jersey_colors(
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
        result = _sample_jersey_colors(
            video_path, n_frames=n_samples, n_clusters=cfg.n_team_clusters
        )
        progress_cb(100.0)
        return result


def _sample_jersey_colors(video_path: str, n_frames: int = 30, n_clusters: int = 3) -> list[list[float]]:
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
            return [[0.0, 0.0, 0.0]] * n_clusters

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
        return [[0.0, 0.0, 0.0]] * n_clusters

    all_pixels = np.vstack(samples)
    if len(all_pixels) < n_clusters * 5:
        return [[0.0, 0.0, 0.0]] * n_clusters

    try:
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        km.fit(all_pixels)
        return [center.tolist() for center in km.cluster_centers_]
    except ImportError:
        logger.warning("sklearn not available, using pure-numpy KMeans fallback")
    except Exception:
        logger.exception("sklearn KMeans failed, using pure-numpy fallback")

    centers = _kmeans_numpy(all_pixels, n_clusters=n_clusters)
    return [row.tolist() for row in centers]


def _run_extraction_background(game_id: str, video_path: str, cfg: Phase1Config) -> None:  # noqa: C901
    """Background worker: runs detection-based extraction and writes results to DB."""
    session = SessionLocal()
    try:
        game = session.get(GameSession, game_id)
        if game is None:
            return

        game.extraction_status = "RUNNING"
        game.extraction_progress_pct = 0.0
        game.extraction_cancel_requested = False  # reset any leftover flag
        session.commit()

        def _progress(pct: float) -> None:
            with SessionLocal() as _s:
                _g = _s.get(GameSession, game_id)
                if _g is not None:
                    _g.extraction_progress_pct = pct
                    _s.commit()

        def _cancel_check() -> bool:
            with SessionLocal() as _s:
                _g = _s.get(GameSession, game_id)
                return _g is not None and bool(_g.extraction_cancel_requested)

        try:
            centers = _extract_colors_with_detection(video_path, cfg, _progress, _cancel_check)
        except _ExtractionCancelledError:
            logger.info("Color extraction cancelled by user for game %s", game_id)
            _g2 = session.get(GameSession, game_id)
            if _g2 is not None:
                _g2.extraction_status = "CANCELLED"
                session.commit()
            return
        except Exception:
            logger.exception("Detection-based extraction failed for game %s", game_id)
            centers = [[0.0, 0.0, 0.0]] * cfg.n_team_clusters

        # Re-fetch inside same session to write clusters
        game = session.get(GameSession, game_id)
        if game is None:
            return

        for c in list(game.clusters):
            session.delete(c)
        session.flush()

        game.status = GameStatus.TEAM_ASSIGNMENT
        for idx, hsv in enumerate(centers):
            session.add(
                TeamCluster(
                    game_id=game.id,
                    cluster_index=idx,
                    dominant_color_hsv=json.dumps(hsv),
                    assigned_label=None,
                    thumbnail_paths="[]",
                )
            )
        game.extraction_status = "DONE"
        game.extraction_progress_pct = 100.0
        session.commit()
    except Exception:
        logger.exception("Extraction background task crashed for game %s", game_id)
        try:
            game = session.get(GameSession, game_id)
            if game is not None:
                game.extraction_status = "ERROR"
                session.commit()
        except Exception:
            pass
    finally:
        session.close()


@router.post("/extract", status_code=status.HTTP_202_ACCEPTED)
def extract_team_colors(
    game_id: str,
    background_tasks: BackgroundTasks,
    session: Session = Depends(db_session),
    cfg: Phase1Config = Depends(config),
) -> dict[str, str]:
    """Kick off detection-based color extraction in background; returns 202."""
    game = _get_game_or_404(game_id, session)

    # Reset extraction state so polling starts fresh
    game.extraction_status = "RUNNING"
    game.extraction_progress_pct = 0.0
    session.commit()

    background_tasks.add_task(_run_extraction_background, game_id, game.video_path, cfg)
    return {"message": "Extraction started"}


@router.post("/extract-cancel", status_code=status.HTTP_200_OK)
def cancel_extraction(
    game_id: str,
    session: Session = Depends(db_session),
) -> dict[str, str]:
    """Set extraction_cancel_requested so the background task stops at its next check."""
    game = _get_game_or_404(game_id, session)
    game.extraction_cancel_requested = True
    session.commit()
    return {"message": "Cancellation requested"}


@router.get("/extract-status", response_model=ExtractionStatusResponse)
def get_extraction_status(
    game_id: str,
    session: Session = Depends(db_session),
) -> ExtractionStatusResponse:
    """Return current extraction progress for polling."""
    game = _get_game_or_404(game_id, session)
    return ExtractionStatusResponse(
        extraction_status=game.extraction_status,
        extraction_progress_pct=game.extraction_progress_pct,
    )


@router.get("", response_model=list[TeamClusterResponse])
def get_team_clusters(
    game_id: str, session: Session = Depends(db_session)
) -> list[TeamClusterResponse]:
    game = _get_game_or_404(game_id, session)
    result = []
    for cluster in sorted(game.clusters, key=lambda c: c.cluster_index):
        try:
            thumbnails: list[str] = json.loads(cluster.thumbnail_paths)
        except (json.JSONDecodeError, TypeError):
            thumbnails = []
        urls = [f"/media/{game_id}/thumbnails/{Path(p).name}" for p in thumbnails]
        result.append(
            TeamClusterResponse(
                cluster_index=cluster.cluster_index,
                dominant_color_hsv=_parse_hsv(cluster.dominant_color_hsv),
                assigned_label=cluster.assigned_label,
                thumbnail_urls=urls,
            )
        )
    return result


@router.post("/assign", status_code=status.HTTP_200_OK)
def assign_teams(
    game_id: str,
    body: AssignTeamsRequest,
    session: Session = Depends(db_session),
) -> dict[str, str]:
    game = _get_game_or_404(game_id, session)
    cluster_map = {c.cluster_index: c for c in game.clusters}
    for assignment in body.assignments:
        cluster = cluster_map.get(assignment.cluster_index)
        if cluster is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Cluster {assignment.cluster_index} not found",
            )
        cluster.assigned_label = assignment.label

    all_assigned = all(c.assigned_label is not None for c in game.clusters)
    if all_assigned:
        game.status = GameStatus.READY
    session.commit()
    return {"message": "Team assignments saved"}
