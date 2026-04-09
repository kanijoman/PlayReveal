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
from playreveal.identification.team_clusterer import (
    InsufficientSamplesError,
    TeamClusterer,
)
from playreveal.ingestion.preprocessor import FramePreprocessor
from playreveal.ingestion.video_reader import VideoReader

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/games/{game_id}/teams", tags=["teams"])


def _get_game_or_404(game_id: str, session: Session) -> GameSession:
    game = session.get(GameSession, game_id)
    if game is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Game not found")
    return game


def _parse_hsv(raw: str | None) -> list[float]:
    """Parse the stored dominant_color_hsv JSON into a [H, S, V] list."""
    if not raw:
        return [0.0, 0.0, 0.0]
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [float(v) for v in parsed[:3]]
        if isinstance(parsed, dict):
            return [float(parsed.get("h", 0)), float(parsed.get("s", 0)), float(parsed.get("v", 0))]
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    return [0.0, 0.0, 0.0]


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


def _extract_colors_with_detection(
    video_path: str,
    cfg: Phase1Config,
    progress_cb: Callable[[float], None],
) -> list[list[float]]:
    """Extract jersey HSV centroids using YOLO detections + JerseyColorExtractor.

    Iterates over the video, runs PlayerDetector on each sampled frame, crops
    the upper-torso region of each detected player with JerseyColorExtractor,
    then clusters the resulting PlayerColorSamples with TeamClusterer.

    Falls back to _sample_jersey_colors when the detector finds no players.
    """
    from pathlib import Path as _Path

    samples = []
    # Mirror Phase1Pipeline._build_components(): use Roboflow when configured,
    # local YOLO weights otherwise.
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

    reader = VideoReader(_Path(video_path), target_fps=cfg.target_fps)
    total_frames = reader.metadata.total_frames
    # .ts and some live-recording containers return total_frames=0 via OpenCV.
    # For unknown-length containers process every frame; break at the sample cap.
    if total_frames > 0:
        sample_every = max(1, total_frames // cfg.color_sample_frames)
    else:
        sample_every = 1  # unknown length – don't skip frames
    frames_sampled = 0
    logger.debug(
        "Color extraction: total_frames=%d sample_every=%d target=%d",
        total_frames,
        sample_every,
        cfg.color_sample_frames,
    )

    for frame in reader.frames():
        if frame.index % sample_every != 0:
            continue
        processed = preprocessor.process(frame)
        batch = detector.detect(processed)
        players = batch.players() + batch.referees()
        if players:
            new_samples = extractor.extract_batch(frame, players)
            samples.extend(new_samples)
        frames_sampled += 1
        pct = round(100.0 * frames_sampled / cfg.color_sample_frames, 1)
        progress_cb(min(pct, 99.0))
        if frames_sampled >= cfg.color_sample_frames:
            break  # enough samples collected; stop decoding

    if not samples:
        logger.warning("No player detections in %s; falling back to pixel sampling", video_path)
        result = _sample_jersey_colors(
            video_path, n_frames=cfg.color_sample_frames, n_clusters=cfg.n_team_clusters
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
            video_path, n_frames=cfg.color_sample_frames, n_clusters=cfg.n_team_clusters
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
        session.commit()

        def _progress(pct: float) -> None:
            with SessionLocal() as _s:
                _g = _s.get(GameSession, game_id)
                if _g is not None:
                    _g.extraction_progress_pct = pct
                    _s.commit()

        try:
            centers = _extract_colors_with_detection(video_path, cfg, _progress)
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
