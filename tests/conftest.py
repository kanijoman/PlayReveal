"""Shared pytest fixtures for PlayReveal test suite."""

from __future__ import annotations

import os
from collections.abc import Generator
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from playreveal.config import Phase1Config, set_config
from playreveal.court.models import ControlPoint, CourtPoint, HomographyMatrix
from playreveal.detection.models import (
    BoundingBox,
    Detection,
    DetectionBatch,
    DetectionClass,
)
from playreveal.ingestion.video_reader import VideoFrame
from playreveal.tracking.models import TrackFrame, TrackSnapshot, TrackState


def pytest_configure(config: pytest.Config) -> None:
    """No test downloads weights or reaches the network (docs/TESTING.md, #108)."""
    for var in ("YOLO_OFFLINE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.setdefault(var, "1")


# ---------------------------------------------------------------------------
# Frame / image fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def synthetic_bgr_frame() -> np.ndarray:
    """1280×720 green-ish frame (simulates a basketball court)."""
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[:, :] = (34, 139, 34)  # BGR forest-green
    return frame


@pytest.fixture()
def synthetic_video_frame(synthetic_bgr_frame: np.ndarray) -> VideoFrame:
    return VideoFrame(index=0, timestamp_ms=0.0, bgr=synthetic_bgr_frame)


# ---------------------------------------------------------------------------
# Detection fixtures
# ---------------------------------------------------------------------------


def _make_bbox(x: int = 100, y: int = 100, w: int = 60, h: int = 120) -> BoundingBox:
    return BoundingBox(
        x_min=float(x),
        y_min=float(y),
        x_max=float(x + w),
        y_max=float(y + h),
    )


@pytest.fixture()
def sample_detections() -> list[Detection]:
    detections = []
    for i in range(5):
        detections.append(
            Detection(
                bbox=_make_bbox(x=100 + i * 150, y=200),
                detection_class=DetectionClass.PLAYER,
                confidence=0.85,
                frame_idx=0,
                timestamp_ms=0.0,
            )
        )
    detections.append(
        Detection(
            bbox=_make_bbox(x=640, y=360, w=40, h=40),
            detection_class=DetectionClass.BALL,
            confidence=0.72,
            frame_idx=0,
            timestamp_ms=0.0,
        )
    )
    return detections


@pytest.fixture()
def sample_detection_batch(sample_detections: list[Detection]) -> DetectionBatch:
    return DetectionBatch(
        detections=sample_detections,
        frame_idx=0,
        timestamp_ms=0.0,
    )


# ---------------------------------------------------------------------------
# Tracking fixtures
# ---------------------------------------------------------------------------


def _make_snapshot(
    track_id: int,
    x: float = 100.0,
    y: float = 200.0,
    detection_class: DetectionClass = DetectionClass.PLAYER,
    state: TrackState = TrackState.CONFIRMED,
    frame_idx: int = 0,
    timestamp_ms: float = 0.0,
    confidence: float = 0.85,
) -> TrackSnapshot:
    return TrackSnapshot(
        track_id=track_id,
        bbox=_make_bbox(x=int(x), y=int(y)),
        detection_class=detection_class,
        state=state,
        frame_idx=frame_idx,
        timestamp_ms=timestamp_ms,
        confidence=confidence,
    )


@pytest.fixture()
def sample_track_frame() -> TrackFrame:
    snapshots = [
        _make_snapshot(track_id=i, x=100.0 + i * 150.0)
        for i in range(5)
    ]
    return TrackFrame(
        snapshots=snapshots,
        frame_idx=0,
        timestamp_ms=0.0,
    )


# ---------------------------------------------------------------------------
# Homography fixture (pre-computed for standard FIBA court 28×15 m)
# ---------------------------------------------------------------------------


@pytest.fixture()
def reference_control_points() -> list[ControlPoint]:
    """Six control points: pixel ↔ court metre coordinates."""
    pairs = [
        ((100, 100), (0.0, 0.0)),
        ((1180, 100), (28.0, 0.0)),
        ((1180, 620), (28.0, 15.0)),
        ((100, 620), (0.0, 15.0)),
        ((640, 360), (14.0, 7.5)),
        ((640, 100), (14.0, 0.0)),
    ]
    return [
        ControlPoint(
            pixel_x=px,
            pixel_y=py,
            court=CourtPoint(x_m=mx, y_m=my),
        )
        for (px, py), (mx, my) in pairs
    ]


@pytest.fixture()
def reference_homography(reference_control_points: list[ControlPoint]) -> HomographyMatrix:
    from playreveal.court.homography import CourtHomographyEstimator

    estimator = CourtHomographyEstimator(reference_control_points)
    return estimator.estimate()


# ---------------------------------------------------------------------------
# Config fixture
# ---------------------------------------------------------------------------


@pytest.fixture()
def weights_file(tmp_path: Path) -> Path:
    """A stand-in weights file. The detector refuses a model path that is not on disk (#147), so a
    test that mocks YOLO still needs one, and must not depend on a stray yolov8n.pt in the cwd."""
    path = tmp_path / "yolov8n.pt"
    path.write_bytes(b"not real weights")
    return path


@pytest.fixture()
def sample_config(tmp_path: Path, weights_file: Path) -> Phase1Config:
    """Phase1Config pointing to tmp_path so tests don't write to real dirs."""
    _ball_model = Path("models/basketball_ball.pt")
    cfg = Phase1Config(
        model_path=weights_file,
        ball_model_path=_ball_model if _ball_model.exists() else None,
        output_dir=tmp_path,
        color_sample_frames=10,
        target_fps=5.0,
        min_track_frames=1,  # synthetic tests produce very short tracks
    )
    set_config(cfg)
    return cfg


# ---------------------------------------------------------------------------
# YOLO mock: patch ultralytics.YOLO so tests run without GPU / model weights
# ---------------------------------------------------------------------------


@pytest.fixture()
def yolo_mock() -> Generator[MagicMock, None, None]:
    """Patches ultralytics.YOLO. The mock returns empty inference results."""
    mock_result = MagicMock()
    mock_result.boxes = None  # triggers the "if boxes is None: continue" guard
    mock_model = MagicMock()
    mock_model.predict.return_value = [mock_result]

    with patch("ultralytics.YOLO", return_value=mock_model):
        yield mock_model


# ---------------------------------------------------------------------------
# FastAPI test client
# ---------------------------------------------------------------------------


@pytest.fixture()
def api_client(sample_config: Phase1Config, tmp_path: Path):
    """HTTPX async test client backed by an isolated per-test SQLite database.

    Using a per-test DB (in pytest's tmp_path) ensures that records created
    during a test — e.g. games named 'Regression test' — never leak into the
    development playreveal.db and never appear in the running application.
    """
    import asyncio
    from collections.abc import Generator as _Generator

    from httpx import ASGITransport, AsyncClient
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session as _SASession
    from sqlalchemy.orm import sessionmaker

    from playreveal.api.dependencies import db_session
    from playreveal.api.main import app
    from playreveal.db.models import Base

    # Isolated SQLite file for this individual test.
    test_engine = create_engine(
        f"sqlite:///{tmp_path / 'test.db'}",
        connect_args={"check_same_thread": False},
    )
    _session_factory = sessionmaker(bind=test_engine, autocommit=False, autoflush=False)
    Base.metadata.create_all(bind=test_engine)

    def _override_db() -> _Generator[_SASession, None, None]:
        s = _session_factory()
        try:
            yield s
        finally:
            s.close()

    app.dependency_overrides[db_session] = _override_db
    # Background tasks (extraction_task.py, analysis.py) create their own SessionLocal
    # instances that bypass FastAPI's dependency injection.  Redirect these to
    # the test DB so that background-task writes land in the same isolated DB.
    import playreveal.api.extraction_task as _teams_module
    import playreveal.db.session as _db_session_module
    _orig_session_local_teams = _teams_module.SessionLocal
    _orig_session_local_global = _db_session_module.SessionLocal
    _teams_module.SessionLocal = _session_factory
    _db_session_module.SessionLocal = _session_factory

    client = AsyncClient(transport=ASGITransport(app=app), base_url="http://test")
    # The team label suggestion would load fashion-CLIP (580 MB): simulate it at the boundary.
    from playreveal.db.models import TeamLabel

    suggestion = patch(
        "playreveal.identification.team_clusterer.suggest_label_safe",
        return_value=(TeamLabel.TEAM_A, 0.9),
    )
    suggestion.start()

    yield client

    suggestion.stop()
    asyncio.get_event_loop().run_until_complete(client.aclose())
    _teams_module.SessionLocal = _orig_session_local_teams
    _db_session_module.SessionLocal = _orig_session_local_global
    app.dependency_overrides.pop(db_session, None)
    Base.metadata.drop_all(bind=test_engine)
    test_engine.dispose()


@pytest.fixture(autouse=True)
def _fresh_clip_cache() -> Generator[None, None, None]:
    """fashion-CLIP is cached per process: each test starts without it (and without a recorded failure)."""
    from playreveal.identification.team_clusterer import reset_clip_cache

    reset_clip_cache()
    yield
    reset_clip_cache()
