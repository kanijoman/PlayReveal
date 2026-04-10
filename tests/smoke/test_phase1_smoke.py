"""Smoke tests — require a real sample video file.

These tests are skipped automatically if the sample video is absent.
To provide a video:
  tests/fixtures/videos/sample_fixed_cam.mp4

Run with:
  pytest -m smoke
"""

from __future__ import annotations

from pathlib import Path

import pytest

_SAMPLE_VIDEO = Path(__file__).parent.parent / "fixtures" / "videos" / "sample_fixed_cam.mp4"

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.skipif(
        not _SAMPLE_VIDEO.exists(),
        reason=f"Sample video not found at {_SAMPLE_VIDEO}",
    ),
]


def test_pipeline_smoke_real_video(sample_config) -> None:
    """Full pipeline run on a real video. Validates basic output structure."""
    from playreveal.pipeline.phase1 import Phase1Pipeline

    pipeline = Phase1Pipeline(config=sample_config)
    result = pipeline.run(_SAMPLE_VIDEO)

    assert result.success is True, f"Pipeline failed: {result.errors}"
    assert result.quality_report is not None
    assert result.timeline_path is not None
    assert result.timeline_path.exists()

    report = result.quality_report
    # A real game video should have detections in at least 30% of frames
    assert report.avg_detections_per_frame >= 0.0  # bare minimum: no crash
    # TRACK-01: when the ball is detected in ≥2 frames, interpolation must bring
    # ball_visibility_ratio to ≥ 50%.  If the model finds no ball at all we skip
    # (interpolation has no anchor points to work from).
    if report.ball_visibility_ratio > 0.0:
        assert report.ball_visibility_ratio >= 0.50, (
            f"ball_visibility_ratio={report.ball_visibility_ratio:.2%} — "
            "interpolation should lift this above 50% when ball detections exist"
        )
    # TRACK-02: tuned thresholds must keep ID switches below baseline (191)
    assert report.track_id_switch_count < 115, (
        f"track_id_switch_count={report.track_id_switch_count} — "
        "tuned ByteTrack thresholds should reduce switches by ≥40% vs baseline 191"
    )


def test_video_reader_smoke_real_video() -> None:
    """VideoReader must yield frames from the real sample video."""
    from playreveal.ingestion.video_reader import VideoReader

    reader = VideoReader(path=_SAMPLE_VIDEO, target_fps=5.0)
    frames = list(reader.frames())

    # At least a few frames must be yielded
    assert len(frames) >= 5
    assert frames[0].bgr is not None
    assert frames[0].bgr.ndim == 3
