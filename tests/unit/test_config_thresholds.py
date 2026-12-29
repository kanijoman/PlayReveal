"""Domain thresholds come from Phase1Config, in seconds where they depend on the fps (#113).

60 frames are 2.4 s at 25 fps and 1.2 s at 50: a threshold counted in frames changes meaning with
the processed fps, so the configuration speaks seconds and one helper converts.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from playreveal.config import seconds_to_frames

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("seconds", "fps", "frames"),
    [
        (2.4, 25.0, 60),   # 2.4 * 25 is 60.00000000000001 or 59.99999999999999: never one frame short
        (0.4, 25.0, 10),
        (0.4, 12.5, 5),
        (0.4, 5.0, 2),
        (0.4, 50.0, 20),
        (0.01, 25.0, 1),   # a limit is at least one frame
    ],
)
def test_seconds_to_frames(seconds: float, fps: float, frames: int) -> None:
    assert seconds_to_frames(seconds, fps) == frames


#END


def test_court_tracking_settings_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Review of #168: the new registration settings (detector, keyframes, thresholds) had no PLAYREVEAL_* override."""
    import playreveal.config as config

    monkeypatch.setattr(config, "_default_config", None)
    monkeypatch.setenv("PLAYREVEAL_COURT_FEATURE_DETECTOR", "orb")
    monkeypatch.setenv("PLAYREVEAL_COURT_USE_KEYFRAMES", "false")
    monkeypatch.setenv("PLAYREVEAL_COURT_ORB_FAST_THRESHOLD", "7")
    try:
        tracking = config.get_config().court_tracking
        assert (tracking.feature_detector, tracking.use_keyframes, tracking.orb_fast_threshold) == ("orb", False, 7)
        assert tracking.feature_count == 2000  # the rest keeps its default
    finally:
        config._default_config = None


def test_the_settings_of_a_section_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Review of #192: camera and line model had no PLAYREVEAL_* override; a list of thresholds is written as JSON."""
    import playreveal.config as config

    monkeypatch.setattr(config, "_default_config", None)
    monkeypatch.setenv("PLAYREVEAL_CAMERA_KEYFRAME_EVERY_S", "4")
    monkeypatch.setenv("PLAYREVEAL_CAMERA_FIT_CAPS_PX", "[20, 5]")
    monkeypatch.setenv("PLAYREVEAL_COURT_MODELS_LINE_WEIGHTS", "models/other.pt")
    monkeypatch.setenv("PLAYREVEAL_MOTION_WINDOW_S", "0.6")
    monkeypatch.setenv("PLAYREVEAL_MATCHES_ARCHIVE_REPO", "me/archive")
    try:
        cfg = config.get_config()
        assert (cfg.camera.keyframe_every_s, cfg.camera.fit_caps_px) == (4.0, (20.0, 5.0))
        assert cfg.camera.min_score == config.CameraConfig().min_score  # the rest keeps its default
        assert cfg.court_models.line_weights == Path("models/other.pt")
        assert cfg.court_tracking == config.CourtTrackingConfig()  # COURT_MODELS_* is not of COURT_*
        assert cfg.motion == config.MotionConfig(window_s=0.6)
        assert cfg.matches.archive_repo == "me/archive"
    finally:
        config._default_config = None
