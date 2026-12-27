"""Domain thresholds come from Phase1Config, in seconds where they depend on the fps (#113).

60 frames are 2.4 s at 25 fps and 1.2 s at 50: a threshold counted in frames changes meaning with
the processed fps, so the configuration speaks seconds and one helper converts.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from playreveal.config import JerseyColorConfig, Phase1Config, seconds_to_frames
from playreveal.identification.color_extractor import JerseyColorExtractor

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


def _crop(parts: list[tuple[int, int, int, float]]) -> np.ndarray:
    """A 20x(5*len) crop of vertical bands (H, S, V, share of the width)."""
    width = 100
    hsv = np.zeros((20, width, 3), dtype=np.uint8)
    x = 0
    for h, s, v, share in parts:
        end = x + round(width * share)
        hsv[:, x:end] = (h, s, v)
        x = end
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


class TestJerseyColorThresholds:
    def test_white_share_threshold_is_configurable(self) -> None:
        crop = _crop([(0, 10, 250, 0.3), (100, 200, 200, 0.7)])  # 30 % white, the rest blue
        default = JerseyColorExtractor()._dominant_hsv(crop)
        strict = JerseyColorExtractor(
            thresholds=JerseyColorConfig(white_min_share=0.5)
        )._dominant_hsv(crop)
        assert default.s_mean < 50   # white wins at the default 15 %
        assert strict.s_mean > 150   # and not when 50 % is required

    def test_white_saturation_limit_is_configurable(self) -> None:
        crop = _crop([(20, 70, 250, 0.5), (20, 70, 100, 0.5)])
        default = JerseyColorExtractor()._dominant_hsv(crop)
        tinted_white = JerseyColorExtractor(
            thresholds=JerseyColorConfig(white_max_saturation=100)
        )._dominant_hsv(crop)
        assert default.v_mean < 200        # S=70 is chromatic by default: mean of both halves
        assert tinted_white.v_mean > 240   # accepted as white: the bright half only

    def test_the_pipeline_config_carries_the_jersey_thresholds(self) -> None:
        assert Phase1Config().jersey_color == JerseyColorConfig()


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
    try:
        cfg = config.get_config()
        assert (cfg.camera.keyframe_every_s, cfg.camera.fit_caps_px) == (4.0, (20.0, 5.0))
        assert cfg.camera.min_score == config.CameraConfig().min_score  # the rest keeps its default
        assert cfg.court_models.line_weights == Path("models/other.pt")
        assert cfg.court_tracking == config.CourtTrackingConfig()  # COURT_MODELS_* is not of COURT_*
        assert cfg.motion == config.MotionConfig(window_s=0.6)
    finally:
        config._default_config = None
