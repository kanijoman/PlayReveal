"""Smoke test: extract_colors_with_detection must produce white, red, and black
clusters from the known Gijón – Coruña test recording.

Run with:
  .venv\\Scripts\\python.exe -m pytest tests/smoke/test_color_extraction_real_video.py -v

If the test fails, run the diagnostic script first to see a step-by-step trace:
  .venv\\Scripts\\python.exe scripts/diagnose_colors.py
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

# Load .env before the skipif conditions are evaluated at collection time.
try:
    from dotenv import load_dotenv  # type: ignore[import-untyped]

    load_dotenv()
except ImportError:
    pass

_VIDEO = Path(
    r"C:\Users\Manuel Herman\Videos"
    r"\vlc-record-2026-04-08-15h28m51s-LIGA FEMENINA 2. JORNADA 23. GIJÓN - CORUÑA-.ts"
)

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.skipif(not _VIDEO.exists(), reason="Test video not found"),
    pytest.mark.skipif(not os.getenv("ROBOFLOW_API_KEY"), reason="ROBOFLOW_API_KEY not set"),
]


def _is_white(hsv: list[float]) -> bool:
    """Achromatic bright: S must be very low so the swatch looks visually white."""
    return hsv[1] < 30 and hsv[2] > 200


def _is_black(hsv: list[float]) -> bool:
    """Very low brightness: V must be low enough that the swatch looks dark/black."""
    return hsv[2] < 100


def _is_red(hsv: list[float]) -> bool:
    """High saturation, hue near 0 or 180 (OpenCV H wraparound), decent brightness."""
    return (hsv[0] < 15 or hsv[0] > 165) and hsv[1] > 70 and hsv[2] > 70


class TestColorExtractionRealVideo:
    """Bug 7 regression: colour extraction must use YOLO bboxes, not blind pixels.

    The Gijón–Coruña recording has:
      - Home team (Gijón):   white jerseys
      - Away team (Coruña):  red jerseys
      - Referees:            black shirts

    Bug A — wrong detector: extract_colors_with_detection always instantiated
    PlayerDetector (needs models/basketball.pt) instead of RoboflowPlayerDetector.
    Fixed by mirroring the Phase1Pipeline._build_components() detector factory.

    Bug B — empty frame_indices for .ts containers: OpenCV cap.get(FRAME_COUNT)
    returns 0 for some MPEG-TS recordings, making range(0,0,step)=empty set so
    every frame was skipped and the fallback sample_jersey_colors ran instead.
    Fixed by using modulo sampling with sample_every=1 for unknown-length containers.

    Bug C — _dominant_hsv largest-cluster was the court background: the court
    floor is teal (H≈140, S≈60, V≈200) and fills 50-60% of each player crop.
    KMeans(k=2) + argmax returned the court colour for every player.
    Fixed by a priority-based pixel selector:
      - S<50, V>180 → achromatic-bright = white jersey pixels → return their median
      - V<80 → very-dark = black jersey pixels → return their median
      - Otherwise → KMeans on chromatic pixels, take most-saturated centre

    After the fix the cluster centres visually match white, black, and red:
      - White cluster: S<30, V>200
      - Black cluster: V<100
      - Red cluster:   H>165, S>70, V>70
    """

    @pytest.fixture(scope="class")
    def clusters(self) -> list[list[float]]:
        from playreveal.config import Phase1Config
        from playreveal.pipeline.color_extraction import extract_colors_with_detection

        cfg = Phase1Config(
            roboflow_model_id=os.getenv(
                "ROBOFLOW_MODEL_ID", "basketball-players-fy4c2-vfsuv/7"
            ),
            color_sample_frames=30,
            n_team_clusters=3,
        )
        return extract_colors_with_detection(str(_VIDEO), cfg, lambda _: None)

    def test_returns_three_clusters(self, clusters: list[list[float]]) -> None:
        assert len(clusters) == 3, f"Expected 3 clusters, got {len(clusters)}: {clusters}"

    def test_has_white_cluster(self, clusters: list[list[float]]) -> None:
        assert any(_is_white(c) for c in clusters), (
            "No white cluster (S<60, V>150) found in:\n"
            + "\n".join(f"  H={c[0]:.1f} S={c[1]:.1f} V={c[2]:.1f}" for c in clusters)
        )

    def test_has_black_cluster(self, clusters: list[list[float]]) -> None:
        assert any(_is_black(c) for c in clusters), (
            "No black cluster (V<90) found in:\n"
            + "\n".join(f"  H={c[0]:.1f} S={c[1]:.1f} V={c[2]:.1f}" for c in clusters)
        )

    def test_has_red_cluster(self, clusters: list[list[float]]) -> None:
        assert any(_is_red(c) for c in clusters), (
            "No red cluster (H<15 or H>165, S>70, V>70) found in:\n"
            + "\n".join(f"  H={c[0]:.1f} S={c[1]:.1f} V={c[2]:.1f}" for c in clusters)
        )
