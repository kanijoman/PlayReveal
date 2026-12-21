"""CLI fallback for court calibration (no browser required).

Usage:
    python scripts/select_court_points.py <video_path> <output_json>

Opens a representative frame from the video. Click on the 6 reference marks
in the order shown in the on-screen overlay. Press 'r' to reset, 'q' to quit
without saving, Enter/Space to confirm and save.

The references are FIBA court landmarks (playreveal/court/landmarks.py), so each
click is a mark painted on the court. The output is the file that
CourtHomographyEstimator.load reads.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling helpers, also when loaded by path
sys.path.insert(0, str(_ROOT))  # the playreveal package, whatever the working directory
from console_output import make_output_safe  # noqa: E402

from playreveal.court.landmarks import COURT_LANDMARKS  # noqa: E402

# Corners and midcourt lines: marks painted on every court.
REFERENCE_IDS: tuple[str, ...] = ("c_bl", "c_br", "c_tr", "c_tl", "m_bl", "m_br")
_LANDMARKS = {lm.id: lm for lm in COURT_LANDMARKS}
_DESCRIPTIONS = {
    "c_bl": "bottom-left corner",
    "c_br": "bottom-right corner",
    "c_tr": "top-right corner",
    "c_tl": "top-left corner",
    "m_bl": "midcourt line, bottom sideline",
    "m_br": "midcourt line, top sideline",
}


def describe_reference(lm_id: str) -> str:
    """What to click for a reference: its place on the court and its coordinates."""
    lm = _LANDMARKS[lm_id]
    return f"{_DESCRIPTIONS.get(lm_id, lm_id)} ({lm.x_m:g}, {lm.y_m:g} m)"

_COLORS = [
    (0, 255, 0), (0, 200, 255), (255, 0, 0),
    (255, 0, 255), (0, 128, 255), (255, 200, 0),
]


def build_control_points(clicks: list[tuple[int, int]]) -> dict:
    """The JSON document read by CourtHomographyEstimator.load: pixel and court per point."""
    return {
        "control_points": [
            {
                "pixel_x": px,
                "pixel_y": py,
                "court": {"x_m": _LANDMARKS[lm_id].x_m, "y_m": _LANDMARKS[lm_id].y_m},
            }
            for (px, py), lm_id in zip(clicks, REFERENCE_IDS, strict=True)
        ]
    }


def save_control_points(clicks: list[tuple[int, int]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(build_control_points(clicks), indent=2), encoding="utf-8")


def _extract_representative_frame(video_path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    target_frame = int(fps * 30)  # 30 seconds in
    cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
    ok, frame = cap.read()
    if not ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Cannot read frame from {video_path}")
    return frame  # type: ignore[return-value]


class _PointCollector:
    def __init__(self, frame: np.ndarray) -> None:
        self._original = frame.copy()
        self._frame = frame.copy()
        self._clicks: list[tuple[int, int]] = []

    def _redraw(self) -> None:
        self._frame = self._original.copy()
        for i, (px, py) in enumerate(self._clicks):
            color = _COLORS[i % len(_COLORS)]
            cv2.circle(self._frame, (px, py), 8, color, -1)
            cv2.circle(self._frame, (px, py), 10, (255, 255, 255), 2)
            lm = _LANDMARKS[REFERENCE_IDS[i]]
            cv2.putText(
                self._frame,
                f"{i + 1} ({lm.x_m},{lm.y_m})",
                (px + 12, py - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )
        next_idx = len(self._clicks)
        if next_idx < len(REFERENCE_IDS):
            label = describe_reference(REFERENCE_IDS[next_idx])
            cv2.putText(
                self._frame,
                f"Click: {label}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 255),
                2,
            )
        else:
            cv2.putText(
                self._frame,
                "All points set. Press Enter to save, r to reset.",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
            )

    def on_click(self, event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(self._clicks) < len(REFERENCE_IDS):
            self._clicks.append((x, y))
            self._redraw()

    def reset(self) -> None:
        self._clicks = []
        self._redraw()

    def run(self) -> list[tuple[int, int]] | None:
        win = "PlayReveal — Court Calibration (r=reset, Enter=save, q=quit)"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(win, self.on_click)  # type: ignore[arg-type]
        self._redraw()
        while True:
            cv2.imshow(win, self._frame)
            key = cv2.waitKey(20) & 0xFF
            if key == ord("r"):
                self.reset()
            elif key in (13, 32) and len(self._clicks) == len(REFERENCE_IDS):
                cv2.destroyAllWindows()
                return self._clicks
            elif key == ord("q"):
                cv2.destroyAllWindows()
                return None
        return None  # pragma: no cover


def main(video_path: Path, output_path: Path) -> int:
    make_output_safe()
    frame = _extract_representative_frame(video_path)
    collector = _PointCollector(frame)
    clicks = collector.run()
    if clicks is None:
        print("Aborted. No file written.")
        return 1

    save_control_points(clicks, output_path)
    print(f"Saved {len(clicks)} control points to {output_path}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"Usage: python {sys.argv[0]} <video_path> <output_json>")
        sys.exit(1)
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
