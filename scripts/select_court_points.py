"""CLI fallback for court calibration (no browser required).

Usage:
    python scripts/select_court_points.py <video_path> <output_json>

Opens a representative frame from the video. Click on 6 reference points
in the order shown in the on-screen overlay. Press 'r' to reset, 'q' to quit
without saving, Enter/Space to confirm and save.

Reference points (basketball court, origin = bottom-left corner, FIBA dimensions):
  1. Restricted-area left  — bottom baseline  (1.25, 0.0)
  2. Restricted-area left  — front            (1.25, 5.80)
  3. Restricted-area right — bottom baseline  (26.75, 0.0)
  4. Restricted-area right — front            (26.75, 5.80)
  5. Centre line — left sideline              (14.0, 0.0)
  6. Centre line — right sideline             (14.0, 15.0)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling helpers, also when loaded by path
from console_output import make_output_safe  # noqa: E402

_REFERENCE_POINTS: list[tuple[str, float, float]] = [
    ("1. Restricted-area left  – baseline",  1.25,  0.00),
    ("2. Restricted-area left  – front",     1.25,  5.80),
    ("3. Restricted-area right – baseline", 26.75,  0.00),
    ("4. Restricted-area right – front",    26.75,  5.80),
    ("5. Centre line – left sideline",      14.00,  0.00),
    ("6. Centre line – right sideline",     14.00, 15.00),
]

_COLORS = [
    (0, 255, 0), (0, 200, 255), (255, 0, 0),
    (255, 0, 255), (0, 128, 255), (255, 200, 0),
]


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
            label, cx, cy = _REFERENCE_POINTS[i]
            cv2.putText(
                self._frame,
                f"{i + 1} ({cx},{cy})",
                (px + 12, py - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )
        next_idx = len(self._clicks)
        if next_idx < len(_REFERENCE_POINTS):
            label, _, _ = _REFERENCE_POINTS[next_idx]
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
        if event == cv2.EVENT_LBUTTONDOWN and len(self._clicks) < len(_REFERENCE_POINTS):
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
            elif key in (13, 32) and len(self._clicks) == len(_REFERENCE_POINTS):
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

    points = [
        {
            "pixel_x": px,
            "pixel_y": py,
            "court_x_m": cx,
            "court_y_m": cy,
        }
        for (px, py), (_, cx, cy) in zip(clicks, _REFERENCE_POINTS)
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps({"control_points": points}, indent=2), encoding="utf-8")
    print(f"Saved {len(points)} control points to {output_path}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"Usage: python {sys.argv[0]} <video_path> <output_json>")
        sys.exit(1)
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
