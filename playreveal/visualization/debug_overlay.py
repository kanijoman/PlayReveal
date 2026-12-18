"""Debug overlay renderer: draws track info onto a video frame for QA.

Single responsibility: visual annotation. Never mutates the input frame.
"""

from __future__ import annotations

import numpy as np

from playreveal.court.coordinates import CourtCoordinateTransformer
from playreveal.tracking.models import TrackFrame, TrackState

_COLOR_BY_STATE = {
    TrackState.CONFIRMED: (0, 255, 0),
    TrackState.TENTATIVE: (0, 200, 255),
    TrackState.LOST: (100, 100, 100),
}
_BALL_COLOR = (0, 128, 255)
_FONT_SCALE = 0.5
_THICKNESS = 2


class DebugOverlayRenderer:
    """Draws bounding boxes, track IDs, and court coordinates on a video frame."""

    def __init__(
        self,
        show_ids: bool = True,
        show_court_coords: bool = True,
    ) -> None:
        self._show_ids = show_ids
        self._show_court_coords = show_court_coords

    def render(
        self,
        frame: np.ndarray,
        track_frame: TrackFrame,
        transformer: CourtCoordinateTransformer,
    ) -> np.ndarray:
        """Return an annotated copy of the frame. The original is not modified."""
        canvas = frame.copy()
        for snap in track_frame.snapshots:
            color = _COLOR_BY_STATE.get(snap.state, (255, 255, 255))
            self._draw_bbox(
                canvas, snap.bbox.x_min, snap.bbox.y_min, snap.bbox.x_max, snap.bbox.y_max, color
            )
            label_parts: list[str] = []
            if self._show_ids:
                label_parts.append(f"#{snap.track_id}")
            if self._show_court_coords:
                court = transformer.track_to_court(snap)
                label_parts.append(f"({court.x_m:.1f},{court.y_m:.1f})")
            if label_parts:
                self._draw_label(
                    canvas,
                    " ".join(label_parts),
                    int(snap.bbox.x_min),
                    int(snap.bbox.y_min) - 6,
                    color,
                )
        return canvas

    def _draw_bbox(
        self,
        canvas: np.ndarray,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: tuple[int, int, int],
    ) -> None:
        import cv2  # noqa: PLC0415 (lazy)

        cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), color, _THICKNESS)

    def _draw_label(
        self,
        canvas: np.ndarray,
        text: str,
        x: int,
        y: int,
        color: tuple[int, int, int],
    ) -> None:
        import cv2  # noqa: PLC0415 (lazy)

        cv2.putText(canvas, text, (x, max(y, 10)), cv2.FONT_HERSHEY_SIMPLEX, _FONT_SCALE, color, _THICKNESS)
