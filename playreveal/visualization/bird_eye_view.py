"""Bird's-eye view renderer: projects player positions onto a court diagram.

Single responsibility: create a top-down 2D visualisation of the court.
"""

from __future__ import annotations

import numpy as np

from playreveal.court.coordinates import CourtCoordinateTransformer
from playreveal.court.models import COURT_LENGTH_M, COURT_WIDTH_M
from playreveal.detection.models import DetectionClass
from playreveal.tracking.models import TrackFrame

_COURT_COLOR = (34, 139, 34)  # dark green
_LINE_COLOR = (255, 255, 255)
_PLAYER_COLOR = (0, 200, 255)
_BALL_COLOR = (0, 128, 255)
_LINE_THICKNESS = 1
_PLAYER_RADIUS = 8


class BirdEyeViewRenderer:
    """Renders a top-down representation of the court with player positions."""

    def __init__(self, output_width_px: int = 600, output_height_px: int = 400) -> None:
        self._w = output_width_px
        self._h = output_height_px

    def court_template(self) -> np.ndarray:
        """Return a blank court image with basic line markings."""
        img = np.full((self._h, self._w, 3), _COURT_COLOR, dtype=np.uint8)
        self._draw_court_lines(img)
        return img

    def render(
        self,
        track_frame: TrackFrame,
        transformer: CourtCoordinateTransformer,
    ) -> np.ndarray:
        """Return a bird's-eye view with all tracked objects plotted."""
        import cv2  # noqa: PLC0415 (lazy)
        canvas = self.court_template()
        for snap in track_frame.confirmed_players():
            court = transformer.track_to_court(snap)
            px, py = self._court_to_pixel(court.x_m, court.y_m)
            color = _BALL_COLOR if snap.detection_class == DetectionClass.BALL else _PLAYER_COLOR
            cv2.circle(canvas, (px, py), _PLAYER_RADIUS, color, -1)
            cv2.putText(
                canvas,
                str(snap.track_id),
                (px + 10, py + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1,
            )
        return canvas

    def _court_to_pixel(self, x_m: float, y_m: float) -> tuple[int, int]:
        """Map court metres to pixel coordinates."""
        px = int(x_m / COURT_LENGTH_M * self._w)
        py = int((1 - y_m / COURT_WIDTH_M) * self._h)
        return (
            max(0, min(self._w - 1, px)),
            max(0, min(self._h - 1, py)),
        )

    def _draw_court_lines(self, img: np.ndarray) -> None:
        """Draw basic FIBA court markings."""
        import cv2  # noqa: PLC0415 (lazy)
        # Perimeter
        cv2.rectangle(img, (0, 0), (self._w - 1, self._h - 1), _LINE_COLOR, _LINE_THICKNESS)
        # Centre line
        cx = self._w // 2
        cv2.line(img, (cx, 0), (cx, self._h), _LINE_COLOR, _LINE_THICKNESS)
        # Centre circle (approximate)
        cv2.circle(
            img,
            (cx, self._h // 2),
            int(1.8 / COURT_WIDTH_M * self._h),
            _LINE_COLOR,
            _LINE_THICKNESS,
        )
