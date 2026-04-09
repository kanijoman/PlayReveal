"""Detection domain models — immutable, no inference logic."""

from __future__ import annotations

import enum

from pydantic import BaseModel, Field, model_validator


class DetectionClass(enum.StrEnum):
    PLAYER = "PLAYER"
    BALL = "BALL"
    REFEREE = "REFEREE"


class BoundingBox(BaseModel):
    """Axis-aligned bounding box in pixel coordinates."""

    model_config = {"frozen": True}

    x_min: float
    y_min: float
    x_max: float
    y_max: float

    @model_validator(mode="after")
    def _validate_ordering(self) -> BoundingBox:
        if self.x_max <= self.x_min or self.y_max <= self.y_min:
            raise ValueError("x_max/y_max must be strictly greater than x_min/y_min")
        return self

    @property
    def width(self) -> float:
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        return self.y_max - self.y_min

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return (self.x_min + self.width / 2, self.y_min + self.height / 2)

    def foot_point(self) -> tuple[float, float]:
        """Centre of the bottom edge — used for ground-plane homography mapping."""
        return (self.x_min + self.width / 2, self.y_max)

    def scale(self, scale_x: float, scale_y: float) -> BoundingBox:
        """Return a new BoundingBox scaled back to original frame coordinates."""
        return BoundingBox(
            x_min=self.x_min * scale_x,
            y_min=self.y_min * scale_y,
            x_max=self.x_max * scale_x,
            y_max=self.y_max * scale_y,
        )


class Detection(BaseModel):
    model_config = {"frozen": True}

    frame_idx: int
    timestamp_ms: float
    bbox: BoundingBox
    detection_class: DetectionClass
    confidence: float = Field(..., ge=0.0, le=1.0)


class DetectionBatch(BaseModel):
    model_config = {"frozen": True}

    frame_idx: int
    timestamp_ms: float
    detections: list[Detection]

    def players(self) -> list[Detection]:
        return [d for d in self.detections if d.detection_class == DetectionClass.PLAYER]

    def ball(self) -> Detection | None:
        balls = [d for d in self.detections if d.detection_class == DetectionClass.BALL]
        if not balls:
            return None
        return max(balls, key=lambda d: d.confidence)

    def referees(self) -> list[Detection]:
        return [d for d in self.detections if d.detection_class == DetectionClass.REFEREE]
