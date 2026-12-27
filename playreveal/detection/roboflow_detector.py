"""Person and ball detector of the Roboflow serverless API. It needs the network and a key."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any

from playreveal.detection.class_names import class_for_name
from playreveal.detection.detector import Detector, Found
from playreveal.ingestion.preprocessor import ProcessedFrame

logger = logging.getLogger(__name__)

_API_URL = "https://serverless.roboflow.com"


class RoboflowPlayerDetector(Detector):
    """A model hosted there: each frame is a request, with the picture resized to the working size."""

    def __init__(self, model_id: str, api_key: str, confidence_threshold: float = 0.45) -> None:
        super().__init__(confidence_threshold)
        self._model_id = model_id
        self._api_key = api_key
        self._client: Any = None

    def load(self) -> None:
        """The client of the API: there are no weights here."""
        if self._client is None:
            from inference_sdk import InferenceHTTPClient

            self._client = InferenceHTTPClient(api_url=_API_URL, api_key=self._api_key)
            logger.info("Roboflow inference client ready (model=%s)", self._model_id)

    def _find(self, frame: ProcessedFrame) -> Iterator[Found]:
        self.load()
        for seen in self._client.infer(frame.bgr_resized, model_id=self._model_id).get("predictions", []):
            confidence = float(seen.get("confidence", 0.0))
            if confidence >= self._confidence_threshold:
                yield _corners(seen, frame), class_for_name(seen.get("class", "")), confidence


def _corners(seen: dict[str, Any], frame: ProcessedFrame) -> tuple[float, float, float, float]:
    """Of a box given by its centre and its size, in pixels of the original frame."""
    x, y, half_width, half_height = seen["x"], seen["y"], seen["width"] / 2, seen["height"] / 2
    return ((x - half_width) * frame.scale_x, (y - half_height) * frame.scale_y,
            (x + half_width) * frame.scale_x, (y + half_height) * frame.scale_y)
