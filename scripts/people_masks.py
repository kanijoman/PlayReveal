"""The people in a picture, cut out (#188): RF-DETR finds them and SAM 2.1 draws each of them.

SAM sees any picture at 1024 px, where whoever is far away is a smudge: each person is drawn in the piece of the picture
that holds them whole, and only those that no piece does, in the whole picture.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from playreveal.config import Phase1Config  # noqa: E402
from playreveal.detection.failures import FailureTally  # noqa: E402
from playreveal.detection.models import DetectionBatch, DetectionClass  # noqa: E402
from playreveal.detection.rfdetr_detector import RfDetrPlayerDetector  # noqa: E402
from playreveal.ingestion.preprocessor import ProcessedFrame  # noqa: E402
from playreveal.ingestion.video_reader import VideoFrame  # noqa: E402

Finder = Callable[[np.ndarray], np.ndarray]  # a picture (BGR) -> 255 where there is somebody
Cut = Callable[[np.ndarray, np.ndarray], np.ndarray]  # a picture (RGB), n boxes in it (x0, y0, x1, y1) -> n masks

SAM_MODEL = "facebook/sam2.1-hiera-small"
_CONFIDENCE = 0.25  # better some floor hidden for nothing than a line drawn over somebody
_TILE, _TILES = (1000, 800), (3, 2)  # px and how many: columns, rows
_INSIDE_PX, _OUTSIDE_PX = 6, -4  # room that a box needs to the edge of a piece, and to that of the picture
_SPILL_PX = 8  # a mask reaches so far out of its box; what is farther is a stain
_GPU_SHARE = 0.22  # leaves room for a training


class PeopleDetector(Protocol):
    failures: FailureTally

    def detect(self, frame: ProcessedFrame) -> DetectionBatch: ...


def people_mask(rgb: np.ndarray, boxes: np.ndarray, cut: Cut) -> np.ndarray:
    """255 where the people of *boxes* are."""
    height, width = rgb.shape[:2]
    mask, left = np.zeros((height, width), np.uint8), np.asarray(boxes, float).reshape(-1, 4)
    for tile in [*_tiles(width, height), (0, 0, width, height)]:
        whole = _held(left, tile, (width, height))
        mine, left = left[whole], left[~whole]
        if len(mine):
            x0, y0, x1, y1 = tile
            inside = mine - (x0, y0, x0, y0)
            for person, box in zip(cut(rgb[y0:y1, x0:x1], inside), inside, strict=True):
                near = _around(box, person.shape)
                mask[y0:y1, x0:x1][near][person[near] > 0] = 255
    return mask


def _tiles(width: int, height: int) -> list[tuple[int, int, int, int]]:
    lefts, tops = (
        np.linspace(0, side - tile, count).astype(int).tolist() if side > tile else [0]
        for side, tile, count in zip((width, height), _TILE, _TILES, strict=True)
    )
    return [(x, y, min(width, x + _TILE[0]), min(height, y + _TILE[1])) for y in tops for x in lefts]


def _held(boxes: np.ndarray, tile: tuple[int, int, int, int], size: tuple[int, int]) -> np.ndarray:
    """Which boxes are whole inside a piece; the last one, all the picture, takes whoever is left."""
    if tile == (0, 0, *size):
        return np.ones(len(boxes), bool)
    room = (boxes - tile) * (1, 1, -1, -1)
    needed = np.where(np.array(tile) == (0, 0, *size), _OUTSIDE_PX, _INSIDE_PX)
    return np.asarray((room >= needed).all(axis=1))


def _around(box: np.ndarray, shape: tuple[int, ...]) -> tuple[slice, slice]:
    x0, y0, x1, y1 = box.astype(int)
    return (slice(max(0, y0 - _SPILL_PX), min(shape[0], y1 + _SPILL_PX + 1)),
            slice(max(0, x0 - _SPILL_PX), min(shape[1], x1 + _SPILL_PX + 1)))


def load_finder(cfg: Phase1Config) -> Finder:
    """The two models on the GPU."""
    import torch  # noqa: PLC0415 (lazy, heavy)

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(_GPU_SHARE)
    detector = RfDetrPlayerDetector(cfg.rfdetr_size, cfg.rfdetr_weights_dir, _CONFIDENCE, cfg.device)
    detector.load()
    return finder_of(detector, _load_sam(cfg.device))


def finder_of(detector: PeopleDetector, cut: Cut) -> Finder:
    def find(bgr: np.ndarray) -> np.ndarray:
        found = detector.detect(ProcessedFrame(VideoFrame(0, 0.0, bgr))).detections
        if detector.failures.failed:  # its batch is empty: lines would be learnt over whoever is there
            raise RuntimeError(detector.failures.message())
        boxes = [d.bbox for d in found if d.detection_class is DetectionClass.PLAYER]
        corners = np.array([[b.x_min, b.y_min, b.x_max, b.y_max] for b in boxes], float).reshape(-1, 4)
        return people_mask(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), corners, cut)

    return find


def _load_sam(device: str) -> Cut:
    import torch  # noqa: PLC0415 (lazy, heavy)
    from transformers import Sam2Model, Sam2Processor  # noqa: PLC0415 (lazy, heavy)

    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    processor: Any = Sam2Processor.from_pretrained(SAM_MODEL)
    model: Any = Sam2Model.from_pretrained(SAM_MODEL, dtype=dtype).to(device).eval()

    def cut(rgb: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        inputs = processor(images=rgb, input_boxes=[boxes.tolist()], return_tensors="pt").to(device)
        inputs["pixel_values"] = inputs["pixel_values"].to(dtype)
        with torch.no_grad():
            seen = model(**inputs, multimask_output=False)
        masks = processor.post_process_masks(seen.pred_masks.float().cpu(), inputs["original_sizes"].cpu())
        return np.asarray(masks[0][:, 0].numpy() > 0)

    return cut
