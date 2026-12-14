"""Turn SAM 3 video outputs into bench boxes (pre-annotation, always human-corrected).

Pure conversion; the model itself runs in playreveal/evaluation/sam_runner.py.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from playreveal.evaluation.annotations import AnnotatedBox, TrackClass


@dataclass(frozen=True)
class SamFrame:
    """Objects SAM tracks on one frame (0-based index, boxes in original pixels, XYXY)."""

    frame_idx: int
    object_ids: list[int]
    boxes_xyxy: list[tuple[float, float, float, float]]
    prompt_to_obj_ids: Mapping[str, list[int]]


def sam_frames_to_boxes(
    frames: Iterable[SamFrame], prompt_classes: Mapping[str, TrackClass]
) -> list[AnnotatedBox]:
    """Bench boxes (1-based frames) whose class comes from the prompt that found each object."""
    obj_class: dict[int, TrackClass] = {}
    boxes: list[AnnotatedBox] = []
    for frame in frames:
        for prompt, obj_ids in frame.prompt_to_obj_ids.items():
            if prompt in prompt_classes:
                for obj_id in obj_ids:
                    obj_class.setdefault(obj_id, prompt_classes[prompt])
        for obj_id, (x1, y1, x2, y2) in zip(frame.object_ids, frame.boxes_xyxy, strict=True):
            cls = obj_class.get(obj_id)
            if cls is None or x2 <= x1 or y2 <= y1:
                continue
            boxes.append(
                AnnotatedBox(frame=frame.frame_idx + 1, track_id=obj_id, x=x1, y=y1,
                             w=x2 - x1, h=y2 - y1, cls=cls)
            )
    return boxes
