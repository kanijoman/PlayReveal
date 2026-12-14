"""Bridge between bench annotations and CVAT ("CVAT for video 1.1" XML).

Export: every bench box becomes a CVAT keyframe (frames are 0-based in CVAT),
with an outside="1" box where a track pauses or ends; court keypoints become
one "court" skeleton track whose nodes are the landmark ids.
Import: boxes between keyframes are interpolated linearly, as CVAT does, and a
track without a closing outside box lasts until the last frame; only keyframe
skeleton nodes count as court keypoints (interpolated nodes are not ground truth).
Segments, events and clock readings are not edited in CVAT.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Iterator
from typing import Any

from playreveal.court.landmarks import COURT_LANDMARKS, LANDMARKS_BY_ID
from playreveal.court.models import COURT_LENGTH_M, COURT_WIDTH_M
from playreveal.evaluation.annotations import (
    AnnotatedBox,
    ClipAnnotation,
    TrackAttributes,
    TrackClass,
)

COURT_LABEL = "court"
_LABEL_BY_CLASS = {
    TrackClass.PLAYER: "player",
    TrackClass.REFEREE: "referee",
    TrackClass.BALL: "ball",
    TrackClass.HOOP: "hoop",
    TrackClass.OTHER_PERSON: "other_person",
}
_CLASS_BY_LABEL = {label: cls for cls, label in _LABEL_BY_CLASS.items()}
_ATTRIBUTES = ("team", "jersey")
_PEOPLE_LABELS = ("player", "referee")


def cvat_labels() -> list[dict[str, Any]]:
    """Label definitions for CVAT's raw label constructor (task creation)."""
    attrs = [
        {"name": a, "input_type": "text", "mutable": False, "values": [""], "default_value": ""}
        for a in _ATTRIBUTES
    ]
    labels: list[dict[str, Any]] = [
        {"name": label, "type": "rectangle", "attributes": attrs if label in _PEOPLE_LABELS else []}
        for label in _LABEL_BY_CLASS.values()
    ]
    svg = "".join(
        f'<circle r="0.75" cx="{lm.x_m / COURT_LENGTH_M * 100:.2f}" '
        f'cy="{(1 - lm.y_m / COURT_WIDTH_M) * 100:.2f}" data-type="element node" '
        f'data-element-id="{i}" data-node-id="{i}" data-label-name="{lm.id}"></circle>'
        for i, lm in enumerate(COURT_LANDMARKS, start=1)
    )
    sublabels = [{"name": lm.id, "type": "points", "attributes": []} for lm in COURT_LANDMARKS]
    labels.append({"name": COURT_LABEL, "type": "skeleton", "sublabels": sublabels, "svg": svg})
    return labels


# --------------------------------------------------------------------------- export


def _box_element(track: ET.Element, box: AnnotatedBox, *, outside: bool, attrs: TrackAttributes | None) -> None:
    el = ET.SubElement(track, "box", {
        "frame": str(box.frame - 1), "keyframe": "1", "outside": "1" if outside else "0",
        "occluded": "1" if box.visibility == 0.0 else "0", "xtl": repr(box.x), "ytl": repr(box.y),
        "xbr": repr(box.x + box.w), "ybr": repr(box.y + box.h), "z_order": "0",
    })
    if attrs is not None:
        for name in _ATTRIBUTES:
            ET.SubElement(el, "attribute", {"name": name}).text = getattr(attrs, name) or ""


def _export_track(root: ET.Element, track_id: int, boxes: list[AnnotatedBox],
                  attrs: TrackAttributes | None, n_frames: int) -> None:
    label = _LABEL_BY_CLASS[boxes[0].cls]
    track = ET.SubElement(root, "track", {"id": str(track_id), "label": label, "source": "auto"})
    attrs = (attrs or TrackAttributes()) if label in _PEOPLE_LABELS else None
    for box, nxt in zip(boxes, [*boxes[1:], None], strict=True):
        _box_element(track, box, outside=False, attrs=attrs)
        gap_or_end = nxt.frame > box.frame + 1 if nxt else box.frame < n_frames
        if gap_or_end:
            _box_element(track, box.model_copy(update={"frame": box.frame + 1}), outside=True, attrs=attrs)


def _export_court(root: ET.Element, keypoints: dict[int, dict[str, tuple[float, float]]]) -> None:
    track = ET.SubElement(root, "track", {"id": str(10**6), "label": COURT_LABEL, "source": "manual"})
    for frame in sorted(keypoints):
        skeleton = ET.SubElement(track, "skeleton", {
            "frame": str(frame - 1), "keyframe": "1", "outside": "0", "z_order": "0"})
        for lm in COURT_LANDMARKS:
            point = keypoints[frame].get(lm.id)
            ET.SubElement(skeleton, "points", {
                "label": lm.id, "keyframe": "1", "outside": "0" if point else "1", "occluded": "0",
                "points": f"{point[0]!r},{point[1]!r}" if point else "0,0"})


def annotation_to_cvat_xml(annotation: ClipAnnotation, *, n_frames: int, width: int, height: int) -> str:
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    task = ET.SubElement(ET.SubElement(root, "meta"), "task")
    ET.SubElement(task, "size").text = str(n_frames)
    ET.SubElement(task, "mode").text = "interpolation"
    size = ET.SubElement(task, "original_size")
    ET.SubElement(size, "width").text = str(width)
    ET.SubElement(size, "height").text = str(height)
    by_track: dict[int, list[AnnotatedBox]] = {}
    for box in annotation.boxes:
        by_track.setdefault(box.track_id, []).append(box)
    for track_id, boxes in by_track.items():
        _export_track(root, track_id, boxes, annotation.tracks.get(track_id), n_frames)
    if annotation.keypoints:
        _export_court(root, annotation.keypoints)
    return ET.tostring(root, encoding="unicode")


# --------------------------------------------------------------------------- import


def _coords(el: ET.Element) -> tuple[float, float, float, float]:
    return tuple(float(el.get(k, "0")) for k in ("xtl", "ytl", "xbr", "ybr"))  # type: ignore[return-value]


def _interpolated(boxes: list[ET.Element], n_frames: int) -> Iterator[tuple[int, tuple[float, ...], bool]]:
    """(0-based frame, xyxy, occluded) for every frame where the track is inside."""
    keys = sorted(boxes, key=lambda b: int(b.get("frame", "0")))
    for cur, nxt in zip(keys, [*keys[1:], None], strict=True):
        if cur.get("outside") == "1":
            continue
        start, a = int(cur.get("frame", "0")), _coords(cur)
        end = int(nxt.get("frame", "0")) if nxt is not None else n_frames
        lerp = nxt is not None and nxt.get("outside") != "1"
        b = _coords(nxt) if lerp and nxt is not None else a
        for f in range(start, min(end, n_frames)):
            t = (f - start) / (end - start) if lerp else 0.0
            yield f, tuple(p + t * (q - p) for p, q in zip(a, b, strict=True)), cur.get("occluded") == "1"


def _track_attributes(track: ET.Element) -> TrackAttributes | None:
    values: dict[str, str | None] = dict.fromkeys(_ATTRIBUTES)
    for attr in track.iter("attribute"):
        if attr.get("name") in values and (attr.text or "").strip():
            values[attr.get("name", "")] = (attr.text or "").strip()
    return TrackAttributes(**values) if any(values.values()) else None


def _court_keypoints(track: ET.Element) -> dict[int, dict[str, tuple[float, float]]]:
    keypoints: dict[int, dict[str, tuple[float, float]]] = {}
    for skeleton in track.iter("skeleton"):
        frame = int(skeleton.get("frame", "0")) + 1
        for point in skeleton.iter("points"):
            is_key = point.get("keyframe", skeleton.get("keyframe")) == "1"
            if not is_key or point.get("outside") == "1" or point.get("label") not in LANDMARKS_BY_ID:
                continue
            u, v = (float(c) for c in point.get("points", "0,0").split(";")[0].split(","))
            keypoints.setdefault(frame, {})[point.get("label", "")] = (u, v)
    return keypoints


def cvat_xml_to_annotation(xml: str, *, clip_id: str, n_frames: int) -> ClipAnnotation:
    """Bench annotation (boxes, track attributes, court keypoints) from a CVAT export."""
    boxes: list[AnnotatedBox] = []
    tracks: dict[int, TrackAttributes] = {}
    keypoints: dict[int, dict[str, tuple[float, float]]] = {}
    for track in ET.fromstring(xml).iter("track"):
        label, track_id = track.get("label", ""), int(track.get("id", "0"))
        if label == COURT_LABEL:
            keypoints.update(_court_keypoints(track))
            continue
        if label not in _CLASS_BY_LABEL:
            raise ValueError(f"unknown CVAT label '{label}' in track {track_id}")
        for f, (x1, y1, x2, y2), occluded in _interpolated(list(track.iter("box")), n_frames):
            boxes.append(AnnotatedBox(frame=f + 1, track_id=track_id, x=x1, y=y1, w=x2 - x1,
                                      h=y2 - y1, cls=_CLASS_BY_LABEL[label],
                                      visibility=0.0 if occluded else 1.0))
        attrs = _track_attributes(track)
        if attrs is not None:
            tracks[track_id] = attrs
    return ClipAnnotation(clip_id=clip_id, boxes=boxes, tracks=tracks, keypoints=keypoints)
