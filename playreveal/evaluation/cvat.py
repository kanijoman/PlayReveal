"""Bridge between bench annotations and CVAT ("CVAT for video 1.1" XML).

Export: bench boxes become CVAT keyframes (frames are 0-based in CVAT), with an
outside="1" box where a track pauses or ends; with a keyframe tolerance only the
keyframes needed to rebuild every box by linear interpolation within that many
pixels are kept (Ramer-Douglas-Peucker per continuous run; run ends and changes
of visibility always stay), so a person corrects a track by moving a few
keyframes. Court keypoints become one "court" skeleton track whose nodes carry the
readable names of the landmarks (`cvat_template.NODE_NAMES`; the ids of older tasks are read too).
Import: boxes between keyframes are interpolated linearly, as CVAT does, and a
track without a closing outside box lasts until the last frame; only keyframe
skeleton nodes count as court keypoints (interpolated nodes are not ground truth).
Segments, events and clock readings are not edited in CVAT.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Iterable, Iterator
from typing import Any

import numpy as np

from playreveal.court.landmarks import COURT_LANDMARKS
from playreveal.evaluation.annotations import (
    AnnotatedBox,
    ClipAnnotation,
    TrackAttributes,
    TrackClass,
)
from playreveal.evaluation.cvat_template import NODE_NAMES, court_svg, landmark_of

COURT_LABEL = "court"
_LABEL_BY_CLASS = {
    TrackClass.PLAYER: "player",
    TrackClass.REFEREE: "referee",
    TrackClass.BALL: "ball",
    TrackClass.HOOP: "hoop",
    TrackClass.OTHER_PERSON: "other_person",
}
_CLASS_BY_LABEL = {label: cls for cls, label in _LABEL_BY_CLASS.items()}
_ATTRIBUTES = ("team", "jersey", "name")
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
    sublabels = [{"name": NODE_NAMES[lm.id], "type": "points", "attributes": []} for lm in COURT_LANDMARKS]
    labels.append({"name": COURT_LABEL, "type": "skeleton", "sublabels": sublabels, "svg": court_svg()})
    return labels


def label_attribute_updates(current: Iterable[tuple[int, str, Iterable[str]]]) -> list[dict[str, Any]]:
    """Label patches (id + the attributes it lacks) that bring a task up to `cvat_labels()`.

    A task keeps the labels it was created with, so tasks older than an attribute need this.
    *current* is (label id, label name, attribute names) per label of the task; labels the
    task does not have are never created and existing attributes are never touched.
    """
    wanted = {label["name"]: label["attributes"] for label in cvat_labels() if label.get("attributes")}
    updates: list[dict[str, Any]] = []
    for label_id, name, attribute_names in current:
        have = set(attribute_names)
        missing = [a for a in wanted.get(name, []) if a["name"] not in have]
        if missing:
            updates.append({"id": label_id, "attributes": missing})
    return updates


def court_label_update(court_id: int, nodes: Iterable[tuple[int, str]], *, svg: str) -> dict[str, Any] | None:
    """Patch of the task's `court` skeleton that gives its nodes their readable names (None: already named).

    *nodes* is (label id, name) per node; ids and the template CVAT stored (*svg*) are kept, so the
    annotations stay on their nodes. CVAT only renames a node through its skeleton.
    """
    current = list(nodes)
    renamed = [(i, NODE_NAMES.get(name, name)) for i, name in current]
    if renamed == current:
        return None
    return {"id": court_id, "svg": svg, "sublabels": [{"id": i, "name": n, "type": "points"} for i, n in renamed]}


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


def _runs(boxes: list[AnnotatedBox]) -> Iterator[list[AnnotatedBox]]:
    """Maximal runs of consecutive frames."""
    run: list[AnnotatedBox] = []
    for box in boxes:
        if run and box.frame != run[-1].frame + 1:
            yield run
            run = []
        run.append(box)
    if run:
        yield run


def _rdp_keep(xyxy: np.ndarray, tolerance: float) -> set[int]:
    """Indices whose boxes rebuild the run by linear interpolation within *tolerance* px."""
    keep = {0, len(xyxy) - 1}
    stack = [(0, len(xyxy) - 1)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        t = (np.arange(i + 1, j) - i)[:, None] / (j - i)
        error = np.abs(xyxy[i + 1:j] - (xyxy[i] + t * (xyxy[j] - xyxy[i]))).max(axis=1)
        k = int(error.argmax())
        if error[k] > tolerance:
            keep.add(i + 1 + k)
            stack += [(i, i + 1 + k), (i + 1 + k, j)]
    return keep


def _keyframe_indices(run: list[AnnotatedBox], tolerance: float) -> list[int]:
    if tolerance <= 0:
        return list(range(len(run)))
    xyxy = np.array([(b.x, b.y, b.x + b.w, b.y + b.h) for b in run], dtype=float)
    # Each visibility change starts a sub-run: RDP within it keeps every chord validated.
    cuts = [0, *(i for i in range(1, len(run)) if run[i].visibility != run[i - 1].visibility), len(run)]
    keep: set[int] = set()
    for start, end in zip(cuts, cuts[1:], strict=False):
        keep |= {start + k for k in _rdp_keep(xyxy[start:end], tolerance)}
    return sorted(keep)


def _export_track(root: ET.Element, track_id: int, boxes: list[AnnotatedBox],
                  attrs: TrackAttributes | None, n_frames: int, tolerance: float) -> None:
    label = _LABEL_BY_CLASS[boxes[0].cls]
    track = ET.SubElement(root, "track", {"id": str(track_id), "label": label, "source": "auto"})
    attrs = (attrs or TrackAttributes()) if label in _PEOPLE_LABELS else None
    for run in _runs(boxes):
        for i in _keyframe_indices(run, tolerance):
            _box_element(track, run[i], outside=False, attrs=attrs)
        last = run[-1]
        if last.frame < n_frames:
            _box_element(track, last.model_copy(update={"frame": last.frame + 1}), outside=True, attrs=attrs)


def _export_court(root: ET.Element, keypoints: dict[int, dict[str, tuple[float, float]]]) -> None:
    track = ET.SubElement(root, "track", {"id": str(10**6), "label": COURT_LABEL, "source": "manual"})
    for frame in sorted(keypoints):
        skeleton = ET.SubElement(track, "skeleton", {
            "frame": str(frame - 1), "keyframe": "1", "outside": "0", "z_order": "0"})
        for lm in COURT_LANDMARKS:
            point = keypoints[frame].get(lm.id)
            ET.SubElement(skeleton, "points", {
                "label": NODE_NAMES[lm.id], "keyframe": "1", "outside": "0" if point else "1", "occluded": "0",
                "points": f"{point[0]!r},{point[1]!r}" if point else "0,0"})


def annotation_to_cvat_xml(annotation: ClipAnnotation, *, n_frames: int, width: int, height: int,
                           keyframe_tolerance_px: float = 0.0) -> str:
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
        _export_track(root, track_id, boxes, annotation.tracks.get(track_id), n_frames, keyframe_tolerance_px)
    if annotation.keypoints:
        _export_court(root, annotation.keypoints)
    return ET.tostring(root, encoding="unicode")


# --------------------------------------------------------------------------- import


def _coords(el: ET.Element) -> tuple[float, float, float, float]:
    return tuple(float(el.get(k, "0")) for k in ("xtl", "ytl", "xbr", "ybr"))  # type: ignore[return-value]


def _interpolated(
    boxes: list[ET.Element], n_frames: int, track_id: int
) -> Iterator[tuple[int, tuple[float, ...], bool]]:
    """(0-based frame, xyxy, occluded) for every frame where the track is inside.

    A keyframe past the clip's last frame is an error, never a silent cut: the export belongs to
    a longer video (or another clip) and its boxes would be dropped. That includes a closing
    (`outside`) keyframe, which may only sit right after the last frame.
    """
    keys = sorted(boxes, key=lambda b: int(b.get("frame", "0")))
    for cur, nxt in zip(keys, [*keys[1:], None], strict=True):
        closing = cur.get("outside") == "1"
        start = int(cur.get("frame", "0"))
        if start > n_frames - (0 if closing else 1):
            raise ValueError(f"track {track_id}: keyframe at CVAT frame {start} but the clip has "
                             f"{n_frames} frames (is the export from another clip?)")
        if closing:
            continue
        a = _coords(cur)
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
            landmark = landmark_of(point.get("label", ""))
            if not is_key or point.get("outside") == "1" or landmark is None:
                continue
            u, v = (float(c) for c in point.get("points", "0,0").split(";")[0].split(","))
            keypoints.setdefault(frame, {})[landmark] = (u, v)
    return keypoints


def export_mismatches(xml: str, *, clip_id: str, n_frames: int, width: int, height: int) -> list[str]:
    """Why a CVAT export does not belong to the clip (empty = it fits), as readable sentences.

    Only what the file declares is checked: the task name, its frame count and the frame size. The
    XML written by `annotation_to_cvat_xml` carries no name, and a bare file may carry no meta.
    """
    task = ET.fromstring(xml).find("meta/task")
    if task is None:
        return []
    problems: list[str] = []
    name = (task.findtext("name") or "").strip()
    if name and name != clip_id:
        problems.append(f"es de la tarea «{name}», no de «{clip_id}»")
    size = (task.findtext("size") or "").strip()
    if size.isdigit() and int(size) != n_frames:
        problems.append(f"tiene {size} fotogramas y el clip {n_frames}")
    w = (task.findtext("original_size/width") or "").strip()
    h = (task.findtext("original_size/height") or "").strip()
    if w.isdigit() and h.isdigit() and (int(w), int(h)) != (width, height):
        problems.append(f"es de {w}x{h} píxeles y el clip de {width}x{height}")
    return problems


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
        for f, (x1, y1, x2, y2), occluded in _interpolated(list(track.iter("box")), n_frames, track_id):
            boxes.append(AnnotatedBox(frame=f + 1, track_id=track_id, x=x1, y=y1, w=x2 - x1,
                                      h=y2 - y1, cls=_CLASS_BY_LABEL[label],
                                      visibility=0.0 if occluded else 1.0))
        attrs = _track_attributes(track)
        if attrs is not None:
            tracks[track_id] = attrs
    return ClipAnnotation(clip_id=clip_id, boxes=boxes, tracks=tracks, keypoints=keypoints)
