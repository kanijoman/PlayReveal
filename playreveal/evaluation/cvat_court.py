"""Court skeleton draft applied to a CVAT track (plain dicts, as `Track.to_dict()` returns them).

For every keyframe where the annotator placed at least 4 nodes, the missing nodes are added
at their projected position (see `court_draft`), and nodes shown earlier that now project outside
the image are closed with an `outside` shape. Nodes already placed are never moved; a node
the annotator left `outside` is filled when it projects inside the image.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from playreveal.court.homography import InsufficientControlPointsError
from playreveal.evaluation.court_draft import MIN_PLACED_POINTS, complete_court_points


@dataclass(frozen=True)
class FrameDraft:
    frame: int  # CVAT frame (0-based, as in the exported XML)
    placed: int
    added: int
    skipped: str | None = None
    hidden: int = 0  # nodes shown before that fall outside the image here and were closed with `outside`


def _shape_at(element: dict[str, Any], frame: int) -> dict[str, Any] | None:
    return next((s for s in element["shapes"] if s["frame"] == frame), None)


def _new_shape(frame: int, point: tuple[float, float]) -> dict[str, Any]:
    return {"type": "points", "frame": frame, "occluded": False, "outside": False, "z_order": 0,
            "rotation": 0.0, "points": [point[0], point[1]], "attributes": []}


def _put(element: dict[str, Any], frame: int, point: tuple[float, float]) -> None:
    shape = _shape_at(element, frame)
    if shape is None:
        element["shapes"] = sorted([*element["shapes"], _new_shape(frame, point)], key=lambda s: s["frame"])
        element["frame"] = min(element["frame"], frame)
    else:
        shape.update(outside=False, occluded=False, points=[point[0], point[1]])


def _close_if_visible(element: dict[str, Any], frame: int) -> bool:
    """Add an `outside` shape at *frame* when the node would otherwise still show from before."""
    earlier = [s for s in element["shapes"] if s["frame"] < frame]
    if _shape_at(element, frame) is not None or not earlier or max(earlier, key=lambda s: s["frame"])["outside"]:
        return False
    last = max(earlier, key=lambda s: s["frame"])
    element["shapes"] = sorted([*element["shapes"], {**_new_shape(frame, tuple(last["points"][:2])), "outside": True}],
                               key=lambda s: s["frame"])
    return True


def _placed_at(by_name: dict[str, dict[str, Any]], frame: int) -> dict[str, tuple[float, float]]:
    """Nodes with a visible shape in keyframe *frame*, as landmark id -> pixel."""
    placed = {}
    for name, element in by_name.items():
        shape = _shape_at(element, frame)
        if shape is not None and not shape["outside"]:
            placed[name] = (shape["points"][0], shape["points"][1])
    return placed


def draft_court_track(
    track: dict[str, Any], sublabels: Mapping[int, str], *, width: int, height: int
) -> tuple[dict[str, Any], list[FrameDraft]]:
    """A copy of *track* with the draft added, and one report line per keyframe examined.

    *sublabels* maps a node's label id to its landmark id. Keyframes with fewer than 4 placed
    nodes (or collinear ones) are left as they are and reported as skipped.
    """
    drafted = copy.deepcopy(track)
    by_name = {sublabels[e["label_id"]]: e for e in drafted["elements"] if e["label_id"] in sublabels}
    label_of = {name: label_id for label_id, name in sublabels.items()}
    report: list[FrameDraft] = []
    for frame in sorted({s["frame"] for e in by_name.values() for s in e["shapes"]}):
        placed = _placed_at(by_name, frame)
        try:
            if len(placed) < MIN_PLACED_POINTS:
                raise InsufficientControlPointsError(f"solo {len(placed)} nodos colocados (mínimo {MIN_PLACED_POINTS})")
            completed = complete_court_points(placed, width=width, height=height)
        except InsufficientControlPointsError as exc:
            report.append(FrameDraft(frame, len(placed), 0, str(exc)))
            continue
        for name, point in completed.items():
            if name not in by_name:
                by_name[name] = {"label_id": label_of[name], "frame": frame, "group": 0,
                                 "source": drafted["source"], "attributes": [], "shapes": []}
                drafted["elements"].append(by_name[name])
            _put(by_name[name], frame, point)
        hidden = sum(_close_if_visible(e, frame) for n, e in by_name.items() if n not in placed and n not in completed)
        report.append(FrameDraft(frame, len(placed), len(completed), hidden=hidden))
    return drafted, report


def _lay_keyframes(
    nodes: dict[str, dict[str, Any]],
    label_of: Mapping[str, int],
    source: str,
    drafts: Mapping[int, Mapping[str, tuple[float, float]]],
    close_at: Sequence[int],
) -> None:
    """Put the drafted nodes of every keyframe (frames from 1) and close the ones that are not there."""
    for frame in sorted({*drafts, *close_at}):
        placed = drafts.get(frame, {})
        for name, point in placed.items():
            if name not in nodes:
                nodes[name] = {"label_id": label_of[name], "frame": frame - 1, "group": 0,
                               "source": source, "attributes": [], "shapes": []}
            _put(nodes[name], frame - 1, point)
        for name, element in nodes.items():
            if name not in placed:
                _close_if_visible(element, frame - 1)


def propagated_court_track(
    track: dict[str, Any],
    sublabels: Mapping[int, str],
    drafts: Mapping[int, Mapping[str, tuple[float, float]]],
    *,
    close_at: Sequence[int] = (),
) -> dict[str, Any]:
    """A copy of *track* whose keyframes are the *drafts* (landmark id -> pixel per frame from 1).

    Replaces every shape the track held: the draft is the starting point of a new annotation, and
    what was there is kept in the bench files. Nodes a draft leaves out (outside the image) are
    closed with `outside`, and so is every node at the frames of *close_at* (a replay or a close-up
    that the court does not follow); a node keeps its element id when the task already had it.
    """
    if not drafts:
        return copy.deepcopy(track)
    unknown = sorted({name for points in drafts.values() for name in points} - set(sublabels.values()))
    if unknown:
        raise ValueError(f"the task defines no court node named {', '.join(unknown)}")
    result = copy.deepcopy(track)
    nodes = {sublabels[e["label_id"]]: e for e in result["elements"] if e["label_id"] in sublabels}
    for element in nodes.values():
        element["shapes"] = []
    _lay_keyframes(nodes, {name: label_id for label_id, name in sublabels.items()}, result["source"], drafts, close_at)
    result["elements"] = [e for e in nodes.values() if e["shapes"]]
    result["frame"] = min(drafts) - 1
    for shape in result["shapes"]:
        shape["frame"] = result["frame"]
    for element in result["elements"]:
        element["frame"] = element["shapes"][0]["frame"]
    return result
