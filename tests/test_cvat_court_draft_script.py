"""Tests for `scripts/cvat_bench.py court-draft` (fake CVAT client, tracks shaped as the API returns them)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from playreveal.court.landmarks import COURT_LANDMARKS
from playreveal.court.models import COURT_LENGTH_M, COURT_WIDTH_M
from playreveal.evaluation.annotations import AnnotatedBox, ClipAnnotation, TrackClass
from playreveal.evaluation.cvat import annotation_to_cvat_xml
from playreveal.evaluation.cvat_template import NODE_NAMES
from tests.cvat_fakes import FakeClient as _FakeClient
from tests.test_annotation_scripts import _load, _manifest

_IDS = {i + 100: lm.id for i, lm in enumerate(COURT_LANDMARKS)}  # node label id -> landmark id
_CORNERS = ("c_bl", "c_br", "c_tr", "c_tl")


def _truth() -> dict[str, tuple[float, float]]:
    """The 320x180 bench clip: every landmark through a broadcast-like perspective."""
    court = np.float32([[0, 0], [COURT_LENGTH_M, 0], [COURT_LENGTH_M, COURT_WIDTH_M], [0, COURT_WIDTH_M]])
    image = np.float32([[15, 170], [305, 170], [225, 50], [95, 50]])
    matrix = cv2.getPerspectiveTransform(court, image)
    points = np.float32([[[lm.x_m, lm.y_m]] for lm in COURT_LANDMARKS])
    projected = cv2.perspectiveTransform(points, matrix)[:, 0, :]
    return {lm.id: (float(u), float(v)) for lm, (u, v) in zip(COURT_LANDMARKS, projected, strict=True)}


def _track(placed: dict[str, tuple[float, float]], frame: int = 0) -> dict:
    shape = {"type": "points", "frame": frame, "occluded": False, "outside": False, "z_order": 0,
             "rotation": 0.0, "attributes": []}
    ids = {name: i for i, name in _IDS.items()}
    return {"id": 7, "frame": frame, "label_id": 1, "group": 0, "source": "manual", "attributes": [],
            "shapes": [{**shape, "type": "skeleton", "points": []}],
            "elements": [{"label_id": ids[n], "frame": frame, "group": 0, "source": "manual", "attributes": [],
                          "shapes": [{**shape, "points": list(uv)}]} for n, uv in placed.items()]}


class _CourtTask:
    def __init__(self, tracks: list[dict], name: str = "c1", *, readable: bool = False) -> None:
        self.id, self.name, self.tracks, self.updates, self.readable = 1, name, tracks, [], readable

    def get_labels(self) -> list[SimpleNamespace]:
        sub = [SimpleNamespace(id=i, name=NODE_NAMES[n] if self.readable else n) for i, n in _IDS.items()]
        return [SimpleNamespace(id=1, name="court", sublabels=sub), SimpleNamespace(id=2, name="player", sublabels=[])]

    def get_annotations(self) -> SimpleNamespace:
        return SimpleNamespace(tracks=[SimpleNamespace(label_id=t["label_id"], to_dict=lambda t=t: t)
                                       for t in self.tracks])

    def update_annotations(self, data: dict) -> None:
        self.updates.append(data)


def _run(tmp_path: Path, tasks: list[_CourtTask], *extra: str) -> int:
    client = _FakeClient()
    client.tasks.items = tasks
    return _load("cvat_bench").main(
        ["--bench-dir", str(tmp_path / "bench"), "--manifest", str(_manifest(tmp_path)), "court-draft", "c1", *extra],
        client_factory=lambda: client)


def test_court_draft_adds_the_missing_nodes_to_the_task(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    truth = _truth()
    task = _CourtTask([_track({k: truth[k] for k in _CORNERS})])
    assert _run(tmp_path, [task]) == 0
    (update,) = task.updates
    (track,) = update["tracks"]
    assert track["id"] == 7 and len(track["elements"]) == len(truth)
    assert "21" in capsys.readouterr().out  # 25 nodes - 4 placed


def test_court_draft_reads_a_task_whose_nodes_have_the_readable_names(tmp_path: Path) -> None:
    truth = _truth()
    task = _CourtTask([_track({k: truth[k] for k in _CORNERS})], readable=True)
    assert _run(tmp_path, [task]) == 0
    (update,) = task.updates
    assert len(update["tracks"][0]["elements"]) == len(truth)


def test_court_draft_dry_run_changes_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    truth = _truth()
    task = _CourtTask([_track({k: truth[k] for k in _CORNERS})])
    assert _run(tmp_path, [task], "--dry-run") == 0
    assert task.updates == [] and "21" in capsys.readouterr().out


def test_court_draft_with_every_node_already_placed_sends_nothing(tmp_path: Path) -> None:
    task = _CourtTask([_track(_truth())])
    assert _run(tmp_path, [task]) == 0 and task.updates == []


@pytest.mark.parametrize("tasks", [[], [_CourtTask([])]])
def test_court_draft_without_a_task_or_a_skeleton_fails_with_a_clear_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], tasks: list[_CourtTask]
) -> None:
    assert _run(tmp_path, tasks) == 1
    assert "c1" in capsys.readouterr().out


def test_import_warns_about_a_court_node_far_from_where_the_others_put_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    truth = _truth()
    nodes = {k: truth[k] for k in ("c_bl", "c_br", "c_tr", "c_tl", "m_bl", "m_br", "cc_b", "cc_t")}
    nodes["cc_t"] = (nodes["cc_t"][0] + 40, nodes["cc_t"][1])  # 40 px off on a 320 px wide frame
    annotation = ClipAnnotation(
        clip_id="c1", keypoints={4: nodes},
        boxes=[AnnotatedBox(frame=1, track_id=1, x=1, y=1, w=5, h=5, cls=TrackClass.BALL)])
    export = tmp_path / "export.xml"
    export.write_text(annotation_to_cvat_xml(annotation, n_frames=6, width=320, height=180), encoding="utf-8")

    code = _load("cvat_bench").main(["--bench-dir", str(tmp_path / "bench"), "--manifest", str(_manifest(tmp_path)),
                                     "import", "c1", str(export)])

    out = capsys.readouterr().out
    assert code == 0 and "AVISO c1: fotograma 4 (CVAT 3)" in out and "cc_t" in out
