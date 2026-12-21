"""Tests for `scripts/cvat_bench.py court-propagate`: the draft a person corrects in CVAT (#160)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from playreveal.evaluation.annotations import ClipAnnotation, Segment, save_annotation
from playreveal.evaluation.bench import BenchManifest, ClipKind, register_clip, save_manifest
from tests.cvat_fakes import FakeClient
from tests.test_annotation_scripts import _load
from tests.test_cvat_court_draft_script import _IDS, _CourtTask, _track
from tests.unit.test_court_propagation import _H, _W, _canvas, _frame
from tests.unit.test_evaluation_calibration_bench import _seen

_N = 8


def _setup(tmp_path: Path, *, anchors: bool = True, segments: bool = False) -> tuple[Path, Path]:
    video = tmp_path / "bench" / "clips" / "c1.mp4"
    video.parent.mkdir(parents=True)
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (_W, _H))
    canvas = _canvas(1)
    for t in range(_N):
        writer.write(cv2.cvtColor(_frame(canvas, t, players=2), cv2.COLOR_GRAY2BGR))
    writer.release()
    clip = register_clip(video, clips_dir=video.parent, clip_id="c1", game_id="g",
                         kind=ClipKind.BROADCAST, source="s", rights="r")
    manifest = tmp_path / "manifest.json"
    save_manifest(BenchManifest(clips=[clip]), manifest)
    if anchors:
        folder = tmp_path / "bench" / "court-anchors"
        folder.mkdir()
        (folder / "c1.json").write_text(json.dumps({"1": _seen(0)}), encoding="utf-8")
    if segments:
        segs = [Segment(start=1, end=4, kind="live"), Segment(start=5, end=_N, kind="replay")]
        save_annotation(ClipAnnotation(clip_id="c1", segments=segs), tmp_path / "bench" / "annotations" / "c1",
                        manual=True)
    return tmp_path / "bench", manifest


def _run(tmp_path: Path, bench: Path, manifest: Path, task: _CourtTask, *extra: str) -> int:
    client = FakeClient()
    client.tasks.items = [task]
    return _load("cvat_bench").main(
        ["--bench-dir", str(bench), "--manifest", str(manifest), "court-propagate", "c1", *extra],
        client_factory=lambda: client)


def _nodes(task: _CourtTask) -> dict[str, dict[int, tuple[float, float, bool]]]:
    (update,) = task.updates
    (track,) = update["tracks"]
    return {_IDS[e["label_id"]]: {s["frame"]: (*s["points"], s["outside"]) for s in e["shapes"]}
            for e in track["elements"]}


def test_the_draft_puts_every_visible_landmark_at_its_place_in_each_requested_frame(tmp_path: Path) -> None:
    bench, manifest = _setup(tmp_path)
    task = _CourtTask([_track({"c_bl": (9.0, 9.0)})])
    assert _run(tmp_path, bench, manifest, task, "--frames", "1", "4", "8") == 0
    nodes = _nodes(task)
    for frame in (1, 4, 8):
        for name, (u, v) in _seen(frame - 1).items():
            if 5 <= u < _W - 5 and 5 <= v < _H - 5:
                got = nodes[name][frame - 1]
                assert np.hypot(got[0] - u, got[1] - v) < 3.0 and not got[2]


def test_dry_run_reports_and_changes_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bench, manifest = _setup(tmp_path)
    task = _CourtTask([_track({"c_bl": (9.0, 9.0)})])
    assert _run(tmp_path, bench, manifest, task, "--frames", "1", "4", "--dry-run") == 0
    assert task.updates == [] and "por proponer" in capsys.readouterr().out


@pytest.mark.parametrize("dry_run", [False, True])
def test_the_frames_whose_annotation_the_draft_replaces_are_named_regression(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], dry_run: bool
) -> None:
    """Symptom: five annotated frames of a clip vanished from CVAT and the only notice was 'the previous
    ones are replaced'. The frames that are lost (annotated, not asked for) are listed before the update."""
    bench, manifest = _setup(tmp_path)
    track = _track({"c_bl": (9.0, 9.0)}, frame=1)
    node_shapes = track["elements"][0]["shapes"]
    node_shapes.append({**node_shapes[0], "frame": 5})  # annotated at CVAT frames 1 and 5 (0-based)
    task = _CourtTask([track])
    assert _run(tmp_path, bench, manifest, task, "--frames", "1", "4", *(["--dry-run"] if dry_run else [])) == 0
    out = capsys.readouterr().out
    assert "AVISO" in out and "[2, 6]" in out  # frames numbered from 1


def test_nothing_is_announced_when_the_draft_keeps_every_annotated_frame(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bench, manifest = _setup(tmp_path)
    task = _CourtTask([_track({"c_bl": (9.0, 9.0)}, frame=1)])
    assert _run(tmp_path, bench, manifest, task, "--frames", "2", "4") == 0
    assert "AVISO" not in capsys.readouterr().out


def test_the_court_is_closed_where_the_clip_leaves_the_live_play(tmp_path: Path) -> None:
    bench, manifest = _setup(tmp_path, segments=True)
    task = _CourtTask([_track({"c_bl": (9.0, 9.0)})])
    assert _run(tmp_path, bench, manifest, task, "--frames", "1", "4") == 0
    nodes = _nodes(task)
    name = next(n for n in _seen(0) if n in _seen(3))  # a node on the image at both keyframes
    assert nodes[name][4][2] is True and nodes[name][3][2] is False  # closed at frame 5 (0-based 4)


def test_frames_inside_a_replay_are_refused_instead_of_drafted_open_again_regression(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Review of #162: a keyframe inside a replay reopened the nodes the closing had just hidden."""
    bench, manifest = _setup(tmp_path, segments=True)
    task = _CourtTask([_track({"c_bl": (9.0, 9.0)})])
    assert _run(tmp_path, bench, manifest, task, "--frames", "1", "6") == 1
    assert "[6]" in capsys.readouterr().out and task.updates == []


def test_segments_without_the_boxes_of_the_clip_still_close_the_court(tmp_path: Path) -> None:
    bench, manifest = _setup(tmp_path, segments=True)
    (bench / "annotations" / "c1" / "tracks.txt").unlink()
    task = _CourtTask([_track({"c_bl": (9.0, 9.0)})])
    assert _run(tmp_path, bench, manifest, task, "--frames", "1", "4") == 0
    name = next(n for n in _seen(0) if n in _seen(3))
    assert _nodes(task)[name][4][2] is True


def test_segments_that_cannot_be_read_stop_the_command_instead_of_dropping_the_closings_regression(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Review of #162: an unreadable segments.json became 'no closings' and CVAT was updated anyway."""
    bench, manifest = _setup(tmp_path, segments=True)
    (bench / "annotations" / "c1" / "segments.json").write_text(
        '[{"start": 1, "end": 5, "kind": "live"}, {"start": 4, "end": 8, "kind": "replay"}]', encoding="utf-8")
    task = _CourtTask([_track({"c_bl": (9.0, 9.0)})])
    assert _run(tmp_path, bench, manifest, task, "--frames", "1") == 1
    assert "segments" in capsys.readouterr().out and task.updates == []


def test_a_frame_the_chain_does_not_reach_is_reported_and_not_drafted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bench, manifest = _setup(tmp_path)
    task = _CourtTask([_track({"c_bl": (9.0, 9.0)})])
    assert _run(tmp_path, bench, manifest, task, "--frames", "1", "99") == 1
    assert "fotograma 99" in capsys.readouterr().out and task.updates == []


@pytest.mark.parametrize(
    ("what", "message"),
    [("no anchors file", "court-anchors"), ("no court skeleton", "0 esqueletos court"),
     ("no task", "ninguna tarea"), ("anchors that do not pin the court", "pin down")],
)
def test_it_fails_with_its_reason_and_touches_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], what: str, message: str
) -> None:
    bench, manifest = _setup(tmp_path, anchors=what != "no anchors file")
    if what == "anchors that do not pin the court":
        three = dict(list(_seen(0).items())[:3])
        (bench / "court-anchors" / "c1.json").write_text(json.dumps({"1": three}), encoding="utf-8")
    task = _CourtTask([] if what == "no court skeleton" else [_track({"c_bl": (9.0, 9.0)})],
                      name="other" if what == "no task" else "c1")
    assert _run(tmp_path, bench, manifest, task, "--frames", "1") == 1
    assert message in capsys.readouterr().out and task.updates == []


def test_the_frames_to_draft_are_required(tmp_path: Path) -> None:
    bench, manifest = _setup(tmp_path)
    with pytest.raises(SystemExit) as exit_info:
        _run(tmp_path, bench, manifest, _CourtTask([_track({"c_bl": (9.0, 9.0)})]))
    assert exit_info.value.code == 2
