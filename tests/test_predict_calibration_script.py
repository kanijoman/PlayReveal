"""scripts/predict_calibration.py: the propagation baseline of #20 written as bench predictions."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from playreveal.config import CourtTrackingConfig
from playreveal.evaluation.annotations import ClipAnnotation, save_annotation
from playreveal.evaluation.bench import BenchManifest, ClipKind, register_clip, save_manifest
from playreveal.evaluation.calibration_bench import grey_frames
from playreveal.evaluation.metrics import reprojection_scores
from playreveal.evaluation.predictions import load_prediction
from tests.unit.test_court_propagation import _H, _W, _canvas, _frame
from tests.unit.test_evaluation_calibration_bench import _seen

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "predict_calibration.py"
_N = 8


def _load_script():
    spec = importlib.util.spec_from_file_location("predict_calibration_script", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["predict_calibration_script"] = module
    spec.loader.exec_module(module)
    return module


def _setup(tmp_path: Path, *, annotate: bool = True) -> tuple[Path, Path]:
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
    keypoints = {t + 1: _seen(t) for t in (0, 3, 6)} if annotate else {}
    annotation = ClipAnnotation(clip_id="c1", keypoints=keypoints)
    save_annotation(annotation, tmp_path / "bench" / "annotations" / "c1", manual=True)
    return tmp_path / "bench", manifest


def _args(bench: Path, manifest: Path, out: Path, *extra: str) -> list[str]:
    return ["--bench-dir", str(bench), "--manifest", str(manifest), "--out", str(out), *extra]


def test_the_anchor_court_is_carried_to_the_other_annotated_frames(tmp_path: Path) -> None:
    script = _load_script()
    bench, manifest = _setup(tmp_path)
    assert script.main(_args(bench, manifest, tmp_path / "out")) == 0
    prediction = load_prediction(tmp_path / "out" / "c1", clip_id="c1", n_frames=_N)
    keypoints = {t + 1: _seen(t) for t in (0, 3, 6)}
    homographies = {f: np.asarray(m) for f, m in prediction.homographies.items()}
    scores = reprojection_scores(keypoints, homographies)
    assert scores is not None and scores.frames_evaluated == 2 and scores.mean_m is not None and scores.mean_m < 0.15
    assert prediction.run is not None and prediction.run.processed_fps > 0


def test_a_clip_without_court_points_is_skipped_and_only_fails_when_asked_for(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = _load_script()
    bench, manifest = _setup(tmp_path, annotate=False)
    assert script.main(_args(bench, manifest, tmp_path / "out")) == 0
    assert "OMITIDO c1" in capsys.readouterr().out and not (tmp_path / "out" / "c1").exists()
    assert script.main(_args(bench, manifest, tmp_path / "out", "--clips", "c1")) == 1


def test_frames_are_analysed_at_the_configured_width_and_the_scale_is_reported(tmp_path: Path) -> None:
    bench, manifest = _setup(tmp_path)
    from playreveal.evaluation.bench import load_manifest

    clip = load_manifest(manifest).clips[0]
    grays, scale = grey_frames(bench / "clips" / clip.file, clip, CourtTrackingConfig(analysis_width=320))
    assert scale == 0.5 and len(grays) == _N and grays[0].shape == (_H // 2, _W // 2)


def test_auto_mode_calibrates_without_manual_points(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--auto (#175): the court models anchor each shot; every annotated frame is scored, none is an anchor."""
    from tests.unit.test_court_auto_anchor import _keypoints, _maps
    from tests.unit.test_court_propagation import _truth

    script = _load_script()
    bench, manifest = _setup(tmp_path)
    frames_seen: list[int] = []

    class FakeKeypoints:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def predict(self, bgr: np.ndarray) -> dict[str, tuple[float, float]]:
            frames_seen.append(len(frames_seen))
            return _keypoints(np.array([[1, 0, 0.7], [0, 1, 0], [0, 0, 1.0]]) @ _truth(len(frames_seen) - 1))

    class FakeLines:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def maps(self, bgr: np.ndarray):
            return _maps((1 + _N) // 2 - 1)  # the reference is the middle frame; frame k is camera step k - 1

    monkeypatch.setattr(script, "CourtKeypointModel", FakeKeypoints)
    monkeypatch.setattr(script, "CourtLineModel", FakeLines)
    monkeypatch.setattr(script, "sample_frames", lambda shots, step: set(range(1, _N + 1)))
    assert script.main(_args(bench, manifest, tmp_path / "out", "--auto")) == 0
    prediction = load_prediction(tmp_path / "out" / "c1", clip_id="c1", n_frames=_N)
    keypoints = {t + 1: _seen(t) for t in (0, 3, 6)}
    scores = reprojection_scores(keypoints, {f: np.asarray(m) for f, m in prediction.homographies.items()})
    assert scores is not None and scores.frames_evaluated == 3 and scores.mean_m is not None and scores.mean_m < 0.15


def test_draft_mode_writes_the_automatic_court_for_cvat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--draft-frames (#179): the automatic court of the chosen frames, as an annotation to upload to CVAT,
    on a clip with no annotation yet. The frame after each draft closes the skeleton, so CVAT shows no
    interpolated court on the frames left for annotating without a draft."""
    import json

    from playreveal.evaluation.annotations import load_annotation
    from tests.unit.test_court_auto_anchor import _keypoints, _maps
    from tests.unit.test_court_propagation import _truth

    script = _load_script()
    bench, manifest = _setup(tmp_path, annotate=False)
    calls: list[int] = []

    class FakeKeypoints:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def predict(self, bgr: np.ndarray) -> dict[str, tuple[float, float]]:
            calls.append(len(calls))
            return _keypoints(_truth(len(calls) - 1))

    class FakeLines:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def maps(self, bgr: np.ndarray):
            return _maps((1 + _N) // 2 - 1)

    monkeypatch.setattr(script, "CourtKeypointModel", FakeKeypoints)
    monkeypatch.setattr(script, "CourtLineModel", FakeLines)
    monkeypatch.setattr(script, "sample_frames", lambda shots, step: set(range(1, _N + 1)))
    frames = tmp_path / "frames.json"
    frames.write_text(json.dumps({"c1": [2, 5]}), encoding="utf-8")
    assert script.main(_args(bench, manifest, tmp_path / "drafts", "--draft-frames", str(frames))) == 0
    draft = load_annotation(tmp_path / "drafts" / "c1", clip_id="c1", n_frames=_N)
    assert draft.boxes == [] and set(draft.keypoints) == {2, 3, 5, 6}
    assert draft.keypoints[3] == {} and draft.keypoints[6] == {}
    for frame in (2, 5):
        truth = _seen(frame - 1)
        assert set(draft.keypoints[frame]) == set(truth)
        assert max(np.hypot(u - truth[k][0], v - truth[k][1]) for k, (u, v) in draft.keypoints[frame].items()) < 3.0
