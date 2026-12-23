"""scripts/predict_calibration.py: the propagation baseline of #20 written as bench predictions."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from playreveal.camera.model import project
from playreveal.camera.video import keyframe_numbers
from playreveal.config import CameraConfig, CourtTrackingConfig, Phase1Config
from playreveal.court.landmarks import COURT_LANDMARKS
from playreveal.evaluation.annotations import ClipAnnotation, save_annotation
from playreveal.evaluation.bench import (
    BenchManifest,
    ClipKind,
    load_manifest,
    register_clip,
    save_manifest,
)
from playreveal.evaluation.calibration_bench import grey_frames
from playreveal.evaluation.metrics import reprojection_scores
from playreveal.evaluation.predictions import load_prediction
from tests.unit.camera_scene import line_labels, panning_camera, pictures_of
from tests.unit.test_camera_video import FakeLines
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


def test_the_speed_counts_the_frames_read_not_those_of_the_manifest_regression(tmp_path: Path) -> None:
    """A video cut short was reported as processed at the speed of the whole clip."""
    bench, manifest = _setup(tmp_path)
    clip = load_manifest(manifest).clips[0]
    save_manifest(BenchManifest(clips=[clip.model_copy(update={"frames": 3 * _N})]), manifest)
    assert _load_script().main(_args(bench, manifest, tmp_path / "out")) == 0
    run = load_prediction(tmp_path / "out" / "c1", clip_id="c1", n_frames=3 * _N).run
    assert run is not None and run.processed_fps * run.wall_s == pytest.approx(_N)


def test_frames_are_analysed_at_the_configured_width_and_the_scale_is_reported(tmp_path: Path) -> None:
    bench, manifest = _setup(tmp_path)
    clip = load_manifest(manifest).clips[0]
    grays, scale = grey_frames(bench / "clips" / clip.file, clip, CourtTrackingConfig(analysis_width=320))
    assert scale == 0.5 and len(grays) == _N and grays[0].shape == (_H // 2, _W // 2)


class TestAuto:
    """--auto (#187): one camera for the whole clip, found with the line model; every annotated frame is scored."""

    _PLAY = panning_camera(200).take(range(100))  # four seconds from one basket to the other
    _ANNOTATED = (10, 48, 91)

    def _bench(self, tmp_path: Path) -> tuple[Path, Path]:
        """The video of the play, with the landmarks in view of some frames."""
        video = tmp_path / "bench" / "clips" / "c1.mp4"
        video.parent.mkdir(parents=True)
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (640, 360))
        for grey in pictures_of(self._PLAY, 1):
            writer.write(cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR))
        writer.release()
        clip = register_clip(video, clips_dir=video.parent, clip_id="c1", game_id="g",
                             kind=ClipKind.BROADCAST, source="s", rights="r")
        save_manifest(BenchManifest(clips=[clip]), tmp_path / "manifest.json")
        save_annotation(ClipAnnotation(clip_id="c1", keypoints=self._keypoints()),
                        tmp_path / "bench" / "annotations" / "c1", manual=True)
        return tmp_path / "bench", tmp_path / "manifest.json"

    def _keypoints(self) -> dict[int, dict[str, tuple[float, float]]]:
        points = np.array([[lm.x_m, lm.y_m, 0.0] for lm in COURT_LANDMARKS])
        pixels, _ = project(self._PLAY.take([f - 1 for f in self._ANNOTATED]), points)
        return {f: {lm.id: (float(u), float(v)) for lm, (u, v) in zip(COURT_LANDMARKS, px, strict=True)
                    if 0 <= u < 640 and 0 <= v < 360} for f, px in zip(self._ANNOTATED, pixels, strict=True)}

    def _script(self, monkeypatch: pytest.MonkeyPatch, *, lines: bool):
        """The script with the line model replaced: it sees the lines of each keyframe, or none at all."""
        script = _load_script()
        cfg = Phase1Config(camera=CameraConfig(keyframe_every_s=0.32, search_cameras=10_000))
        labels = line_labels(self._PLAY.take(keyframe_numbers(100, 25.0, cfg.camera)))
        monkeypatch.setattr(script, "get_config", lambda: cfg)
        monkeypatch.setattr(script, "CourtLineModel", lambda *args: FakeLines(labels if lines else [0 * x for x in labels]))
        return script

    def test_it_calibrates_without_manual_points(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        bench, manifest = self._bench(tmp_path)
        assert self._script(monkeypatch, lines=True).main(_args(bench, manifest, tmp_path / "out", "--auto")) == 0
        prediction = load_prediction(tmp_path / "out" / "c1", clip_id="c1", n_frames=100)
        scores = reprojection_scores(self._keypoints(), {f: np.asarray(m) for f, m in prediction.homographies.items()})
        assert scores is not None and scores.frames_evaluated == 3 and scores.mean_m is not None and scores.mean_m < 0.15

    def test_a_clip_whose_court_is_not_found_says_so_and_covers_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        bench, manifest = self._bench(tmp_path)
        assert self._script(monkeypatch, lines=False).main(_args(bench, manifest, tmp_path / "out", "--auto")) == 0
        assert load_prediction(tmp_path / "out" / "c1", clip_id="c1", n_frames=100).homographies == {}
        out = capsys.readouterr().out
        assert "sin pista: no se ve ninguna línea" in out and "sin cubrir [10, 48, 91]" in out
