"""Tests for scripts/predict_pipeline.py (current pipeline → bench predictions)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from playreveal.config import Phase1Config
from playreveal.evaluation.bench import (
    BenchManifest,
    ClipKind,
    register_clip,
    save_manifest,
)
from playreveal.evaluation.predictions import load_prediction
from tests.conftest import fake_yolo

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "predict_pipeline.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("predict_pipeline_script", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["predict_pipeline_script"] = module
    spec.loader.exec_module(module)
    return module


def _bench(tmp_path: Path) -> tuple[Path, Path]:
    import cv2

    bench_dir = tmp_path / "bench"
    video = bench_dir / "clips" / "c1.mp4"
    video.parent.mkdir(parents=True)
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (320, 180))
    for _ in range(8):
        writer.write(np.zeros((180, 320, 3), dtype=np.uint8))
    writer.release()
    clip = register_clip(video, clips_dir=bench_dir / "clips", clip_id="c1", game_id="g",
                         kind=ClipKind.BROADCAST, source="s", rights="r")
    manifest = tmp_path / "manifest.json"
    save_manifest(BenchManifest(clips=[clip]), manifest)
    return bench_dir, manifest


def test_writes_one_prediction_per_clip(tmp_path: Path, weights_file: Path) -> None:
    script = _load_script()
    bench_dir, manifest = _bench(tmp_path)
    out = tmp_path / "preds"

    with patch("ultralytics.YOLO", return_value=fake_yolo()):
        code = script.main(["--bench-dir", str(bench_dir), "--manifest", str(manifest),
                            "--out", str(out), "--model", str(weights_file), "--device", "cpu"])

    assert code == 0
    prediction = load_prediction(out / "c1", clip_id="c1")
    assert prediction.boxes == []
    assert prediction.run is not None and prediction.run.processed_fps > 0


def test_failed_clip_is_reported(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = _load_script()
    bench_dir, manifest = _bench(tmp_path)

    with patch("ultralytics.YOLO", side_effect=FileNotFoundError("absent.pt")):
        code = script.main(["--bench-dir", str(bench_dir), "--manifest", str(manifest),
                            "--out", str(tmp_path / "preds"), "--model", "absent.pt",
                            "--device", "cpu"])

    assert code == 1
    assert "c1" in capsys.readouterr().out
    assert not (tmp_path / "preds" / "c1").exists()


def test_reports_progress_per_clip(
    tmp_path: Path, weights_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Long runs show progress (clip id and percentage) on stderr, not only a final line."""
    script = _load_script()
    bench_dir, manifest = _bench(tmp_path)

    with patch("ultralytics.YOLO", return_value=fake_yolo()):
        script.main(["--bench-dir", str(bench_dir), "--manifest", str(manifest),
                     "--out", str(tmp_path / "preds"), "--model", str(weights_file), "--device", "cpu"])

    err = capsys.readouterr().err
    assert "c1" in err and "100%" in err


def test_the_clips_run_with_the_detector_asked_for_regression(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """#16: the comparison runs the same pipeline with another detector family. Symptom (review of #198): a hosted
    model in the environment won over it."""
    import supervision as sv

    monkeypatch.setattr("playreveal.config._default_config", Phase1Config(roboflow_model_id="proj/1"))
    script = _load_script()
    bench_dir, manifest = _bench(tmp_path)
    out = tmp_path / "preds"
    model = MagicMock()
    seen = sv.Detections(xyxy=np.array([[10.0, 20.0, 60.0, 120.0]]), confidence=np.array([0.9]), class_id=np.array([1]))
    model.predict.side_effect = lambda pictures, **_: [seen for _ in pictures]
    fake_rfdetr = MagicMock(RFDETRNano=MagicMock(return_value=model))
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "rf-detr-nano.pth").write_bytes(b"w")

    with patch.dict(sys.modules, {"rfdetr": fake_rfdetr}):
        code = script.main(["--bench-dir", str(bench_dir), "--manifest", str(manifest), "--out", str(out),
                            "--device", "cpu", "--backend", "rfdetr", "--rfdetr-size", "nano",
                            "--rfdetr-weights-dir", str(weights)])

    assert code == 0
    fake_rfdetr.RFDETRNano.assert_called_once()
    assert sum(len(call.args[0]) for call in model.predict.call_args_list) == 8  # every frame of the clip


def test_yolo_weights_with_another_detector_are_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """#158: they would be ignored, and the figures published as theirs."""
    bench_dir, manifest = _bench(tmp_path)
    with pytest.raises(SystemExit):
        _load_script().main(["--bench-dir", str(bench_dir), "--manifest", str(manifest), "--out", str(tmp_path / "preds"),
                             "--model", "mine.pt", "--backend", "rfdetr"])
    assert "--model" in capsys.readouterr().err


def test_clips_option_runs_only_the_named_clips(tmp_path: Path, weights_file: Path) -> None:
    script = _load_script()
    bench_dir, manifest = _bench(tmp_path)
    out = tmp_path / "preds"
    with patch("ultralytics.YOLO", return_value=fake_yolo()):
        code = script.main(["--bench-dir", str(bench_dir), "--manifest", str(manifest), "--out", str(out),
                            "--model", str(weights_file), "--device", "cpu", "--clips", "absent"])
    assert code == 0 and not (out / "c1").exists()


def test_each_match_is_judged_with_what_the_others_teach(tmp_path: Path, weights_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """#22: with a file of looks for each one, that does not know it."""
    script, used = _load_script(), []
    bench_dir, manifest = _bench(tmp_path)

    class Pipeline:
        def __init__(self, cfg: Phase1Config) -> None:
            used.append(cfg.looks.learnt)

        def run(self, *_: object, **__: object) -> MagicMock:
            return MagicMock(success=False, errors=["stop here"])

    monkeypatch.setattr(script, "Phase1Pipeline", Pipeline)
    script.main(["--bench-dir", str(bench_dir), "--manifest", str(manifest), "--out", str(tmp_path / "preds"),
                 "--model", str(weights_file), "--device", "cpu", "--looks", str(tmp_path / "each")])
    assert used == [tmp_path / "each" / "g.npz"]
