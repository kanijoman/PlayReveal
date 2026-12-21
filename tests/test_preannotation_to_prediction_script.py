"""scripts/preannotation_to_prediction.py: the raw SAM 3 output scored as a candidate (arm C of #16)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from playreveal.evaluation.annotations import (
    AnnotatedBox,
    ClipAnnotation,
    TrackClass,
    save_annotation,
)
from playreveal.evaluation.bench import BenchManifest, ClipKind, register_clip, save_manifest
from playreveal.evaluation.predictions import load_prediction

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "preannotation_to_prediction.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("preannotation_to_prediction_script", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["preannotation_to_prediction_script"] = module
    spec.loader.exec_module(module)
    return module


def _setup(tmp_path: Path) -> tuple[Path, Path]:
    import cv2
    import numpy as np

    video = tmp_path / "bench" / "clips" / "c1.mp4"
    video.parent.mkdir(parents=True)
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (320, 180))
    for _ in range(6):
        writer.write(np.zeros((180, 320, 3), dtype=np.uint8))
    writer.release()
    clip = register_clip(video, clips_dir=video.parent, clip_id="c1", game_id="g",
                         kind=ClipKind.BROADCAST, source="s", rights="r")
    manifest = tmp_path / "manifest.json"
    save_manifest(BenchManifest(clips=[clip]), manifest)
    boxes = [AnnotatedBox(frame=f, track_id=1, x=10, y=20, w=30, h=60, cls=TrackClass.PLAYER) for f in (1, 2, 3)]
    save_annotation(ClipAnnotation(clip_id="c1", boxes=boxes), tmp_path / "pre" / "c1", manual=False)
    return tmp_path / "bench", manifest


def test_the_sam_boxes_become_a_prediction_with_its_run_time(tmp_path: Path) -> None:
    script = _load_script()
    bench_dir, manifest = _setup(tmp_path)
    out = tmp_path / "out"
    code = script.main(["--bench-dir", str(bench_dir), "--manifest", str(manifest), "--source",
                        str(tmp_path / "pre"), "--out", str(out), "--wall-s", "c1=12"])
    assert code == 0
    prediction = load_prediction(out / "c1", clip_id="c1", n_frames=6)
    assert len(prediction.boxes) == 3
    assert prediction.run is not None and prediction.run.wall_s == 12 and prediction.run.processed_fps == 0.5


def test_a_clip_without_preannotation_is_reported_and_the_rest_go_on(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = _load_script()
    bench_dir, manifest = _setup(tmp_path)
    code = script.main(["--bench-dir", str(bench_dir), "--manifest", str(manifest), "--source",
                        str(tmp_path / "nowhere"), "--out", str(tmp_path / "out")])
    assert code == 1 and "FALLO c1" in capsys.readouterr().out
