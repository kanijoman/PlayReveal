"""Tests for scripts/evaluate.py and the prediction format it reads."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from playreveal.evaluation.annotations import (
    AnnotatedBox,
    ClipAnnotation,
    Segment,
    SegmentKind,
    TrackClass,
    save_annotation,
)
from playreveal.evaluation.bench import (
    BenchClip,
    BenchManifest,
    ClipKind,
    save_manifest,
)
from playreveal.evaluation.predictions import (
    ClipPrediction,
    RunStats,
    load_prediction,
    save_prediction,
)

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("evaluate_script", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["evaluate_script"] = module
    spec.loader.exec_module(module)
    return module


def _clip(clip_id: str, game_id: str) -> BenchClip:
    return BenchClip(
        id=clip_id, game_id=game_id, file=f"{clip_id}.mp4", sha256="0" * 64, fps=30.0,
        frames=10, width=1280, height=720, kind=ClipKind.BROADCAST, source="s", rights="r",
    )


def _boxes(track_id: int, cls: TrackClass = TrackClass.PLAYER) -> list[AnnotatedBox]:
    return [
        AnnotatedBox(frame=f, track_id=track_id, x=10 * f, y=100, w=40, h=90, cls=cls)
        for f in range(1, 11)
    ]


class TestPredictionFormat:
    def test_round_trip(self, tmp_path: Path) -> None:
        prediction = ClipPrediction(
            clip_id="c1",
            boxes=_boxes(3),
            homographies={1: np.eye(3).tolist()},
            teams={3: "A"},
            run=RunStats(wall_s=2.0, processed_fps=5.0, vram_peak_mb=812.0),
        )
        save_prediction(prediction, tmp_path)
        assert load_prediction(tmp_path, clip_id="c1") == prediction

    def test_empty_prediction_loads(self, tmp_path: Path) -> None:
        save_prediction(ClipPrediction(clip_id="c1"), tmp_path)
        loaded = load_prediction(tmp_path, clip_id="c1")
        assert loaded.boxes == [] and loaded.run is None


def test_report_groups_by_game_and_lists_skipped_clips(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    evaluate = _load_script()
    bench_dir, preds = tmp_path / "bench", tmp_path / "preds"
    manifest = tmp_path / "manifest.json"
    save_manifest(
        BenchManifest(clips=[_clip("g1-c1", "g1"), _clip("g2-c1", "g2"), _clip("g2-c2", "g2")]),
        manifest,
    )
    for clip_id in ("g1-c1", "g2-c1"):
        save_annotation(
            ClipAnnotation(clip_id=clip_id, boxes=_boxes(1) + _boxes(7, TrackClass.BALL)),
            bench_dir / "annotations" / clip_id,
        )
    save_prediction(
        ClipPrediction(clip_id="g1-c1", boxes=_boxes(4),
                       run=RunStats(wall_s=1.0, processed_fps=10.0)),
        preds / "g1-c1",
    )
    out = tmp_path / "report.md"

    code = evaluate.main([
        "--bench-dir", str(bench_dir), "--manifest", str(manifest),
        "--predictions", str(preds), "--label", "línea base", "--out", str(out),
    ])

    assert code == 0
    report = out.read_text(encoding="utf-8")
    assert "línea base" in report
    assert "## Partido g1" in report and "g1-c1" in report
    assert "1.000" in report  # perfect HOTA/IDF1 on g1-c1
    assert "g2-c1: sin predicciones" in report
    assert "g2-c2: sin anotar" in report
    assert "## Partido g2" not in report
    assert "3/3" in capsys.readouterr().err  # progress over the manifest's clips


def test_no_clip_evaluated_fails(tmp_path: Path) -> None:
    evaluate = _load_script()
    manifest = tmp_path / "manifest.json"
    save_manifest(BenchManifest(clips=[_clip("c", "g")]), manifest)
    code = evaluate.main([
        "--bench-dir", str(tmp_path / "bench"), "--manifest", str(manifest),
        "--predictions", str(tmp_path / "preds"), "--label", "x",
    ])
    assert code == 1


def test_a_clip_whose_segments_do_not_cover_it_is_listed_with_the_gap_and_the_others_still_score(
    tmp_path: Path,
) -> None:
    """#129: a partial segments.json is reported in «Sin evaluar», not a traceback that loses the whole report."""
    evaluate = _load_script()
    bench_dir, preds, manifest = tmp_path / "bench", tmp_path / "preds", tmp_path / "manifest.json"
    save_manifest(BenchManifest(clips=[_clip("g-ok", "g"), _clip("g-partial", "g")]), manifest)
    for clip_id, segments in (("g-ok", []), ("g-partial", [Segment(start=4, end=6, kind=SegmentKind.REPLAY)])):
        save_annotation(ClipAnnotation(clip_id=clip_id, boxes=_boxes(1), segments=segments),
                        bench_dir / "annotations" / clip_id)
        save_prediction(ClipPrediction(clip_id=clip_id, boxes=_boxes(4)), preds / clip_id)
    out = tmp_path / "report.md"
    code = evaluate.main(["--bench-dir", str(bench_dir), "--manifest", str(manifest),
                          "--predictions", str(preds), "--label", "x", "--out", str(out)])
    report = out.read_text(encoding="utf-8")
    assert code == 0 and "g-ok" in report
    assert "g-partial: anotación no válida" in report and "1-3, 7-10" in report


@pytest.mark.parametrize(("mot_lines", "reason"), [
    (["1,7,10,20,30,60,1,1,1", "1,7,200,20,30,60,1,1,1"], "track 7 has two boxes in frame 1"),
    (["999,7,10,20,30,60,1,1,1"], "frame 999"),
])
def test_invalid_predictions_are_listed_and_never_scored(tmp_path: Path, mot_lines: list[str], reason: str) -> None:
    """#130: one id on two people scored a perfect HOTA; a converter with a bug must fail, not shine."""
    evaluate = _load_script()
    bench_dir, preds, manifest = tmp_path / "bench", tmp_path / "preds", tmp_path / "manifest.json"
    save_manifest(BenchManifest(clips=[_clip("g-ok", "g"), _clip("g-bad", "g")]), manifest)
    for clip_id in ("g-ok", "g-bad"):
        save_annotation(ClipAnnotation(clip_id=clip_id, boxes=_boxes(1)), bench_dir / "annotations" / clip_id)
    save_prediction(ClipPrediction(clip_id="g-ok", boxes=_boxes(4)), preds / "g-ok")
    (preds / "g-bad").mkdir(parents=True)
    (preds / "g-bad" / "tracks.txt").write_text("\n".join(mot_lines) + "\n", encoding="utf-8")
    out = tmp_path / "report.md"
    code = evaluate.main(["--bench-dir", str(bench_dir), "--manifest", str(manifest),
                          "--predictions", str(preds), "--label", "x", "--out", str(out)])
    report = out.read_text(encoding="utf-8")
    assert code == 0 and "| g-ok |" in report and "| g-bad |" not in report
    assert "g-bad: predicciones no válidas" in report and reason in report


@pytest.mark.parametrize(("empty", "reason"), [
    ("annotation", "g-empty: anotación no válida"),
    ("prediction", "g-empty: predicciones no válidas"),
])
def test_a_clip_folder_without_tracks_is_listed_and_the_report_survives(
        tmp_path: Path, empty: str, reason: str) -> None:
    """Review of #142: the folder exists but tracks.txt does not; a FileNotFoundError aborted the whole run, and
    its message (with the folders of the machine) must not reach the report either."""
    evaluate = _load_script()
    bench_dir, preds, manifest = tmp_path / "bench", tmp_path / "preds", tmp_path / "manifest.json"
    save_manifest(BenchManifest(clips=[_clip("g-ok", "g"), _clip("g-empty", "g")]), manifest)
    for clip_id in ("g-ok", "g-empty"):
        if clip_id == "g-empty" and empty == "annotation":
            (bench_dir / "annotations" / clip_id).mkdir(parents=True)
        else:
            save_annotation(ClipAnnotation(clip_id=clip_id, boxes=_boxes(1)), bench_dir / "annotations" / clip_id)
        if clip_id == "g-empty" and empty == "prediction":
            (preds / clip_id).mkdir(parents=True)
        else:
            save_prediction(ClipPrediction(clip_id=clip_id, boxes=_boxes(4)), preds / clip_id)
    out = tmp_path / "report.md"
    code = evaluate.main(["--bench-dir", str(bench_dir), "--manifest", str(manifest),
                          "--predictions", str(preds), "--label", "x", "--out", str(out)])
    report = out.read_text(encoding="utf-8")
    assert code == 0 and "| g-ok |" in report and "| g-empty |" not in report
    assert reason in report and "tracks.txt" in report and str(tmp_path) not in report


def test_people_labelled_one_by_one_are_scored_also_in_a_clip_that_is_not_annotated(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest, people = tmp_path / "manifest.json", tmp_path / "people.json"
    save_manifest(BenchManifest(clips=[_clip("c1", "g1")]), manifest)
    people.write_text(json.dumps({"schema_version": 1, "clips": {"c1": [
        [1, 10, 100, 50, 190, "home"], [2, 20, 100, 60, 190, "away"], [3, 500, 100, 540, 190, "other"]]}}), encoding="utf-8")
    save_prediction(ClipPrediction(clip_id="c1", boxes=_boxes(3), teams={3: "A"}), tmp_path / "preds" / "c1")
    assert _load_script().main(["--bench-dir", str(tmp_path), "--manifest", str(manifest), "--people", str(people),
                                "--predictions", str(tmp_path / "preds"), "--label", "x"]) == 0
    out = capsys.readouterr().out
    assert "50 % (1/2)" in out and "100 % (1/1)" in out and "sin anotar" not in out
