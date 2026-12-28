"""Tests for scripts/profile_pipeline.py (the measurement itself is faked: it needs the model and a GPU)."""

from __future__ import annotations

import argparse
import cProfile
import pstats
from pathlib import Path

import pytest

from playreveal.config import Phase1Config
from playreveal.detection.detector import Detector
from playreveal.evaluation.bench import BenchClip
from playreveal.evaluation.profiling import (
    CALIBRATION_STAGE,
    MODEL_LOAD_STAGE,
    ClipProfile,
    ProfileRun,
    PythonShare,
)
from tests.test_annotation_scripts import _load, _manifest
from tests.unit.test_pipeline_watching import _pictures, _Video, _watched


def _fake_measure(seen: list[list[str]]):
    def measure(clips: list[BenchClip], args: argparse.Namespace) -> ProfileRun:
        seen.append([c.id for c in clips])
        profiles = [ClipProfile(c.id, c.frames, c.fps, wall_s=c.frames / 60,  # twice real time
                                stages={"decodificación": 0.5, "detección (modelo)": 2.0}, covered_s=2.0) for c in clips]
        return ProfileRun(clips=profiles, gpu_util=[50.0], vram_peak_alloc_mb=800.0, vram_peak_reserved_mb=1000.0,
                          python=None if args.sin_python else PythonShare(10.0, 1.0, [("a.py:1 f", 1.0)]),
                          environment={"GPU": "fake"})
    return measure


def test_the_report_is_written_for_every_clip_of_the_manifest(tmp_path: Path) -> None:
    script, seen, out = _load("profile_pipeline"), [], tmp_path / "perfilado.md"
    code = script.main(["--manifest", str(_manifest(tmp_path, ("c1", "c2"))), "--out", str(out)],
                       measure=_fake_measure(seen))
    report = out.read_text(encoding="utf-8")
    assert code == 0 and seen == [["c1", "c2"]]
    assert "detección (modelo)" in report and "Cumple" in report and "scripts/profile_pipeline.py" in report


def test_clips_can_be_chosen_and_the_python_pass_skipped(tmp_path: Path) -> None:
    script, seen, out = _load("profile_pipeline"), [], tmp_path / "perfilado.md"
    script.main(["--manifest", str(_manifest(tmp_path, ("c1", "c2"))), "--clips", "c2", "--sin-python",
                 "--out", str(out)], measure=_fake_measure(seen))
    assert seen == [["c2"]] and "no medida" in out.read_text(encoding="utf-8")


def test_the_stages_are_those_of_the_analysis_with_either_detector() -> None:
    """#189: they are looked up by name, so nothing else says when one is renamed."""
    targets = _load("profile_pipeline")._targets()
    assert all(callable(getattr(target.owner, target.attr)) for target in targets)
    stages = {target.stage for target in targets}
    assert {CALIBRATION_STAGE, MODEL_LOAD_STAGE, "cámara (seguirla)", "detección (modelo)", "pista (posiciones)",
            "espera a otra etapa"} <= stages
    assert [target.owner for target in targets if target.attr == "detect_batch"] == [Detector]  # all of them go through it


def test_the_share_of_python_is_that_of_all_the_work(tmp_path: Path) -> None:
    """#61: cProfile only sees the thread where it is turned on, and reading and detecting have threads of their own."""
    profile = cProfile.Profile()
    with _load("profile_pipeline")._in_a_row():
        profile.runcall(_watched, tmp_path, _Video(_pictures()[:16]))
    assert {"frames", "detect_batch", "watch"} <= {name for _, _, name in pstats.Stats(profile).stats}  # type: ignore[attr-defined]


def test_the_detector_asked_for_is_the_one_measured_regression(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Symptom (review of #198): with a hosted model in the environment that one ran, and its time was published
    as that of the detector asked for."""
    monkeypatch.setattr("playreveal.config._default_config", Phase1Config(roboflow_model_id="proj/1"))
    script, chosen = _load("profile_pipeline"), []

    def measure(clips: list[BenchClip], args: argparse.Namespace) -> ProfileRun:
        chosen.append(script._config(clips[0], args))
        return _fake_measure([])(clips, args)

    script.main(["--manifest", str(_manifest(tmp_path)), "--backend", "rfdetr", "--rfdetr-size", "nano",
                 "--out", str(tmp_path / "perfilado.md")], measure=measure)
    assert (chosen[0].roboflow_model_id, chosen[0].detector_backend, chosen[0].rfdetr_size) == (None, "rfdetr", "nano")


@pytest.mark.parametrize(("options", "chosen"), [
    ([], ("rfdetr", "models/basketball.pt")),
    (["--model", "mine.pt"], ("yolo", "mine.pt")),  # its weights only fit YOLO: naming them is choosing it
    (["--backend", "yolo"], ("yolo", "models/basketball.pt")),
])
def test_the_detector_is_that_of_the_product_unless_yolo_is_asked_for(
    options: list[str], chosen: tuple[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#158."""
    monkeypatch.setattr("playreveal.config._default_config", Phase1Config())
    script, used = _load("profile_pipeline"), []

    def measure(clips: list[BenchClip], args: argparse.Namespace) -> ProfileRun:
        used.append(script._config(clips[0], args))
        return _fake_measure([])(clips, args)

    script.main(["--manifest", str(_manifest(tmp_path)), "--out", str(tmp_path / "perfilado.md"), *options], measure=measure)
    assert (used[0].detector_backend, used[0].model_path.as_posix()) == chosen


def test_an_unknown_clip_is_rejected_before_measuring(tmp_path: Path) -> None:
    script, seen = _load("profile_pipeline"), []
    with pytest.raises((KeyError, ValueError)):
        script.main(["--manifest", str(_manifest(tmp_path)), "--clips", "nope"], measure=_fake_measure(seen))
    assert seen == []
