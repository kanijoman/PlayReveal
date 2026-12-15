"""Tests for scripts/profile_pipeline.py (the measurement itself is faked: it needs the model and a GPU)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from playreveal.evaluation.bench import BenchClip
from playreveal.evaluation.profiling import ClipProfile, ProfileRun, PythonShare
from tests.test_annotation_scripts import _load, _manifest


def _fake_measure(seen: list[list[str]]):
    def measure(clips: list[BenchClip], args: argparse.Namespace) -> ProfileRun:
        seen.append([c.id for c in clips])
        profiles = [ClipProfile(c.id, c.frames, c.fps, wall_s=c.frames / 60,  # twice real time
                                stages={"decodificación": 0.5, "detección (modelo)": 2.0}) for c in clips]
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


def test_an_unknown_clip_is_rejected_before_measuring(tmp_path: Path) -> None:
    script, seen = _load("profile_pipeline"), []
    with pytest.raises((KeyError, ValueError)):
        script.main(["--manifest", str(_manifest(tmp_path)), "--clips", "nope"], measure=_fake_measure(seen))
    assert seen == []
