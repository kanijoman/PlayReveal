"""Tests for scripts/bench.py (register and verify bench clips)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "bench.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("bench_script", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["bench_script"] = module
    spec.loader.exec_module(module)
    return module


def _write_video(path: Path) -> None:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 48))
    for _ in range(6):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()


def test_add_then_verify(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bench = _load_script()
    bench_dir, manifest = tmp_path / "bench", tmp_path / "manifest.json"
    _write_video(bench_dir / "clips" / "Partido_á.mp4")
    common = ["--bench-dir", str(bench_dir), "--manifest", str(manifest)]

    assert bench.main([*common, "add", str(bench_dir / "clips" / "Partido_á.mp4"),
                       "--id", "g1-c1", "--game", "g1", "--kind", "broadcast",
                       "--source", "grabación", "--rights", "pendiente"]) == 0
    assert '"g1-c1"' in manifest.read_text(encoding="utf-8")
    assert bench.main([*common, "verify"]) == 0
    assert "1 clips" in capsys.readouterr().out


def test_verify_fails_on_missing_clip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bench = _load_script()
    bench_dir, manifest = tmp_path / "bench", tmp_path / "manifest.json"
    _write_video(bench_dir / "clips" / "c.mp4")
    common = ["--bench-dir", str(bench_dir), "--manifest", str(manifest)]
    bench.main([*common, "add", str(bench_dir / "clips" / "c.mp4"), "--id", "c", "--game", "g",
                "--kind", "single_camera", "--source", "s", "--rights", "r"])
    (bench_dir / "clips" / "c.mp4").unlink()

    assert bench.main([*common, "verify"]) == 1
    assert "missing" in capsys.readouterr().out
