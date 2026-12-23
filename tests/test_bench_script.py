"""Tests for scripts/bench.py (register and verify bench clips)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from playreveal.evaluation.annotations import ClipAnnotation, Segment, SegmentKind, save_annotation
from playreveal.evaluation.bench import file_sha256, load_manifest, save_manifest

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


def _write_video_with_still_stretch(path: Path) -> None:
    """20 frames of a white square moving over black (always inside the picture), frames 6-16 repeat frame 6."""
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 48))
    for frame in range(1, 21):
        x = 2 * (min(frame, 6) if frame <= 16 else frame)  # at most 40 + 12 < 64: never leaves the picture
        picture = np.zeros((48, 64, 3), dtype=np.uint8)
        picture[10:22, x:x + 12] = 255
        writer.write(picture)
    writer.release()


def _add_still_clip(bench, tmp_path: Path) -> list[str]:
    bench_dir, manifest = tmp_path / "bench", tmp_path / "manifest.json"
    _write_video_with_still_stretch(bench_dir / "clips" / "c1.mp4")
    common = ["--bench-dir", str(bench_dir), "--manifest", str(manifest)]
    assert bench.main([*common, "add", str(bench_dir / "clips" / "c1.mp4"), "--id", "c1", "--game", "g",
                       "--kind", "single_camera", "--source", "s", "--rights", "r"]) == 0
    return common


def test_add_warns_about_a_frozen_stretch_with_both_numberings(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """#126: a pause or a stuck stream is scored as live play unless segments.json marks it."""
    bench = _load_script()
    _add_still_clip(bench, tmp_path)
    out = capsys.readouterr().out
    assert "AVISO c1" in out and "6-16" in out and "5-15" in out  # the bench's numbering and CVAT's


def test_verify_warns_until_the_stretch_is_marked_as_not_live(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bench = _load_script()
    common = _add_still_clip(bench, tmp_path)
    capsys.readouterr()
    assert bench.main([*common, "verify"]) == 0  # an AVISO is not a problem: the exit code is unchanged
    assert "AVISO c1" in capsys.readouterr().out

    segments = [Segment(start=1, end=5, kind=SegmentKind.LIVE), Segment(start=6, end=16, kind=SegmentKind.OTHER),
                Segment(start=17, end=20, kind=SegmentKind.LIVE)]
    save_annotation(ClipAnnotation(clip_id="c1", segments=segments), tmp_path / "bench" / "annotations" / "c1")
    assert bench.main([*common, "verify"]) == 0
    assert "AVISO" not in capsys.readouterr().out


def test_verify_can_skip_the_scan_of_the_videos(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bench = _load_script()
    common = _add_still_clip(bench, tmp_path)
    capsys.readouterr()
    assert bench.main([*common, "verify", "--no-frozen"]) == 0
    assert "AVISO" not in capsys.readouterr().out


def _rewrite_the_clip(manifest_path: Path, **changes: object) -> None:
    manifest = load_manifest(manifest_path)
    clip = manifest.clips[0].model_copy(update=changes)
    save_manifest(manifest.model_copy(update={"clips": [clip]}), manifest_path)


def test_verify_says_when_a_video_cannot_be_scanned_instead_of_staying_silent(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Review of #142: a video OpenCV cannot open, with its checksum still right, looked like one with nothing
    frozen."""
    bench = _load_script()
    common = _add_still_clip(bench, tmp_path)
    clip_path = tmp_path / "bench" / "clips" / "c1.mp4"
    clip_path.write_bytes(b"not a video")
    _rewrite_the_clip(tmp_path / "manifest.json", sha256=file_sha256(clip_path))
    capsys.readouterr()

    assert bench.main([*common, "verify"]) == 0  # an AVISO never blocks
    out = capsys.readouterr().out
    assert "AVISO c1" in out and "no se pudo escanear" in out and "c1.mp4" in out
    assert str(tmp_path) not in out


def test_verify_says_when_the_scan_read_fewer_frames_than_the_manifest(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bench = _load_script()
    common = _add_still_clip(bench, tmp_path)  # a video of 20 frames
    _rewrite_the_clip(tmp_path / "manifest.json", frames=30)
    capsys.readouterr()

    assert bench.main([*common, "verify"]) == 0
    assert "20 de 30" in capsys.readouterr().out


class TestCourtFrames:
    """court-frames (#183): the pictures of the frames whose court is annotated in the web."""

    def test_the_listed_frames_are_extracted_once(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        bench = _load_script()
        common = _add_still_clip(bench, tmp_path)
        listed = tmp_path / "court-frames.json"
        listed.write_text('{"c1": [12, 3]}', encoding="utf-8")
        capsys.readouterr()

        assert bench.main([*common, "court-frames", "--court-frames", str(listed)]) == 0
        assert sorted(p.name for p in (tmp_path / "bench" / "court-frames" / "c1").iterdir()) == ["12.jpg", "3.jpg"]
        assert "c1: 2 fotogramas nuevos" in capsys.readouterr().out
        assert bench.main([*common, "court-frames", "--court-frames", str(listed)]) == 0
        assert "c1: 0 fotogramas nuevos" in capsys.readouterr().out

    def test_a_list_that_does_not_fit_the_manifest_fails_by_name(
            self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        bench = _load_script()
        common = _add_still_clip(bench, tmp_path)
        listed = tmp_path / "court-frames.json"
        listed.write_text('{"c1": [3, 99]}', encoding="utf-8")  # c1 has 20 frames
        capsys.readouterr()

        assert bench.main([*common, "court-frames", "--court-frames", str(listed)]) == 1
        out = capsys.readouterr().out
        assert "FALLO" in out and "c1" in out and "99" in out
        assert not (tmp_path / "bench" / "court-frames").exists()

    def test_a_missing_video_fails_and_the_other_clips_are_still_extracted(
            self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        bench = _load_script()
        common = _add_still_clip(bench, tmp_path)
        _write_video(tmp_path / "bench" / "clips" / "c2.mp4")  # 6 frames
        assert bench.main([*common, "add", str(tmp_path / "bench" / "clips" / "c2.mp4"), "--id", "c2", "--game", "g",
                           "--kind", "single_camera", "--source", "s", "--rights", "r"]) == 0
        (tmp_path / "bench" / "clips" / "c1.mp4").unlink()
        listed = tmp_path / "court-frames.json"
        listed.write_text('{"c1": [3], "c2": [4]}', encoding="utf-8")
        capsys.readouterr()

        assert bench.main([*common, "court-frames", "--court-frames", str(listed)]) == 1
        out = capsys.readouterr().out
        assert "FALLO c1: falta el vídeo c1.mp4" in out and "c2: 1 fotogramas nuevos" in out
        assert str(tmp_path) not in out

    def test_a_frame_the_video_does_not_reach_fails_by_number_regression(
            self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        """A video cut short extracted fewer pictures and the command still said everything went well."""
        bench = _load_script()
        common = _add_still_clip(bench, tmp_path)  # 20 frames
        _rewrite_the_clip(tmp_path / "manifest.json", frames=30)
        listed = tmp_path / "court-frames.json"
        listed.write_text('{"c1": [3, 25, 28]}', encoding="utf-8")
        capsys.readouterr()

        assert bench.main([*common, "court-frames", "--court-frames", str(listed)]) == 1
        assert "FALLO c1: el vídeo c1.mp4 no llega a los fotogramas 25, 28" in capsys.readouterr().out
        assert [p.name for p in (tmp_path / "bench" / "court-frames" / "c1").iterdir()] == ["3.jpg"]
