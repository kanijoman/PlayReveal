"""Unit tests for the evaluation bench manifest (playreveal/evaluation/bench.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from playreveal.evaluation.bench import (
    BenchClip,
    BenchManifest,
    ClipKind,
    load_manifest,
    register_clip,
    save_manifest,
    verify_clip,
)

pytestmark = pytest.mark.unit


def _write_video(path: Path, n_frames: int = 12, fps: float = 30.0) -> Path:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for i in range(n_frames):
        writer.write(np.full((48, 64, 3), i * 10 % 255, dtype=np.uint8))
    writer.release()
    return path


def _clip(clip_id: str = "g1-c1", game_id: str = "g1") -> BenchClip:
    return BenchClip(
        id=clip_id,
        game_id=game_id,
        file=f"{clip_id}.mp4",
        sha256="0" * 64,
        fps=30.0,
        frames=12,
        width=64,
        height=48,
        kind=ClipKind.BROADCAST,
        source="test",
        rights="test",
    )


class TestManifest:
    def test_round_trip(self, tmp_path: Path) -> None:
        manifest = BenchManifest(clips=[_clip("g1-c1"), _clip("g2-c1", "g2")])
        path = tmp_path / "manifest.json"
        save_manifest(manifest, path)
        assert load_manifest(path) == manifest

    def test_duplicate_clip_ids_are_rejected(self) -> None:
        with pytest.raises(ValidationError, match="duplicate"):
            BenchManifest(clips=[_clip("a"), _clip("a")])

    def test_unknown_schema_version_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            BenchManifest.model_validate({"schema_version": 99, "clips": []})

    def test_clips_are_grouped_by_game(self) -> None:
        manifest = BenchManifest(clips=[_clip("a", "g1"), _clip("b", "g2"), _clip("c", "g1")])
        assert {g: [c.id for c in cs] for g, cs in manifest.by_game().items()} == {
            "g1": ["a", "c"],
            "g2": ["b"],
        }

    def test_get_unknown_clip_raises_key_error(self) -> None:
        with pytest.raises(KeyError, match="nope"):
            BenchManifest(clips=[_clip()]).get("nope")


class TestRegisterAndVerify:
    def test_register_reads_metadata_and_checksum(self, tmp_path: Path) -> None:
        video = _write_video(tmp_path / "clips" / "g1-c1.mp4")
        clip = register_clip(
            video, clips_dir=tmp_path / "clips", clip_id="g1-c1", game_id="g1",
            kind=ClipKind.SINGLE_CAMERA, source="grabación", rights="pendiente",
        )
        assert clip.file == "g1-c1.mp4"
        assert clip.fps == pytest.approx(30.0)
        assert clip.frames == 12
        assert (clip.width, clip.height) == (64, 48)
        assert len(clip.sha256) == 64
        assert verify_clip(clip, tmp_path / "clips") == []

    def test_register_rejects_video_outside_clips_dir(self, tmp_path: Path) -> None:
        video = _write_video(tmp_path / "elsewhere.mp4")
        with pytest.raises(ValueError, match="clips"):
            register_clip(
                video, clips_dir=tmp_path / "clips", clip_id="x", game_id="g",
                kind=ClipKind.BROADCAST, source="s", rights="r",
            )

    def test_verify_reports_missing_file(self, tmp_path: Path) -> None:
        problems = verify_clip(_clip(), tmp_path)
        assert len(problems) == 1 and "g1-c1.mp4" in problems[0]

    def test_verify_reports_checksum_mismatch(self, tmp_path: Path) -> None:
        _write_video(tmp_path / "g1-c1.mp4")
        problems = verify_clip(_clip(), tmp_path)
        assert len(problems) == 1 and "sha256" in problems[0]


class TestVerifyBench:
    def _bench(self, tmp_path: Path) -> tuple[BenchManifest, Path]:
        from playreveal.evaluation.bench import add_clip

        bench_dir = tmp_path / "bench"
        video = _write_video(bench_dir / "clips" / "g1-c1.mp4")
        clip = register_clip(
            video, clips_dir=bench_dir / "clips", clip_id="g1-c1", game_id="g1",
            kind=ClipKind.BROADCAST, source="s", rights="r",
        )
        return add_clip(BenchManifest(), clip), bench_dir

    def test_clean_bench_has_no_problems(self, tmp_path: Path) -> None:
        from playreveal.evaluation.bench import verify_bench

        manifest, bench_dir = self._bench(tmp_path)
        assert verify_bench(manifest, bench_dir) == []

    def test_invalid_annotation_is_reported(self, tmp_path: Path) -> None:
        from playreveal.evaluation.annotations import (
            AnnotatedEvent,
            ClipAnnotation,
            save_annotation,
        )
        from playreveal.evaluation.bench import verify_bench

        manifest, bench_dir = self._bench(tmp_path)
        late = ClipAnnotation(clip_id="g1-c1", events=[AnnotatedEvent(frame=99, kind="shot")])
        save_annotation(late, bench_dir / "annotations" / "g1-c1")
        problems = verify_bench(manifest, bench_dir)
        assert len(problems) == 1 and "g1-c1" in problems[0] and "99" in problems[0]

    def test_add_clip_rejects_an_existing_id_unless_replacing(self, tmp_path: Path) -> None:
        from playreveal.evaluation.bench import add_clip

        manifest, _ = self._bench(tmp_path)
        clip = manifest.clips[0]
        with pytest.raises(ValueError, match="g1-c1"):
            add_clip(manifest, clip)
        replaced = add_clip(manifest, clip.model_copy(update={"notes": "n"}), replace=True)
        assert [c.notes for c in replaced.clips] == ["n"]


def test_bench_dir_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import playreveal.config as config

    monkeypatch.setattr(config, "_default_config", None)
    monkeypatch.setenv("PLAYREVEAL_BENCH_DIR", str(tmp_path))
    try:
        assert config.get_config().bench_dir == tmp_path
    finally:
        config._default_config = None
