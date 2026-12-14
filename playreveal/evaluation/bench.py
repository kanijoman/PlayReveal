"""Evaluation bench manifest: which clips exist, where they come from, how to verify them.

The manifest is versioned in git; the clips and their annotations live outside
git (public repository) under the bench directory, checked by SHA-256.
"""

from __future__ import annotations

import hashlib
from enum import StrEnum
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, Field, model_validator

from playreveal.evaluation.annotations import load_annotation
from playreveal.ingestion.video_reader import VideoReader

SCHEMA_VERSION: Final = 1
CLIPS_SUBDIR = "clips"
ANNOTATIONS_SUBDIR = "annotations"
_HASH_CHUNK_BYTES = 1 << 20


class ClipKind(StrEnum):
    BROADCAST = "broadcast"  # TV production: framing, cuts, replays, score graphic
    SINGLE_CAMERA = "single_camera"  # one panning camera, no production


class BenchClip(BaseModel):
    model_config = {"frozen": True}

    id: str = Field(min_length=1)
    game_id: str = Field(min_length=1)  # train/val splits never mix games
    file: str  # relative to the clips directory
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    fps: float = Field(gt=0)
    frames: int = Field(ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    kind: ClipKind
    source: str
    rights: str
    notes: str = ""


class BenchManifest(BaseModel):
    schema_version: Literal[1] = SCHEMA_VERSION
    clips: list[BenchClip] = []

    @model_validator(mode="after")
    def _unique_ids(self) -> BenchManifest:
        ids = [c.id for c in self.clips]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"duplicate clip ids: {dupes}")
        return self

    def get(self, clip_id: str) -> BenchClip:
        for clip in self.clips:
            if clip.id == clip_id:
                return clip
        raise KeyError(clip_id)

    def by_game(self) -> dict[str, list[BenchClip]]:
        games: dict[str, list[BenchClip]] = {}
        for clip in self.clips:
            games.setdefault(clip.game_id, []).append(clip)
        return games


def load_manifest(path: Path) -> BenchManifest:
    return BenchManifest.model_validate_json(path.read_text(encoding="utf-8"))


def save_manifest(manifest: BenchManifest, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def register_clip(
    video_path: Path,
    *,
    clips_dir: Path,
    clip_id: str,
    game_id: str,
    kind: ClipKind,
    source: str,
    rights: str,
    notes: str = "",
) -> BenchClip:
    """Build the manifest entry of a clip already copied into *clips_dir*."""
    try:
        relative = video_path.resolve().relative_to(clips_dir.resolve())
    except ValueError as exc:
        raise ValueError(f"{video_path} is not inside the clips directory {clips_dir}") from exc
    meta = VideoReader(video_path).metadata
    return BenchClip(
        id=clip_id,
        game_id=game_id,
        file=relative.as_posix(),
        sha256=file_sha256(video_path),
        fps=meta.fps,
        frames=meta.total_frames,
        width=meta.width,
        height=meta.height,
        kind=kind,
        source=source,
        rights=rights,
        notes=notes,
    )


def verify_clip(clip: BenchClip, clips_dir: Path) -> list[str]:
    """Return the problems found with a clip on disk (empty list: all good)."""
    path = clips_dir / clip.file
    if not path.is_file():
        return [f"{clip.id}: missing file {path}"]
    actual = file_sha256(path)
    if actual != clip.sha256:
        return [f"{clip.id}: sha256 mismatch ({actual[:12]}… != {clip.sha256[:12]}…)"]
    return []


def add_clip(manifest: BenchManifest, clip: BenchClip, *, replace: bool = False) -> BenchManifest:
    """Return a new manifest with *clip* added (or replacing the clip with its id)."""
    exists = any(c.id == clip.id for c in manifest.clips)
    if exists and not replace:
        raise ValueError(f"clip {clip.id} is already in the manifest (use replace)")
    clips = [clip if c.id == clip.id else c for c in manifest.clips]
    return manifest.model_copy(update={"clips": clips if exists else [*clips, clip]})


def verify_bench(manifest: BenchManifest, bench_dir: Path) -> list[str]:
    """Check every clip's file and checksum, and validate any annotation present."""
    problems: list[str] = []
    for clip in manifest.clips:
        problems += verify_clip(clip, bench_dir / CLIPS_SUBDIR)
        annotation_dir = bench_dir / ANNOTATIONS_SUBDIR / clip.id
        if not annotation_dir.is_dir():
            continue
        try:
            load_annotation(annotation_dir, clip_id=clip.id, n_frames=clip.frames)
        except (OSError, ValueError) as exc:
            problems.append(f"{clip.id}: invalid annotation: {exc}")
    return problems
