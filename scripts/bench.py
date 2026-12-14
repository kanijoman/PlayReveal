"""Register and verify the clips of the evaluation bench.

    python scripts/bench.py add <bench_dir>/clips/<video> --id g1-c1 --game g1 \
        --kind broadcast --source "..." --rights "..."
    python scripts/bench.py verify

The manifest (default bench/manifest.json) is versioned; clips and annotations
live under the bench directory (default data/bench, env PLAYREVEAL_BENCH_DIR),
outside git. Format: docs/DATA_FORMATS.md, section "Banco de evaluación".
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from playreveal.config import get_config  # noqa: E402
from playreveal.evaluation.bench import (  # noqa: E402
    CLIPS_SUBDIR,
    BenchManifest,
    ClipKind,
    add_clip,
    load_manifest,
    register_clip,
    save_manifest,
    verify_bench,
)


def _parser() -> argparse.ArgumentParser:
    cfg = get_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bench-dir", type=Path, default=cfg.bench_dir)
    parser.add_argument("--manifest", type=Path, default=cfg.bench_manifest_path)
    sub = parser.add_subparsers(dest="command", required=True)
    add = sub.add_parser("add", help="register a clip already copied into <bench_dir>/clips")
    add.add_argument("video", type=Path)
    add.add_argument("--id", required=True)
    add.add_argument("--game", required=True)
    add.add_argument("--kind", required=True, choices=[k.value for k in ClipKind])
    add.add_argument("--source", required=True)
    add.add_argument("--rights", required=True)
    add.add_argument("--notes", default="")
    add.add_argument("--replace", action="store_true")
    sub.add_parser("verify", help="check files, checksums and annotations")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    manifest = load_manifest(args.manifest) if args.manifest.is_file() else BenchManifest()
    if args.command == "add":
        clip = register_clip(
            args.video, clips_dir=args.bench_dir / CLIPS_SUBDIR, clip_id=args.id,
            game_id=args.game, kind=ClipKind(args.kind), source=args.source,
            rights=args.rights, notes=args.notes,
        )
        save_manifest(add_clip(manifest, clip, replace=args.replace), args.manifest)
        print(f"{clip.id}: {clip.frames} frames at {clip.fps:g} fps, sha256 {clip.sha256[:12]}…")
        return 0
    problems = verify_bench(manifest, args.bench_dir)
    for problem in problems:
        print(f"FALLO {problem}")
    games = len(manifest.by_game())
    print(f"{len(manifest.clips)} clips, {games} partidos, {len(problems)} problemas")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
