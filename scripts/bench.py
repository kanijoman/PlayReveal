"""Register and verify the clips of the evaluation bench.

    python scripts/bench.py add <bench_dir>/clips/<video> --id g1-c1 --game g1 \
        --kind broadcast --source "..." --rights "..."
    python scripts/bench.py verify [--no-frozen]
    python scripts/bench.py court-frames [--court-frames bench/court-frames.json]

add and verify also scan each video for frozen stretches (a stuck stream, a pause: the picture stops
changing) and say, as an AVISO, which ones segments.json does not mark yet: scored as live play, they
would measure every candidate on a few images repeated dozens of times. --no-frozen skips the scan.

court-frames extracts the pictures of the frames listed to annotate their court in the web (#183), to
<bench_dir>/court-frames/<clip>/<frame>.jpg; the ones already there are kept.

The manifest (default bench/manifest.json) is versioned; clips and annotations
live under the bench directory (default data/bench, env PLAYREVEAL_BENCH_DIR),
outside git. Format: docs/DATA_FORMATS.md, section "Banco de evaluación".
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tqdm import tqdm  # noqa: E402

from playreveal.config import EvaluationConfig, get_config  # noqa: E402
from playreveal.evaluation.annotations import load_annotation  # noqa: E402
from playreveal.evaluation.bench import (  # noqa: E402
    ANNOTATIONS_SUBDIR,
    CLIPS_SUBDIR,
    BenchClip,
    BenchManifest,
    ClipKind,
    add_clip,
    load_manifest,
    register_clip,
    save_manifest,
    verify_bench,
)
from playreveal.evaluation.court_annotation import (  # noqa: E402
    court_frame_path,
    extract_court_frames,
    load_court_frames,
)
from playreveal.evaluation.frozen import frozen_warning, incomplete_scan_warning, scan_frozen  # noqa: E402
from playreveal.ingestion.video_reader import VideoReadError  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling helpers, also when loaded by path
from console_output import make_output_safe  # noqa: E402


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
    verify = sub.add_parser("verify", help="check files, checksums and annotations")
    verify.add_argument("--no-frozen", action="store_true", help="skip the scan for frozen stretches")
    court = sub.add_parser("court-frames", help="extract the frames whose court is annotated in the web")
    court.add_argument("--court-frames", type=Path, default=cfg.bench_court_frames_path)
    return parser


def _court_frames(manifest: BenchManifest, args: argparse.Namespace) -> int:
    """Extract the pictures of the frames to annotate; 1 if the list or a video cannot be used."""
    clips = {c.id: c for c in manifest.clips}
    try:
        listed = load_court_frames(args.court_frames, clips)
    except ValueError as err:
        print(f"FALLO {err}")
        return 1
    failures = 0
    for clip_id, frames in listed.items():
        clip = clips[clip_id]
        video = args.bench_dir / CLIPS_SUBDIR / clip.file
        with tqdm(total=len(frames), desc=f"pista {clip_id}", unit="fot") as bar:
            try:
                written = extract_court_frames(video, frames, args.bench_dir, clip_id=clip_id, fps=clip.fps,
                                               on_frame=bar.update)
            except VideoReadError:
                print(f"FALLO {clip_id}: {'no se pudo leer' if video.is_file() else 'falta'} el vídeo {clip.file}")
                failures += 1
                continue
        print(f"{clip_id}: {len(written)} fotogramas nuevos")
        absent = [f for f in frames if not court_frame_path(args.bench_dir, clip_id, f).is_file()]
        if absent:  # a video cut short ends without an error
            print(f"FALLO {clip_id}: el vídeo {clip.file} no llega a los fotogramas {', '.join(map(str, absent))}")
            failures += 1
    return 1 if failures else 0


def _frozen_avisos(clips: list[BenchClip], bench_dir: Path) -> list[str]:
    """The AVISOs of the scan for frozen stretches (reads each video): one per clip with stretches that
    segments.json does not mark yet, and one per clip the scan could not read, or not in full."""
    cfg, avisos = EvaluationConfig(), []
    for clip in clips:
        annotation_dir = bench_dir / ANNOTATIONS_SUBDIR / clip.id
        try:
            annotation = load_annotation(annotation_dir, clip_id=clip.id, n_frames=clip.frames)
        except (OSError, ValueError):  # no annotation yet, or invalid (verify reports that)
            annotation = None
        with tqdm(total=clip.frames, desc=f"congelados {clip.id}", unit="fot") as bar:
            try:
                scan = scan_frozen(bench_dir / CLIPS_SUBDIR / clip.file, cfg, on_frame=bar.update)
            except OSError as err:  # not a silent "nothing frozen"
                avisos.append(f"AVISO {clip.id}: no se pudo escanear el vídeo en busca de fotogramas congelados: {err}")
                continue
        for warning in (incomplete_scan_warning(scan.frames_read, clip.frames),
                        frozen_warning(clip.id, scan.ranges, annotation)):
            if warning:
                avisos.append(f"AVISO {clip.id}: {warning}")
    return avisos


def _add(manifest: BenchManifest, args: argparse.Namespace) -> int:
    clip = register_clip(
        args.video, clips_dir=args.bench_dir / CLIPS_SUBDIR, clip_id=args.id,
        game_id=args.game, kind=ClipKind(args.kind), source=args.source,
        rights=args.rights, notes=args.notes,
    )
    save_manifest(add_clip(manifest, clip, replace=args.replace), args.manifest)
    print(f"{clip.id}: {clip.frames} frames at {clip.fps:g} fps, sha256 {clip.sha256[:12]}…")
    for aviso in _frozen_avisos([clip], args.bench_dir):
        print(aviso)
    return 0


def main(argv: list[str] | None = None) -> int:
    make_output_safe()
    args = _parser().parse_args(argv)
    manifest = load_manifest(args.manifest) if args.manifest.is_file() else BenchManifest()
    if args.command == "court-frames":
        return _court_frames(manifest, args)
    if args.command == "add":
        return _add(manifest, args)
    problems = verify_bench(manifest, args.bench_dir)
    for problem in problems:
        print(f"FALLO {problem}")
    if not args.no_frozen:
        present = [c for c in manifest.clips if (args.bench_dir / CLIPS_SUBDIR / c.file).is_file()]
        for aviso in _frozen_avisos(present, args.bench_dir):
            print(aviso)
    games = len(manifest.by_game())
    print(f"{len(manifest.clips)} clips, {games} partidos, {len(problems)} problemas")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
