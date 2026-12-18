"""Pre-annotate bench clips with SAM 3 text prompts (players, referees, ball, hoop).

    python scripts/preannotate_sam.py [--clips id1,id2] [--out data/bench/preannotations] [--force]

Writes, per clip, a bench annotation (boxes only) and cvat.xml ready to import
into a CVAT task (labels: scripts/cvat_bench.py labels). The result is a draft:
every box must be reviewed by a person before it becomes ground truth.
Clips that already have cvat.xml are skipped (resume) unless --force; a failed
clip is reported and the run goes on with the next one.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from playreveal.config import PreannotationConfig, get_config  # noqa: E402
from playreveal.evaluation.annotations import ClipAnnotation, TrackClass, save_annotation  # noqa: E402
from playreveal.evaluation.bench import CLIPS_SUBDIR, BenchClip, load_manifest  # noqa: E402
from playreveal.evaluation.cvat import annotation_to_cvat_xml  # noqa: E402
from playreveal.evaluation.preannotation import SamFrame, drop_oversized, sam_frames_to_boxes  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling helpers, also when loaded by path
from console_output import make_output_safe  # noqa: E402

Runner = Callable[..., Iterator[SamFrame]]
CVAT_FILE = "cvat.xml"


def _parser() -> argparse.ArgumentParser:
    cfg = get_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bench-dir", type=Path, default=cfg.bench_dir)
    parser.add_argument("--manifest", type=Path, default=cfg.bench_manifest_path)
    parser.add_argument("--out", type=Path, default=cfg.bench_dir / "preannotations")
    parser.add_argument("--clips", help="comma-separated clip ids (default: all)")
    parser.add_argument("--device", default=cfg.device)
    parser.add_argument("--force", action="store_true", help="recompute clips already pre-annotated")
    return parser


PERSON_CLASSES = (TrackClass.PLAYER, TrackClass.REFEREE, TrackClass.OTHER_PERSON)


def _person_prompts(pre: PreannotationConfig) -> frozenset[str]:
    """Prompts whose objects are people: one person whichever of them SAM used per session."""
    return frozenset(p for p, name in pre.prompts.items() if TrackClass[name] in PERSON_CLASSES)


def _counted(frames: Iterator[SamFrame], seen: list[int]) -> Iterator[SamFrame]:
    for frame in frames:
        seen.append(frame.frame_idx)
        yield frame


def _run_sam(clip: BenchClip, args: argparse.Namespace, runner: Runner, pre: PreannotationConfig) -> list:
    """Bench boxes of a whole clip; an incomplete run (video stops early) is an error."""
    seen: list[int] = []
    frames = tqdm(_counted(runner(args.bench_dir / CLIPS_SUBDIR / clip.file, list(pre.prompts),
                                  model_id=pre.sam_model_id, device=args.device,
                                  chunk_frames=pre.chunk_frames, stitch_iou=pre.stitch_iou,
                                  stitch_grace_frames=pre.stitch_grace_frames,
                                  person_prompts=_person_prompts(pre),
                                  max_objects=pre.max_objects, vram_fraction=pre.vram_fraction), seen),
                  total=clip.frames, desc=clip.id, unit="frame", mininterval=5)
    prompt_classes = {prompt: TrackClass[name] for prompt, name in pre.prompts.items()}
    boxes = sam_frames_to_boxes(frames, prompt_classes)
    if seen != list(range(clip.frames)):
        raise RuntimeError(f"SAM processed {len(seen)} of {clip.frames} frames")
    max_side = {TrackClass[name]: frac for name, frac in pre.max_side_frac.items()}
    return drop_oversized(boxes, max_side, frame_height=clip.height)


def _preannotate_clip(clip: BenchClip, args: argparse.Namespace, runner: Runner,
                      pre: PreannotationConfig) -> None:
    start = time.perf_counter()
    annotation = ClipAnnotation(clip_id=clip.id, boxes=_run_sam(clip, args, runner, pre))
    target = args.out / clip.id
    save_annotation(annotation, target)
    xml = annotation_to_cvat_xml(annotation, n_frames=clip.frames, width=clip.width, height=clip.height,
                                 keyframe_tolerance_px=pre.cvat_keyframe_tolerance_px)
    partial = target / f"{CVAT_FILE}.part"
    partial.write_text(xml, encoding="utf-8")
    partial.replace(target / CVAT_FILE)  # cvat.xml marks the clip done: publish it whole
    n_tracks = len({b.track_id for b in annotation.boxes})
    print(f"{clip.id}: {n_tracks} tracks, {len(annotation.boxes)} cajas, "
          f"{time.perf_counter() - start:.0f} s", flush=True)


def main(argv: list[str] | None = None, runner: Runner | None = None) -> int:
    make_output_safe()
    args = _parser().parse_args(argv)
    if runner is None:
        from playreveal.evaluation.sam_runner import run_sam_video

        runner = run_sam_video
    pre = PreannotationConfig()
    wanted = set(args.clips.split(",")) if args.clips else None
    failures = 0
    for clip in load_manifest(args.manifest).clips:
        if wanted is not None and clip.id not in wanted:
            continue
        if (args.out / clip.id / CVAT_FILE).is_file() and not args.force:
            print(f"{clip.id}: ya pre-anotado, se salta (--force para repetir)", flush=True)
            continue
        (args.out / clip.id / CVAT_FILE).unlink(missing_ok=True)  # --force: no stale marker on failure
        try:
            _preannotate_clip(clip, args, runner, pre)
        except Exception as exc:  # noqa: BLE001 - report and go on with the next clip
            failures += 1
            print(f"FALLO {clip.id}: {exc}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
