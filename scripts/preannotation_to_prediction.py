"""Score the raw SAM 3 pre-annotation of the bench clips as a candidate (arm C of #16).

    python scripts/preannotation_to_prediction.py --source data/bench/preannotations-v3 \
        --out data/bench/predictions/comparativa/sam3 --clips bfl-zamora-1 --wall-s bfl-zamora-1=1003

The pre-annotation is SAM 3 with text prompts alone, before any person corrected it. Caution: the
ground truth of those clips was corrected from it, so its score is biased in SAM's favour.
`--wall-s CLIP=SECONDS` (from the pre-annotation log) records the run time for the comparison.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from playreveal.config import get_config  # noqa: E402
from playreveal.evaluation.annotations import load_annotation  # noqa: E402
from playreveal.evaluation.bench import load_manifest  # noqa: E402
from playreveal.evaluation.errors import describe_error  # noqa: E402
from playreveal.evaluation.predictions import ClipPrediction, RunStats, save_prediction  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling helpers, also when loaded by path
from console_output import make_output_safe  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    cfg = get_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bench-dir", type=Path, default=cfg.bench_dir)
    parser.add_argument("--manifest", type=Path, default=cfg.bench_manifest_path)
    parser.add_argument("--source", type=Path, required=True, help="pre-annotation root (one folder per clip)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--clips", nargs="*", help="clip ids (default: every clip of the manifest)")
    parser.add_argument("--wall-s", nargs="*", default=[], metavar="CLIP=SECONDS", help="run time of each clip")
    return parser


def _parse_wall_s(specs: list[str]) -> dict[str, float]:
    """``CLIP=SECONDS`` pairs; each time must be a positive finite number."""
    wall: dict[str, float] = {}
    for spec in specs:
        clip, _, text = spec.partition("=")
        try:
            seconds = float(text)
        except ValueError:
            seconds = math.nan
        if not clip or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"--wall-s expects CLIP=SECONDS with SECONDS > 0, got {spec!r}")
        wall[clip] = seconds
    return wall


def main(argv: list[str] | None = None) -> int:
    make_output_safe()
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        wall = _parse_wall_s(args.wall_s)
    except ValueError as err:
        parser.error(str(err))
    failures = 0
    for clip in load_manifest(args.manifest).clips:
        if args.clips and clip.id not in args.clips:
            continue
        try:
            annotation = load_annotation(args.source / clip.id, clip_id=clip.id, n_frames=clip.frames)
        except (OSError, ValueError) as err:
            failures += 1
            print(f"FALLO {clip.id}: {describe_error(err) if isinstance(err, ValueError) else err}")
            continue
        run = RunStats(wall_s=wall[clip.id], processed_fps=clip.frames / wall[clip.id]) if clip.id in wall else None
        save_prediction(ClipPrediction(clip_id=clip.id, boxes=annotation.boxes, run=run), args.out / clip.id)
        print(f"{clip.id}: {len(annotation.boxes)} cajas")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
