"""Run the current Phase 1 pipeline on every bench clip and save bench predictions.

    python scripts/predict_pipeline.py --out data/bench/predictions/linea-base [--model yolov8n.pt]

Each clip is processed at its own fps (no resampling, so every annotated frame has
a prediction). Then: scripts/evaluate.py --predictions <out> --label ...
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from playreveal.config import Phase1Config, get_config  # noqa: E402
from playreveal.evaluation.bench import CLIPS_SUBDIR, BenchClip, load_manifest  # noqa: E402
from playreveal.evaluation.pipeline_adapter import timeline_to_prediction  # noqa: E402
from playreveal.evaluation.predictions import RunStats, save_prediction  # noqa: E402
from playreveal.export.models import GameTimeline  # noqa: E402
from playreveal.pipeline.phase1 import Phase1Pipeline  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling helpers, also when loaded by path
from console_output import make_output_safe  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    cfg = get_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bench-dir", type=Path, default=cfg.bench_dir)
    parser.add_argument("--manifest", type=Path, default=cfg.bench_manifest_path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=cfg.model_path)
    parser.add_argument("--device", default=cfg.device)
    parser.add_argument("--backend", choices=["yolo", "rfdetr"], default=cfg.detector_backend,
                        help="detector family (rfdetr: Apache 2.0, size with --rfdetr-size)")
    parser.add_argument("--rfdetr-size", choices=["nano", "small", "base", "medium", "large"],
                        default=cfg.rfdetr_size)
    parser.add_argument("--rfdetr-weights-dir", type=Path, default=cfg.rfdetr_weights_dir)
    parser.add_argument("--clips", nargs="*", help="clip ids to run (default: every clip of the manifest)")
    return parser


def _vram_tracking(device: str) -> bool:
    if not device.startswith("cuda"):
        return False
    import torch

    torch.cuda.reset_peak_memory_stats()
    return True


def _run_clip(clip: BenchClip, args: argparse.Namespace) -> str | None:
    """Process one clip; return an error message or None on success."""
    cfg: Phase1Config = get_config().model_copy(update={
        "roboflow_model_id": None,  # the hosted model of the environment would run instead of the detector asked for
        "target_fps": clip.fps, "model_path": args.model, "device": args.device,
        "detector_backend": args.backend, "rfdetr_size": args.rfdetr_size,
        "rfdetr_weights_dir": args.rfdetr_weights_dir,
    })
    track_vram = _vram_tracking(args.device)
    start = time.perf_counter()
    with tqdm(total=100.0, desc=clip.id, unit="%", mininterval=5,
              bar_format="{desc}: {percentage:3.0f}%|{bar}| {elapsed}<{remaining} {postfix}") as bar:
        def _progress(pct: float, step: str) -> None:
            bar.set_postfix_str(step, refresh=False)
            bar.update(pct - bar.n)

        result = Phase1Pipeline(cfg).run(args.bench_dir / CLIPS_SUBDIR / clip.file, progress_cb=_progress,
                                         output_dir=args.out / "_pipeline" / clip.id)
    wall_s = time.perf_counter() - start
    if not result.success or result.timeline_path is None:
        return "; ".join(result.errors) or "pipeline failed"
    timeline = GameTimeline.model_validate_json(result.timeline_path.read_text(encoding="utf-8"))
    vram_mb = None
    if track_vram:
        import torch

        vram_mb = torch.cuda.max_memory_allocated() / 2**20
    run = RunStats(wall_s=wall_s, processed_fps=timeline.total_frames / wall_s, vram_peak_mb=vram_mb)
    save_prediction(timeline_to_prediction(timeline, clip=clip, run=run), args.out / clip.id)
    print(f"{clip.id}: {len(timeline.records)} registros, {run.processed_fps:.1f} fps")
    return None


def main(argv: list[str] | None = None) -> int:
    make_output_safe()
    args = _parser().parse_args(argv)
    failures = 0
    for clip in load_manifest(args.manifest).clips:
        if args.clips and clip.id not in args.clips:
            continue
        error = _run_clip(clip, args)
        if error:
            failures += 1
            print(f"FALLO {clip.id}: {error}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
