"""Per-frame court calibration on the bench with the propagation baseline (#20).

    python scripts/predict_calibration.py --out data/bench/predictions/calibracion-propagacion

Each annotated clip is calibrated from its own court landmarks: a frame with four or more is an
anchor (its homography is fitted from them, as the manual flow does) and the court is carried from
it with image features until a shot cut or a motion that cannot be trusted. Anchors are not scored.
Then: scripts/evaluate.py --predictions <out> --label ... (reprojection error in metres).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from playreveal.config import CourtTrackingConfig, get_config  # noqa: E402
from playreveal.evaluation.annotations import load_annotation  # noqa: E402
from playreveal.evaluation.bench import ANNOTATIONS_SUBDIR, CLIPS_SUBDIR, BenchClip, load_manifest  # noqa: E402
from playreveal.evaluation.calibration_bench import ClipCalibration, frame_errors, predict_clip  # noqa: E402
from playreveal.evaluation.errors import describe_error  # noqa: E402
from playreveal.evaluation.predictions import ClipPrediction, RunStats, save_prediction  # noqa: E402
from playreveal.ingestion.video_reader import VideoReader  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling helpers, also when loaded by path
from console_output import make_output_safe  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    cfg = get_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bench-dir", type=Path, default=cfg.bench_dir)
    parser.add_argument("--manifest", type=Path, default=cfg.bench_manifest_path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--clips", nargs="*", help="clip ids to run (default: every annotated clip)")
    return parser


def _grey_frames(path: Path, clip: BenchClip, cfg: CourtTrackingConfig) -> tuple[list[np.ndarray], float]:
    """Every frame of the clip as grey at the analysis width, and that width over the real one."""
    import cv2

    scale = min(1.0, cfg.analysis_width / clip.width)
    size = (round(clip.width * scale), round(clip.height * scale))
    grays = []
    with tqdm(total=clip.frames, desc=f"{clip.id} (lectura)", unit="frame", mininterval=5) as bar:
        for frame in VideoReader(path, target_fps=clip.fps).frames():
            grey = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2GRAY)
            grays.append(grey if scale == 1.0 else cv2.resize(grey, size, interpolation=cv2.INTER_AREA))
            bar.update(1)
    return grays, scale


def _print_clip(clip: BenchClip, result: ClipCalibration, rows: list) -> None:
    print(f"{clip.id}: {len(result.anchors)} anclas {list(result.anchors)}, cortes {list(result.cuts)}, "
          f"{len(result.homographies)} fotogramas calibrados, sin cubrir {list(result.uncovered)}")
    for row in rows:
        error = "—" if row.error_m is None else f"{row.error_m:.2f} m"
        print(f"  fotograma {row.frame:4d}  {row.landmarks:2d} puntos  a {row.anchor_distance} de su ancla  {error}")


def _run_clip(clip: BenchClip, args: argparse.Namespace, cfg: CourtTrackingConfig) -> str | None:
    """Calibrate one clip; return an error message or None on success."""
    try:
        annotation = load_annotation(args.bench_dir / ANNOTATIONS_SUBDIR / clip.id, clip_id=clip.id, n_frames=clip.frames)
    except (OSError, ValueError) as err:
        return describe_error(err) if isinstance(err, ValueError) else str(err)
    if not annotation.keypoints:
        return "sin puntos de pista anotados"
    start = time.perf_counter()
    grays, scale = _grey_frames(args.bench_dir / CLIPS_SUBDIR / clip.file, clip, cfg)
    result = predict_clip(grays, annotation.keypoints, scale=scale, cfg=cfg)
    wall_s = time.perf_counter() - start
    run = RunStats(wall_s=wall_s, processed_fps=len(grays) / wall_s)
    homographies = {f: m.tolist() for f, m in result.homographies.items()}
    save_prediction(ClipPrediction(clip_id=clip.id, homographies=homographies, run=run), args.out / clip.id)
    _print_clip(clip, result, frame_errors(annotation.keypoints, result))
    print(f"  {run.processed_fps:.1f} fps (lectura incluida)")
    return None


def main(argv: list[str] | None = None) -> int:
    make_output_safe()
    args = _parser().parse_args(argv)
    cfg = get_config().court_tracking
    failures = 0
    for clip in load_manifest(args.manifest).clips:
        if args.clips and clip.id not in args.clips:
            continue
        error = _run_clip(clip, args, cfg)
        if error:
            failures += bool(args.clips)  # an unannotated clip is only a failure when asked for by name
            print(f"{'FALLO' if args.clips else 'OMITIDO'} {clip.id}: {error}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
