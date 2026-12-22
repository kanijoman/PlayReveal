"""Per-frame court calibration on the bench with the propagation baseline (#20).

    python scripts/predict_calibration.py --out data/bench/predictions/calibracion-propagacion

Each annotated clip is calibrated from its own court landmarks: a frame with four or more is an
anchor (its homography is fitted from them, as the manual flow does) and the court is carried from
it with image features until a shot cut or a motion that cannot be trusted. Anchors are not scored.
With --auto (#175) no manual point is used: each shot is anchored from the court keypoint model
(pooled over the shot) and fitted to the court lines of its middle frame; every annotated frame is
scored. Then: scripts/evaluate.py --predictions <out> --label ... (reprojection error in metres).

With --draft-frames f.json ({"<clip>": [frames from 1]}, #179) it writes instead, under <out>/<clip>, the
automatic court of those frames as an annotation for `cvat_bench.py upload --source <out>`: a draft a
person corrects, on clips with no annotation yet. The frame after each draft closes the skeleton.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from playreveal.config import Phase1Config, get_config  # noqa: E402
from playreveal.court.auto_anchor import Shot, sample_frames  # noqa: E402
from playreveal.court.court_models import CourtKeypointModel, CourtLineModel  # noqa: E402
from playreveal.court.line_fit import LineMaps  # noqa: E402
from playreveal.evaluation.annotations import ClipAnnotation, load_annotation, save_annotation  # noqa: E402
from playreveal.evaluation.bench import ANNOTATIONS_SUBDIR, CLIPS_SUBDIR, BenchClip, load_manifest  # noqa: E402
from playreveal.evaluation.calibration_bench import (  # noqa: E402
    ClipCalibration,
    Keypoints,
    auto_shots,
    frame_errors,
    grey_frames,
    predict_clip,
    predict_clip_auto,
    visible_landmarks,
)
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
    parser.add_argument("--draft-frames", type=Path,
                        help='write the automatic court of these frames as a CVAT draft: {"<clip>": [frames]}')
    parser.add_argument("--auto", action="store_true",
                        help="anchor each shot with the court models instead of the annotated points (#175)")
    return parser


def _print_clip(clip: BenchClip, result: ClipCalibration, rows: list) -> None:
    print(f"{clip.id}: {len(result.anchors)} anclas {list(result.anchors)}, cortes {list(result.cuts)}, "
          f"{len(result.homographies)} fotogramas calibrados, sin cubrir {list(result.uncovered)}")
    for row in rows:
        error = "—" if row.error_m is None else f"{row.error_m:.2f} m"
        distance = "" if row.anchor_distance is None else f"  a {row.anchor_distance} de su ancla"
        print(f"  fotograma {row.frame:4d}  {row.landmarks:2d} puntos{distance}  {error}")


def _model_outputs(path: Path, clip: BenchClip, shots: list[Shot], cfg: Phase1Config) -> tuple[Keypoints, dict[int, LineMaps]]:
    """Keypoints of the sampled frames and line maps of each shot's reference, both in real pixels."""
    needed = sample_frames(shots, cfg.auto_anchor.keypoint_step_frames)
    references = {s.reference for s in shots}
    points_model = CourtKeypointModel(cfg.court_models.keypoint_weights, cfg.court_models, cfg.device)
    lines_model = CourtLineModel(cfg.court_models.line_weights, cfg.court_models, cfg.device)
    keypoints: dict[int, dict[str, tuple[float, float]]] = {}
    maps: dict[int, LineMaps] = {}
    with tqdm(total=len(needed | references), desc=f"{clip.id} (modelos de pista)", unit="frame", mininterval=5) as bar:
        for number, frame in enumerate(VideoReader(path, target_fps=clip.fps).frames(), start=1):
            if number in needed:
                keypoints[number] = points_model.predict(frame.bgr)
            if number in references:
                maps[number] = lines_model.maps(frame.bgr)
            bar.update(int(number in needed or number in references))
    return keypoints, maps


def _grays(clip: BenchClip, args: argparse.Namespace, cfg: Phase1Config) -> tuple[list, float]:
    with tqdm(total=clip.frames, desc=f"{clip.id} (lectura)", unit="frame", mininterval=5) as bar:
        return grey_frames(args.bench_dir / CLIPS_SUBDIR / clip.file, clip, cfg.court_tracking,
                           progress_cb=lambda done: bar.update(done - bar.n))


def _auto_calibration(clip: BenchClip, args: argparse.Namespace, cfg: Phase1Config,
                      annotated: Keypoints) -> ClipCalibration:
    grays, scale = _grays(clip, args, cfg)
    shots = auto_shots(grays, cfg.court_tracking)
    keypoints, maps = _model_outputs(args.bench_dir / CLIPS_SUBDIR / clip.file, clip, shots, cfg)
    return predict_clip_auto(grays, shots, keypoints, maps, annotated, scale=scale,
                             track=cfg.court_tracking, auto=cfg.auto_anchor, fit=cfg.court_line_fit)


def _draft_clip(clip: BenchClip, frames: list[int], args: argparse.Namespace, cfg: Phase1Config) -> None:
    """The automatic court of *frames* as an annotation to upload to CVAT (the frame after each closes it)."""
    result = _auto_calibration(clip, args, cfg, {f: {} for f in frames})
    keypoints: dict[int, dict[str, tuple[float, float]]] = {}
    drafted = sorted(f for f in frames if f in result.homographies)
    for frame in drafted:
        keypoints[frame] = visible_landmarks(result.homographies[frame], (clip.width, clip.height))
    for frame in drafted:
        if frame < clip.frames and frame + 1 not in keypoints:
            keypoints[frame + 1] = {}  # every node outside: no interpolated draft until the next one
    save_annotation(ClipAnnotation(clip_id=clip.id, keypoints=keypoints), args.out / clip.id, manual=False)
    print(f"{clip.id}: borrador en {drafted}; sin calibración {list(result.uncovered)}")


def _run_clip(clip: BenchClip, args: argparse.Namespace, cfg: Phase1Config) -> str | None:
    """Calibrate one clip; return an error message or None on success."""
    try:
        annotation = load_annotation(args.bench_dir / ANNOTATIONS_SUBDIR / clip.id, clip_id=clip.id, n_frames=clip.frames)
    except (OSError, ValueError) as err:
        return describe_error(err) if isinstance(err, ValueError) else str(err)
    if not annotation.keypoints:
        return "sin puntos de pista anotados"
    start = time.perf_counter()
    if args.auto:
        result = _auto_calibration(clip, args, cfg, annotation.keypoints)
    else:
        grays, scale = _grays(clip, args, cfg)
        result = predict_clip(grays, annotation.keypoints, scale=scale, cfg=cfg.court_tracking)
    wall_s = time.perf_counter() - start
    run = RunStats(wall_s=wall_s, processed_fps=clip.frames / wall_s)
    homographies = {f: m.tolist() for f, m in result.homographies.items()}
    save_prediction(ClipPrediction(clip_id=clip.id, homographies=homographies, run=run), args.out / clip.id)
    _print_clip(clip, result, frame_errors(annotation.keypoints, result))
    print(f"  {run.processed_fps:.1f} fps (lectura{' y modelos' if args.auto else ''} incluida)")
    return None


def main(argv: list[str] | None = None) -> int:
    make_output_safe()
    args = _parser().parse_args(argv)
    cfg = get_config()
    if args.draft_frames:
        wanted = {k: [int(f) for f in v] for k, v in json.loads(args.draft_frames.read_text(encoding="utf-8")).items()}
        for clip in load_manifest(args.manifest).clips:
            if clip.id in wanted:
                _draft_clip(clip, wanted[clip.id], args, cfg)
        return 0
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
