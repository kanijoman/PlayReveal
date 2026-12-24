"""Profile the current pipeline per stage on the bench clips (issue #62).

    python scripts/profile_pipeline.py --model yolov8n.pt [--clips id ...] [--out report.md] [--sin-python]

Measures, without touching the pipeline's code, wall time per stage (find the court, decode, preprocess,
detect, track, follow the camera, positions, signals, export), GPU utilisation (nvidia-smi), peak VRAM and the share
of time in Python code (a separate cProfile pass over the longest clip), and checks the
result against the performance budget (EvaluationConfig). One untimed warm-up run of the
first clip absorbs CUDA initialisation. The report goes to docs/evaluaciones/AAAA-MM-DD_perfilado.md.
"""

from __future__ import annotations

import argparse
import cProfile
import pstats
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from playreveal.config import EvaluationConfig, Phase1Config, get_config  # noqa: E402
from playreveal.evaluation.bench import CLIPS_SUBDIR, BenchClip, load_manifest  # noqa: E402
from playreveal.evaluation.profiling import (  # noqa: E402
    CALIBRATION_STAGE,
    MODEL_LOAD_STAGE,
    ClipProfile,
    GpuSampler,
    ProfileRun,
    StageTimer,
    Target,
    instrument,
    profile_report,
    python_share,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling helpers, also when loaded by path
from console_output import make_output_safe  # noqa: E402

Measure = Callable[[list[BenchClip], argparse.Namespace], ProfileRun]


def _targets() -> list[Target]:
    """The stages of Phase1Pipeline, as (class or module, function, stage name)."""
    from playreveal.camera.path import SeenCourt
    from playreveal.court.coordinates import CourtCoordinateTransformer
    from playreveal.detection.detector import PlayerDetector
    from playreveal.detection.rfdetr_detector import RfDetrPlayerDetector
    from playreveal.export.track_exporter import TrackExporter
    from playreveal.ingestion.preprocessor import FramePreprocessor
    from playreveal.ingestion.video_reader import VideoReader
    from playreveal.pipeline import match_court
    from playreveal.signals.derivator import SignalDerivator
    from playreveal.tracking.tracker import MultiObjectTracker

    return [
        Target(VideoReader, "frames", "decodificación", generator=True),
        Target(FramePreprocessor, "process", "preprocesado"),
        *(Target(detector, "load", MODEL_LOAD_STAGE) for detector in (PlayerDetector, RfDetrPlayerDetector)),
        *(Target(detector, "detect", "detección (modelo)") for detector in (PlayerDetector, RfDetrPlayerDetector)),
        Target(MultiObjectTracker, "update", "seguimiento"),
        Target(match_court, "calibrate_video", CALIBRATION_STAGE),
        Target(match_court, "follow", "cámara (seguirla)"),
        *(Target(court, "tracks_to_court", "pista (posiciones)") for court in (CourtCoordinateTransformer, SeenCourt)),
        Target(SignalDerivator, "update", "señales"),
        Target(TrackExporter, "export_json", "exportación"),
        Target(TrackExporter, "export_csv", "exportación"),
    ]


def _config(clip: BenchClip, args: argparse.Namespace) -> Phase1Config:
    """Without the hosted model that the environment may set: it would run instead of the detector asked for."""
    return get_config().model_copy(update={
        "roboflow_model_id": None, "target_fps": clip.fps, "model_path": args.model, "device": args.device,
        "detector_backend": args.backend, "rfdetr_size": args.rfdetr_size})


def _run_pipeline(clip: BenchClip, args: argparse.Namespace, tmp: Path) -> float:
    """One full pipeline run of *clip*; returns its wall time."""
    from playreveal.pipeline.phase1 import Phase1Pipeline

    start = time.perf_counter()
    result = Phase1Pipeline(_config(clip, args)).run(args.bench_dir / CLIPS_SUBDIR / clip.file, output_dir=tmp / clip.id)
    if not result.success:
        raise SystemExit(f"FALLO {clip.id}: {'; '.join(result.errors) or 'pipeline failed'}")
    return time.perf_counter() - start


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "desconocido"


def _measure(clips: list[BenchClip], args: argparse.Namespace) -> ProfileRun:
    import torch

    cuda = args.device.startswith("cuda") and torch.cuda.is_available()
    sync = torch.cuda.synchronize if cuda else None
    environment = {
        "Commit": _commit(), "GPU": torch.cuda.get_device_name(0) if cuda else "sin CUDA (CPU)",
        "PyTorch": f"{torch.__version__} (CUDA {torch.version.cuda})",
        "Modelo": Path(args.model).name if args.backend == "yolo" else f"RF-DETR {args.rfdetr_size}",
        "Fotogramas procesados a": f"{get_config().target_frame_size[0]}×{get_config().target_frame_size[1]}",
        "Clips": ", ".join(c.id for c in clips),
    }
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        print(f"calentamiento (sin medir): {clips[0].id}")
        _run_pipeline(clips[0], args, work)
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        profiles: list[ClipProfile] = []
        with GpuSampler() as gpu:
            for clip in tqdm(clips, desc="perfilado", unit="clip"):
                timer = StageTimer(sync=sync)
                with instrument(timer, _targets()):
                    wall = _run_pipeline(clip, args, work)
                profiles.append(ClipProfile(clip.id, clip.frames, clip.fps, wall, dict(timer.seconds)))
        python = None
        if not args.sin_python:
            longest = max(clips, key=lambda c: c.frames)
            print(f"cuota de Python (cProfile, {longest.id})…")
            profile = cProfile.Profile()
            profile.enable()
            try:
                _run_pipeline(longest, args, work)
            finally:
                profile.disable()
            python = python_share(pstats.Stats(profile))
    return ProfileRun(
        clips=profiles, gpu_util=gpu.samples,
        vram_peak_alloc_mb=torch.cuda.max_memory_allocated() / 2**20 if cuda else None,
        vram_peak_reserved_mb=torch.cuda.max_memory_reserved() / 2**20 if cuda else None,
        python=python, environment=environment)


def _parser() -> argparse.ArgumentParser:
    cfg = get_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bench-dir", type=Path, default=cfg.bench_dir)
    parser.add_argument("--manifest", type=Path, default=cfg.bench_manifest_path)
    parser.add_argument("--model", type=Path, default=cfg.model_path)
    parser.add_argument("--device", default=cfg.device)
    parser.add_argument("--backend", choices=["yolo", "rfdetr"], default=cfg.detector_backend)
    parser.add_argument("--rfdetr-size", choices=["nano", "small", "base", "medium", "large"], default=cfg.rfdetr_size)
    parser.add_argument("--clips", nargs="*", default=[], help="clip ids (default: every clip of the manifest)")
    parser.add_argument("--out", type=Path, default=None, help="report (default: docs/evaluaciones/AAAA-MM-DD_perfilado.md)")
    parser.add_argument("--sin-python", action="store_true", help="skip the cProfile pass")
    return parser


def main(argv: list[str] | None = None, measure: Measure = _measure) -> int:
    make_output_safe()
    args = _parser().parse_args(argv)
    manifest = load_manifest(args.manifest)
    clips = [manifest.get(c) for c in args.clips] or list(manifest.clips)
    if not clips:
        print("FALLO: el manifiesto no tiene clips")
        return 1
    run = measure(clips, args)
    today = date.today().isoformat()
    budget = EvaluationConfig()
    out = args.out or Path(__file__).resolve().parents[1] / "docs" / "evaluaciones" / f"{today}_perfilado.md"
    command = ".venv\\Scripts\\python.exe scripts/profile_pipeline.py " + " ".join(argv or sys.argv[1:])
    out.write_text(profile_report(run, date=today, command=command.strip(), target_factor=budget.budget_realtime_factor,
                                  game_minutes=budget.budget_game_minutes, python_alert=budget.python_share_alert),
                   encoding="utf-8")
    print(f"informe: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
