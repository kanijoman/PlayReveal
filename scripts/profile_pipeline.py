"""Profile the current pipeline per stage on the bench clips (issue #62).

    python scripts/profile_pipeline.py --model yolov8n.pt [--clips id ...] [--out report.md] [--sin-python]

Measures, without touching the pipeline's code, wall time per stage (find the court, decode, grey pictures, preprocess,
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
from collections.abc import Callable, Iterator
from contextlib import contextmanager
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
from detector_options import add_detector_options, detector_settings, parse_with_detector  # noqa: E402

Measure = Callable[[list[BenchClip], argparse.Namespace], ProfileRun]


def _targets() -> list[Target]:
    """The stages of Phase1Pipeline, as (class or module, function, stage name)."""
    from playreveal.court.coordinates import VideoCourt
    from playreveal.detection.detector import Detector
    from playreveal.detection.rfdetr_detector import RfDetrPlayerDetector
    from playreveal.detection.yolo_detector import PlayerDetector
    from playreveal.export.track_exporter import TrackExporter
    from playreveal.ingestion.preprocessor import FramePreprocessor
    from playreveal.ingestion.video_reader import VideoReader
    from playreveal.pipeline import match_camera, phase1, timeline, watching

    return [
        Target(VideoReader, "frames", "decodificación", generator=True),
        Target(watching, "grey_picture", "imagen en gris"),
        Target(FramePreprocessor, "process", "preprocesado"),
        *(Target(detector, "load", MODEL_LOAD_STAGE) for detector in (PlayerDetector, RfDetrPlayerDetector)),
        Target(Detector, "detect_batch", "detección (modelo)"),
        Target(phase1, "follow_everyone", "seguimiento"),
        Target(match_camera, "calibrate_video", CALIBRATION_STAGE),
        Target(watching, "follow", "cámara (seguirla)"),
        Target(watching, "ahead", "espera a otra etapa", generator=True),
        Target(VideoCourt, "places", "pista (posiciones)"),
        *(Target(timeline, step, "señales") for step in ("enrich_video", "clean_records", "close_pairs")),
        *(Target(TrackExporter, step, "exportación") for step in ("export_timeline", "export_csv", "export_summary")),
    ]


@contextmanager
def _in_a_row() -> Iterator[None]:
    """Reading, detecting and following the camera one after the other: cProfile only sees the thread where it is turned on."""
    from playreveal.pipeline import watching

    overlapped, watching.ahead = watching.ahead, lambda items, depth: items  # type: ignore[assignment]
    try:
        yield
    finally:
        watching.ahead = overlapped


def _config(clip: BenchClip, args: argparse.Namespace) -> Phase1Config:
    return get_config().model_copy(update={"target_fps": clip.fps, **detector_settings(args)})


def _run_pipeline(clip: BenchClip, args: argparse.Namespace, tmp: Path) -> float:
    """One full pipeline run of *clip*; returns its wall time."""
    from playreveal.pipeline.phase1 import Phase1Pipeline

    start = time.perf_counter()
    result = Phase1Pipeline(_config(clip, args)).run(
        args.bench_dir / CLIPS_SUBDIR / clip.file, output_dir=tmp / clip.id, resume=False)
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
                timer = StageTimer()
                with instrument(timer, _targets()):
                    wall = _run_pipeline(clip, args, work)
                profiles.append(ClipProfile(clip.id, clip.frames, clip.fps, wall, dict(timer.seconds), timer.covered))
        python = None
        if not args.sin_python:
            longest = max(clips, key=lambda c: c.frames)
            print(f"cuota de Python (cProfile, {longest.id})…")
            profile = cProfile.Profile()
            with _in_a_row():
                profile.runcall(_run_pipeline, longest, args, work)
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
    add_detector_options(parser, cfg)
    parser.add_argument("--clips", nargs="*", default=[], help="clip ids (default: every clip of the manifest)")
    parser.add_argument("--out", type=Path, default=None, help="report (default: docs/evaluaciones/AAAA-MM-DD_perfilado.md)")
    parser.add_argument("--sin-python", action="store_true", help="skip the cProfile pass")
    return parser


def main(argv: list[str] | None = None, measure: Measure = _measure) -> int:
    make_output_safe()
    args = parse_with_detector(_parser(), get_config(), argv)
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
