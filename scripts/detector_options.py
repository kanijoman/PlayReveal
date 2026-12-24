"""The detector that a measuring script runs: options shared by ``predict_pipeline.py`` and ``profile_pipeline.py``."""

from __future__ import annotations

import argparse
from pathlib import Path

from playreveal.config import Phase1Config


def add_detector_options(parser: argparse.ArgumentParser, cfg: Phase1Config) -> None:
    parser.add_argument("--backend", choices=["rfdetr", "yolo"], default=None,
                        help=f"detector family (default: {cfg.detector_backend}, or yolo with --model)")
    parser.add_argument("--model", type=Path, default=None, help="YOLO weights")
    parser.add_argument("--rfdetr-size", choices=["nano", "small", "base", "medium", "large"], default=cfg.rfdetr_size)
    parser.add_argument("--rfdetr-weights-dir", type=Path, default=cfg.rfdetr_weights_dir)
    parser.add_argument("--device", default=cfg.device)


def parse_with_detector(parser: argparse.ArgumentParser, cfg: Phase1Config, argv: list[str] | None) -> argparse.Namespace:
    """The arguments, with the detector settled: weights given with ``--model`` only fit YOLO, so they choose it, and
    asking for another one with them is an error instead of figures published under the wrong name."""
    args = parser.parse_args(argv)
    if args.model is not None and args.backend == "rfdetr":
        parser.error("--model son pesos de YOLO: no valen con --backend rfdetr (su tamaño va en --rfdetr-size)")
    args.backend = args.backend or ("yolo" if args.model is not None else cfg.detector_backend)
    args.model = args.model or cfg.model_path
    return args


def detector_settings(args: argparse.Namespace) -> dict[str, object]:
    """The part of the configuration that it sets, without the hosted model that the environment may name: it would
    run instead of the detector asked for."""
    return {
        "roboflow_model_id": None, "detector_backend": args.backend, "model_path": args.model, "device": args.device,
        "rfdetr_size": args.rfdetr_size, "rfdetr_weights_dir": args.rfdetr_weights_dir,
    }
