"""Train the court keypoint model (#174): YOLOv8n-pose on the 25 FIBA landmarks.

    python scripts/train_court_keypoints.py data/court_dataset [--epochs 30] [--install]

Data from deepsport_court_dataset.py: every ``train/<arena>`` picture, validated on the first held-out
arena. The settings are those of experiment D (#170): 960 px, no mosaic (it cuts the court apart), strong
colour jitter, scale 0.5, translate 0.1, horizontal flip with the landmarks mirrored along the length.
``--install`` copies the weights to CourtModelsConfig.keypoint_weights. Ultralytics is AGPL (DECISIONS:
licences no longer decide, 21/12/2026).
"""

from __future__ import annotations

import argparse
import platform
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from playreveal.config import CourtModelsConfig  # noqa: E402
from playreveal.court.landmarks import COURT_LANDMARKS  # noqa: E402
from playreveal.court.models import COURT_LENGTH_M  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling helpers, also when loaded by path
from console_output import make_output_safe  # noqa: E402

TRAIN_SETTINGS = {
    "imgsz": 960, "batch": 8, "mosaic": 0.0, "hsv_h": 0.2, "hsv_s": 0.8, "hsv_v": 0.5, "degrees": 0.0,
    "scale": 0.5, "translate": 0.1, "fliplr": 0.5, "seed": 0, "patience": 0, "plots": False,
}


def flip_index() -> list[int]:
    """For each landmark, the index of its mirror image along the length (x -> 28 - x)."""
    coords = [(lm.x_m, lm.y_m) for lm in COURT_LANDMARKS]
    return [next(j for j, (x2, y2) in enumerate(coords) if abs(x2 - (COURT_LENGTH_M - x)) < 1e-6 and abs(y2 - y) < 1e-6)
            for x, y in coords]


def write_dataset_yaml(folder: Path, train_images: list[str], val_dir: Path) -> Path:
    """Ultralytics dataset file (and the list of training pictures it points to). Every path is
    absolute: Ultralytics joins relative ones to the folder of the YAML, not to the working folder."""
    import yaml  # noqa: PLC0415 (lazy)

    listing = (folder / "train.txt").resolve()
    listing.write_text("\n".join(str(Path(p).resolve()) for p in train_images) + "\n", encoding="utf-8")
    spec = {"train": str(listing), "val": str(val_dir.resolve()), "kpt_shape": [len(COURT_LANDMARKS), 3],
            "flip_idx": flip_index(), "names": {0: "court"}}
    path = folder / "court_keypoints.yaml"
    path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    return path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data", type=Path, help="output folder of deepsport_court_dataset.py")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--runs", type=Path, default=Path("models/runs"))
    parser.add_argument("--name", default="court_keypoints")
    parser.add_argument("--install", action="store_true", help="copy the weights to the configured path")
    return parser


def main(argv: list[str] | None = None) -> int:
    make_output_safe()
    args = _parser().parse_args(argv)
    from ultralytics import YOLO  # type: ignore[attr-defined]  # noqa: PLC0415 (lazy, heavy)

    images = sorted(str(p) for p in (args.data / "train").glob("*/images/*.jpg"))
    held_out = sorted(p for p in (args.data / "test").iterdir() if p.is_dir())
    if not images or not held_out:
        print("ERROR: no training pictures or no held-out arena under", args.data)
        return 1
    run = args.runs / args.name
    run.mkdir(parents=True, exist_ok=True)
    data_yaml = write_dataset_yaml(run, images, held_out[0] / "images")
    workers = 0 if platform.system() == "Windows" else 4  # Windows DataLoader workers deadlock (OPERATIONS)
    print(f"{len(images)} training pictures, validation on {held_out[0].name}")
    YOLO("yolov8n-pose.pt").train(data=str(data_yaml), epochs=args.epochs, workers=workers, project=str(args.runs),
                                  name=args.name, exist_ok=True, **TRAIN_SETTINGS)
    weights = run / "weights" / "last.pt"
    if args.install:
        target = CourtModelsConfig().keypoint_weights
        shutil.copy(weights, target)
        print("installed", target)
    print("weights:", weights)
    return 0


if __name__ == "__main__":
    sys.exit(main())
