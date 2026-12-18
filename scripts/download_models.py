"""Download YOLOv8 dataset from Roboflow and fine-tune to produce basketball.pt.

Usage (Roboflow download):
    python scripts/download_models.py [--epochs N] [--output models/basketball.pt]

Usage (local dataset — skips Roboflow entirely):
    python scripts/download_models.py --data-zip path/to/export.zip [--output ...]
    python scripts/download_models.py --data-yaml path/to/data.yaml [--output ...]

Steps:
  1. Downloads the basketball dataset from Roboflow (YOLOv8 format).
  2. Fine-tunes yolov8n.pt for --epochs (default 30) on the dataset.
  3. Copies the best weights to the --output path.

Reads ROBOFLOW_API_KEY, ROBOFLOW_PROJECT, ROBOFLOW_VERSION, ROBOFLOW_WORKSPACE
from .env (or from environment variables already set in the shell).

Estimated time on CPU: ~25-40 min for 30 epochs on ~420 images.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

# Load .env from repo root if present
try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).parent.parent / ".env")
except ImportError:
    pass

import roboflow_api  # noqa: E402  (scripts/ is on sys.path when this file runs as a script)
import yolo_dataset  # noqa: E402
import yolo_train  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling helpers, also when loaded by path
from console_output import make_output_safe  # noqa: E402

REPO_ROOT = Path(__file__).parent.parent
MODELS_DIR = REPO_ROOT / "models"
OUTPUT_PATH = MODELS_DIR / "basketball.pt"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download basketball model from Roboflow")
    parser.add_argument("--epochs", type=int, default=30, help="Fine-tune epochs (default 30)")
    parser.add_argument("--batch", type=int, default=16, help="Training batch size (default 16)")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size (default 640)")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH, help=f"Destination .pt file (default: {OUTPUT_PATH})")
    parser.add_argument("--skip-train", action="store_true", help="Only download dataset, skip fine-tuning")
    parser.add_argument("--data-zip", type=Path, metavar="ZIP", help="A locally downloaded Roboflow YOLOv8 export ZIP (skips download)")
    parser.add_argument("--data-yaml", type=Path, metavar="YAML", help="An already-extracted data.yaml (skips download and extraction)")
    return parser.parse_args(argv)


def _roboflow_dataset() -> Path:
    """Download the dataset of the configured Roboflow project (key, project and version from the env)."""
    api_key = os.getenv("ROBOFLOW_API_KEY")
    project = os.getenv("ROBOFLOW_PROJECT", "basketball-players-fy4c2-vfsuv")
    workspace = os.getenv("ROBOFLOW_WORKSPACE", "projects-qphkw")
    if not api_key:
        sys.exit(
            "ERROR: no local dataset provided and ROBOFLOW_API_KEY not set.\nEither:\n"
            "  1. Export the dataset from Roboflow UI as YOLOv8 ZIP and use:\n"
            "       --data-zip path/to/export.zip\n"
            "  2. Set ROBOFLOW_API_KEY in .env for automatic download."
        )
    if os.getenv("ROBOFLOW_VERSION"):
        version = int(os.environ["ROBOFLOW_VERSION"])
        print(f"Using ROBOFLOW_VERSION={version} from environment.")
    else:
        latest = roboflow_api.get_latest_version(api_key, workspace, project)
        if latest:
            print(f"Detected latest published version: v{latest}")
        version = latest or roboflow_api.generate_version(api_key, workspace, project)
    print(f"Connecting to Roboflow (workspace={workspace}, project={project}, v{version})…")
    link = roboflow_api.export_link(api_key, workspace, project, version)
    archive = MODELS_DIR / "roboflow_dataset.zip"
    yolo_dataset.download_zip(link, archive)
    return yolo_dataset.extract_dataset(archive, MODELS_DIR / "roboflow_dataset")


def _dataset(args: argparse.Namespace) -> Path:
    """The data.yaml to train on: a local one, a local zip, or Roboflow's."""
    if args.data_yaml:
        data_yaml = args.data_yaml.resolve()
        if not data_yaml.exists():
            sys.exit(f"ERROR: --data-yaml path does not exist: {data_yaml}")
        return data_yaml
    if args.data_zip:
        zip_path = args.data_zip.resolve()
        if not zip_path.exists():
            sys.exit(f"ERROR: --data-zip path does not exist: {zip_path}")
        return yolo_dataset.extract_dataset(zip_path, MODELS_DIR / "roboflow_dataset")
    return _roboflow_dataset()


def _print_classes(weights: Path) -> None:
    try:
        from ultralytics import YOLO  # type: ignore[import-untyped]  # noqa: PLC0415

        names = YOLO(str(weights)).names
    except Exception:  # noqa: BLE001 - informative only
        return
    print("\nModel class names:")
    for idx, name in names.items():
        print(f"  {idx}: {name}")
    print("\nThe detector will map these automatically:\n  'Player'/'Ref' → PLAYER\n  'Ball' → BALL\n  others → ignored")


def main(argv: Sequence[str] | None = None) -> None:
    make_output_safe()
    args = parse_args(argv)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        data_yaml = _dataset(args)
        if args.skip_train:
            print(f"\n--skip-train set. Dataset ready, no fine-tuning.\ndata.yaml: {data_yaml}")
            print(f"To train manually: yolo train model=yolov8n.pt data={data_yaml} epochs=30")
            return
        import torch  # noqa: PLC0415 (lazy)

        device = "0" if torch.cuda.is_available() else "cpu"
        print(f"Training device: {'GPU (' + torch.cuda.get_device_name(0) + ')' if device == '0' else 'CPU'}")
        best = yolo_train.train(
            yolo_dataset.patch_data_yaml(data_yaml), epochs=args.epochs, batch=args.batch,
            imgsz=args.imgsz, device=device, runs_dir=MODELS_DIR / "runs",
        )
    except (roboflow_api.RoboflowError, yolo_dataset.DatasetError) as exc:
        sys.exit(f"ERROR: {exc}")
    shutil.copy2(best, args.output)
    print(f"\nWeights saved to: {args.output}")
    _print_classes(args.output)


if __name__ == "__main__":
    main()
