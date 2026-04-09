"""Download YOLOv8 dataset from Roboflow and fine-tune to produce basketball.pt.

Usage:
    python scripts/download_models.py [--epochs N]

Steps:
  1. Downloads the basketball dataset from Roboflow (YOLOv8 format).
  2. Fine-tunes yolov8n.pt for --epochs (default 30) on the dataset.
  3. Copies the best weights to models/basketball.pt.

Reads ROBOFLOW_API_KEY, ROBOFLOW_PROJECT, ROBOFLOW_VERSION, ROBOFLOW_WORKSPACE
from .env (or from environment variables already set in the shell).

Estimated time on CPU: ~25-40 min for 30 epochs on ~420 images.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

# Load .env from repo root if present
try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).parent.parent / ".env")
except ImportError:
    pass

REPO_ROOT = Path(__file__).parent.parent
MODELS_DIR = REPO_ROOT / "models"
OUTPUT_PATH = MODELS_DIR / "basketball.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download basketball model from Roboflow")
    parser.add_argument("--epochs", type=int, default=30, help="Fine-tune epochs (default 30)")
    parser.add_argument("--batch", type=int, default=16, help="Training batch size (default 16)")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size (default 640)")
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Only download dataset, skip fine-tuning",
    )
    return parser.parse_args()


def download_dataset(api_key: str, workspace: str, project_slug: str, version: int) -> Path:
    import io
    import zipfile

    import requests

    dest = REPO_ROOT / "models" / "roboflow_dataset"
    dest.mkdir(parents=True, exist_ok=True)

    print(f"Connecting to Roboflow (workspace={workspace}, project={project_slug}, v{version})…")

    # Request the export link from Roboflow
    resp = requests.get(
        f"https://api.roboflow.com/{workspace}/{project_slug}/{version}/yolov8",
        params={"api_key": api_key},
        timeout=30,
    )
    resp.raise_for_status()
    export_url = resp.json().get("export", {}).get("link")
    if not export_url:
        sys.exit(
            "ERROR: Roboflow did not return a download link. "
            "Make sure the YOLOv8 export exists for this version."
        )

    print("Downloading dataset zip from Roboflow…")
    dl = requests.get(export_url, timeout=120, stream=True)
    dl.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(dl.content)) as zf:
        zf.extractall(dest)
        print(f"Extracted {len(zf.namelist())} files to {dest}")

    candidates = list(dest.rglob("data.yaml"))
    if not candidates:
        sys.exit(f"ERROR: data.yaml not found after extraction in {dest}")
    data_yaml = candidates[0]
    print(f"Dataset ready. data.yaml: {data_yaml}")
    return data_yaml


def train(data_yaml: Path, epochs: int, batch: int, imgsz: int) -> Path:
    try:
        from ultralytics import YOLO  # type: ignore[import-untyped]
    except ImportError:
        sys.exit("ERROR: ultralytics not installed. Run: pip install ultralytics")

    print(f"\nFine-tuning yolov8n.pt for {epochs} epochs…")
    print("This takes ~25-40 min on CPU. Use --epochs 10 for a quick smoke test.\n")

    model = YOLO("yolov8n.pt")
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        project=str(MODELS_DIR / "runs"),
        name="basketball",
        exist_ok=True,
        verbose=False,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if not best_pt.exists():
        # Fallback to last.pt
        best_pt = Path(results.save_dir) / "weights" / "last.pt"

    if not best_pt.exists():
        sys.exit(f"ERROR: training finished but no weights found in {results.save_dir}")

    return best_pt


def main() -> None:
    args = parse_args()

    api_key = os.getenv("ROBOFLOW_API_KEY")
    project_slug = os.getenv("ROBOFLOW_PROJECT", "basketball-players-fy4c2-vfsuv")
    workspace = os.getenv("ROBOFLOW_WORKSPACE", "projects-qphkw")
    version = int(os.getenv("ROBOFLOW_VERSION", "7"))

    if not api_key:
        sys.exit(
            "ERROR: ROBOFLOW_API_KEY not set. "
            "Add it to .env or export it as an environment variable."
        )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    data_yaml = download_dataset(api_key, workspace, project_slug, version)

    if args.skip_train:
        print("\n--skip-train set. Dataset downloaded but no fine-tuning performed.")
        print(f"To train manually: yolo train model=yolov8n.pt data={data_yaml} epochs={args.epochs}")
        return

    best_pt = train(data_yaml, epochs=args.epochs, batch=args.batch, imgsz=args.imgsz)

    shutil.copy2(best_pt, OUTPUT_PATH)
    print(f"\nWeights saved to: {OUTPUT_PATH}")

    # Print class names from the trained model
    try:
        from ultralytics import YOLO  # type: ignore[import-untyped]

        model = YOLO(str(OUTPUT_PATH))
        print("\nModel class names:")
        for idx, name in model.names.items():
            print(f"  {idx}: {name}")
        print(
            "\nThe detector will map these automatically:\n"
            "  'Player'/'Ref' → PLAYER\n"
            "  'Ball'         → BALL\n"
            "  others         → ignored"
        )
    except Exception:
        pass


if __name__ == "__main__":
    main()

