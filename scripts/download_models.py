"""Download YOLOv8 dataset from Roboflow and fine-tune to produce basketball.pt.

Usage (Roboflow download):
    python scripts/download_models.py [--epochs N] [--output models/basketball_ball.pt]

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

_POLL_INTERVAL_S = 10
_POLL_MAX_ATTEMPTS = 60  # 10 min


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download basketball model from Roboflow")
    parser.add_argument("--epochs", type=int, default=30, help="Fine-tune epochs (default 30)")
    parser.add_argument("--batch", type=int, default=16, help="Training batch size (default 16)")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size (default 640)")
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_PATH,
        help=f"Destination .pt file (default: {OUTPUT_PATH})",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Only download dataset, skip fine-tuning",
    )
    parser.add_argument(
        "--data-zip",
        type=Path,
        default=None,
        metavar="ZIP",
        help="Path to a locally downloaded Roboflow YOLOv8 export ZIP (skips download)",
    )
    parser.add_argument(
        "--data-yaml",
        type=Path,
        default=None,
        metavar="YAML",
        help="Path to an already-extracted data.yaml (skips download and extraction)",
    )
    return parser.parse_args()


def _get_latest_version(api_key: str, workspace: str, project_slug: str) -> int | None:
    """Return the highest published version number, or None if no versions exist."""
    import requests

    resp = requests.get(
        f"https://api.roboflow.com/{workspace}/{project_slug}",
        params={"api_key": api_key},
        timeout=30,
    )
    if resp.status_code != 200:
        return None
    data = resp.json()
    versions = data.get("project", {}).get("versions", 0)
    return int(versions) if versions else None


def _generate_version(api_key: str, workspace: str, project_slug: str) -> int:  # noqa: C901 (legacy YOLOv8 flow, replaced by the RF-DETR one in phase 2)
    """Generate a new YOLOv8 dataset version via the Roboflow API.

    Applies auto-orient + 640×640 resize preprocessing and horizontal-flip
    augmentation. Polls until the version is ready.
    """
    import time

    import requests

    print("No published versions found. Generating dataset version via Roboflow API…")
    gen_resp = requests.post(
        f"https://api.roboflow.com/{workspace}/{project_slug}/versions",
        params={"api_key": api_key},
        json={
            "preprocessing": {
                "auto-orient": True,
                "resize": {"format": "Stretch to", "width": 640, "height": 640},
            },
            "augmentation": {
                "outputs": 3,
                "flip": {"horizontal": True},
                "blur": {"pixels": 1.5},
                "brightness": {"brighten": True, "darken": False, "percent": 25},
            },
            "exports": ["YOLOv8"],
            "splitMethod": "Stratified",
            "targetSplit": {"train": 0.7, "val": 0.2, "test": 0.1},
        },
        timeout=30,
    )
    if gen_resp.status_code not in (200, 201):
        print(f"  API response ({gen_resp.status_code}): {gen_resp.text[:400]}")
        sys.exit(
            "ERROR: Could not generate a dataset version automatically.\n"
            "Please generate a version manually in the Roboflow UI "
            "(Versions tab → Generate New Version), then re-run this script."
        )

    gen_data = gen_resp.json()
    print(f"  Generation API response: {gen_data}")

    # Extract version number from various response shapes Roboflow may return.
    version_num: int | None = None
    for key in ("version", "id", "versionId"):
        val = gen_data.get(key)
        if val is None:
            continue
        if isinstance(val, dict):
            inner = val.get("id") or val.get("version")
            if inner is not None:
                candidate = str(inner).split("/")[-1]
                if candidate.isdigit():
                    version_num = int(candidate)
                    break
        else:
            candidate = str(val).split("/")[-1]
            if candidate.isdigit():
                version_num = int(candidate)
                break

    if version_num is None:
        # Last-resort: re-query project after a short delay and take highest version
        time.sleep(5)
        version_num = _get_latest_version(api_key, workspace, project_slug)

    if not version_num:
        sys.exit(
            "ERROR: Version generation request accepted but could not determine version id.\n"
            "Check app.roboflow.com to see if the version was created, then set "
            "ROBOFLOW_VERSION=<n> in .env and re-run."
        )

    print(f"  Generation started (v{version_num}). Polling until ready…")
    for attempt in range(1, _POLL_MAX_ATTEMPTS + 1):
        time.sleep(_POLL_INTERVAL_S)
        status_resp = requests.get(
            f"https://api.roboflow.com/{workspace}/{project_slug}/{version_num}",
            params={"api_key": api_key},
            timeout=30,
        )
        if status_resp.status_code != 200:
            continue
        status = status_resp.json().get("version", {}).get("processing", "generating")
        print(f"  [{attempt}/{_POLL_MAX_ATTEMPTS}] status={status}")
        if status not in ("generating", "pending", "queued"):
            break
    else:
        sys.exit("ERROR: Version generation timed out after 10 min. Try again later.")

    print(f"  Dataset version v{version_num} ready.")
    return version_num

    print(f"  Dataset version v{version_num} ready.")
    return version_num


def _extract_local_zip(zip_path: Path) -> Path:
    """Extract a locally downloaded Roboflow YOLOv8 ZIP and return the data.yaml path."""
    import zipfile

    dest = MODELS_DIR / "roboflow_dataset"
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {zip_path} → {dest}…")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest)
        print(f"Extracted {len(zf.namelist())} files.")
    candidates = list(dest.rglob("data.yaml"))
    if not candidates:
        sys.exit(f"ERROR: data.yaml not found after extraction in {dest}")
    return candidates[0]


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


def _resolve_split_path(base: Path, rel: str) -> Path | None:
    """Resolve a split path, falling back to a direct child search if the relative path is wrong."""
    candidate = (base / Path(rel)).resolve()
    if candidate.exists():
        return candidate
    # Roboflow sometimes uses ../split/images when the actual dir is base/split/images
    split_name = Path(rel).parts[-2] if len(Path(rel).parts) >= 2 else Path(rel).stem
    fallback = (base / split_name / "images").resolve()
    if fallback.exists():
        return fallback
    return None


def _prepare_data_yaml(data_yaml: Path) -> Path:
    """Return a patched data.yaml with absolute paths and train used for missing val/test."""
    import yaml  # pyyaml is a transitive dep of ultralytics

    with open(data_yaml) as f:
        cfg = yaml.safe_load(f)

    base = data_yaml.parent
    train_abs_path = _resolve_split_path(base, cfg["train"])
    if not train_abs_path:
        sys.exit(f"ERROR: Cannot locate train images. Expected near {base / cfg['train']}")
    train_abs = str(train_abs_path)

    val_path = _resolve_split_path(base, cfg["val"]) if cfg.get("val") else None
    test_path = _resolve_split_path(base, cfg["test"]) if cfg.get("test") else None

    cfg["train"] = train_abs
    cfg["val"] = str(val_path) if val_path else train_abs
    if test_path:
        cfg["test"] = str(test_path)
    else:
        cfg.pop("test", None)

    patched = data_yaml.parent / "data_patched.yaml"
    with open(patched, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)
    print(f"Patched data.yaml written: {patched}")
    print(f"  train → {cfg['train']}")
    print(f"  val   → {cfg['val']}")
    return patched


def train(data_yaml: Path, epochs: int, batch: int, imgsz: int, device: str = "0") -> Path:
    try:
        from ultralytics import YOLO  # type: ignore[import-untyped]
    except ImportError:
        sys.exit("ERROR: ultralytics not installed. Run: pip install ultralytics")

    import platform

    data_yaml = _prepare_data_yaml(data_yaml)

    # workers=0 avoids MemoryError in DataLoader worker processes on Windows
    workers = 0 if platform.system() == "Windows" else 4

    print(f"\nFine-tuning yolov8n.pt for {epochs} epochs on device={device} (workers={workers})…\n")

    model = YOLO("yolov8n.pt")
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        device=device,
        workers=workers,
        project=str(MODELS_DIR / "runs"),
        name="basketball",
        exist_ok=True,
        verbose=True,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if not best_pt.exists():
        # Fallback to last.pt
        best_pt = Path(results.save_dir) / "weights" / "last.pt"

    if not best_pt.exists():
        sys.exit(f"ERROR: training finished but no weights found in {results.save_dir}")

    return best_pt


def main() -> None:  # noqa: C901
    args = parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    output_path: Path = args.output

    # --- Local dataset modes (bypass Roboflow entirely) -------------------
    if args.data_yaml:
        data_yaml = args.data_yaml.resolve()
        if not data_yaml.exists():
            sys.exit(f"ERROR: --data-yaml path does not exist: {data_yaml}")
        print(f"Using local data.yaml: {data_yaml}")
    elif args.data_zip:
        zip_path = args.data_zip.resolve()
        if not zip_path.exists():
            sys.exit(f"ERROR: --data-zip path does not exist: {zip_path}")
        data_yaml = _extract_local_zip(zip_path)
        print(f"Extracted data.yaml: {data_yaml}")
    else:
        # --- Roboflow download mode ----------------------------------------
        api_key = os.getenv("ROBOFLOW_API_KEY")
        project_slug = os.getenv("ROBOFLOW_PROJECT", "basketball-players-fy4c2-vfsuv")
        workspace = os.getenv("ROBOFLOW_WORKSPACE", "projects-qphkw")
        version_env = os.getenv("ROBOFLOW_VERSION")

        if not api_key:
            sys.exit(
                "ERROR: no local dataset provided and ROBOFLOW_API_KEY not set.\n"
                "Either:\n"
                "  1. Export the dataset from Roboflow UI as YOLOv8 ZIP and use:\n"
                "       --data-zip path/to/export.zip\n"
                "  2. Set ROBOFLOW_API_KEY in .env for automatic download."
            )

        # Resolve version: env var → auto-detect latest → generate new
        if version_env:
            version = int(version_env)
            print(f"Using ROBOFLOW_VERSION={version} from environment.")
        else:
            detected = _get_latest_version(api_key, workspace, project_slug)
            if detected:
                version = detected
                print(f"Detected latest published version: v{version}")
            else:
                version = _generate_version(api_key, workspace, project_slug)

        data_yaml = download_dataset(api_key, workspace, project_slug, version)

    if args.skip_train:
        print("\n--skip-train set. Dataset ready but no fine-tuning performed.")
        print(f"data.yaml: {data_yaml}")
        print(f"To train manually: yolo train model=yolov8n.pt data={data_yaml} epochs=30")
        return

    import torch

    device = "0" if torch.cuda.is_available() else "cpu"
    print(f"Training device: {'GPU (' + torch.cuda.get_device_name(0) + ')' if device == '0' else 'CPU'}")
    best_pt = train(data_yaml, epochs=args.epochs, batch=args.batch, imgsz=args.imgsz, device=device)

    shutil.copy2(best_pt, output_path)
    print(f"\nWeights saved to: {output_path}")

    # Print class names from the trained model
    try:
        from ultralytics import YOLO  # type: ignore[import-untyped]

        model = YOLO(str(output_path))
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

