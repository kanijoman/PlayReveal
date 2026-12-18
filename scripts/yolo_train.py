"""Fine-tune ``yolov8n.pt`` on a YOLOv8 dataset (used by ``download_models.py``).

Ultralytics is AGPL: training is for experimenting, not the shipped product (docs/DECISIONS.md).
"""

from __future__ import annotations

import platform
import sys
from pathlib import Path


def train(data_yaml: Path, *, epochs: int, batch: int, imgsz: int, device: str, runs_dir: Path) -> Path:
    """Train and return the best weights (``last.pt`` if there is no ``best.pt``)."""
    try:
        from ultralytics import YOLO  # type: ignore[import-untyped]  # noqa: PLC0415
    except ImportError:
        sys.exit("ERROR: ultralytics not installed. Run: pip install ultralytics")

    workers = 0 if platform.system() == "Windows" else 4  # 0 avoids a MemoryError in Windows DataLoader workers
    print(f"\nFine-tuning yolov8n.pt for {epochs} epochs on device={device} (workers={workers})…\n")
    results = YOLO("yolov8n.pt").train(
        data=str(data_yaml), epochs=epochs, batch=batch, imgsz=imgsz, device=device, workers=workers,
        project=str(runs_dir), name="basketball", exist_ok=True, verbose=True,
    )
    weights = Path(results.save_dir) / "weights"
    for name in ("best.pt", "last.pt"):
        if (weights / name).exists():
            return weights / name
    sys.exit(f"ERROR: training finished but no weights found in {results.save_dir}")
