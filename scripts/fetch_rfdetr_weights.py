"""Download the RF-DETR checkpoint of the default detector (or of another size), on purpose (never during a run, #108).

    python scripts/fetch_rfdetr_weights.py [--size small] [--weights-dir DIR]

It is a step of the installation (docs/OPERATIONS.md): RF-DETR downloads its COCO checkpoint the first
time a model is built; this builds it once so that the analyses, which refuse to download, find it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from playreveal.config import get_config  # noqa: E402
from playreveal.detection.rfdetr_detector import RFDETR_WEIGHTS  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling helpers, also when loaded by path
from console_output import make_output_safe  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    make_output_safe()
    cfg = get_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", choices=sorted(RFDETR_WEIGHTS), default=cfg.rfdetr_size)
    parser.add_argument("--weights-dir", type=Path, default=cfg.rfdetr_weights_dir)
    args = parser.parse_args(argv)
    target = args.weights_dir / RFDETR_WEIGHTS[args.size]
    if target.is_file():
        print(f"{target} ya existe")
        return 0
    args.weights_dir.mkdir(parents=True, exist_ok=True)
    import rfdetr

    getattr(rfdetr, f"RFDETR{args.size.capitalize()}")(pretrain_weights=str(target), device="cpu")
    print(f"{target}: {'descargado' if target.is_file() else 'NO se ha descargado'}")
    return 0 if target.is_file() else 1


if __name__ == "__main__":
    sys.exit(main())
