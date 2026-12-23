"""DeepSportRadar -> training data for the court line model (#174): masks of the 7 line classes, exact
from each calibration, for the original pictures and for synthetic camera poses (court_synthetic.py).

    python scripts/deepsport_court_dataset.py data/external/deepsport data/court_dataset \
        [--synthetic 4] [--held-out KS-FR-NANTES,KS-FR-POITIERS] [--width 960]

Held-out arenas go to ``test/`` (originals only), the rest to ``train/``, each in ``<arena>/{images,masks}``.
Split by arena: no arena is in both.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from playreveal.court.court_lines import draw_line_classes, homography_projector  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling helpers, also when loaded by path
from console_output import make_output_safe  # noqa: E402
from court_synthetic import random_view  # noqa: E402
from deepsport import DeepSportView, iter_views, projector  # noqa: E402

LINE_THICKNESS_PX = 3

Sample = tuple[np.ndarray, np.ndarray]  # picture and mask


def _original(view: DeepSportView, image: np.ndarray, width: int) -> Sample:
    import cv2  # noqa: PLC0415 (lazy)

    scale = width / image.shape[1]
    small = cv2.resize(image, (width, round(image.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    return small, draw_line_classes(np.zeros(small.shape[:2], np.uint8), projector(view, scale), LINE_THICKNESS_PX)


def _synthetic(view: DeepSportView, image: np.ndarray, width: int, rng: np.random.Generator) -> Sample | None:
    import cv2  # noqa: PLC0415 (lazy)

    size = (width, round(width * 8 / 15 / 32) * 32)  # 960 -> 960 × 512
    synthetic = random_view(view, rng, size)
    if synthetic is None:
        return None
    undistorted = cv2.undistort(image, view.K, view.kc)
    out = cv2.warpPerspective(undistorted, synthetic.warp, size, borderValue=(114, 114, 114))
    covered = cv2.warpPerspective(np.full(undistorted.shape[:2], 255, np.uint8), synthetic.warp, size) > 0
    mask = draw_line_classes(np.zeros(size[::-1], np.uint8), homography_projector(synthetic.court_to_image), LINE_THICKNESS_PX)
    mask[~covered] = 0  # no label where the source picture has no content
    return out, mask


def _write(folder: Path, name: str, sample: Sample) -> None:
    import cv2  # noqa: PLC0415 (lazy)

    image, mask = sample
    for sub in ("images", "masks"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / "images" / f"{name}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(folder / "masks" / f"{name}.png"), mask)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="DeepSportRadar root (one folder per arena)")
    parser.add_argument("out", type=Path)
    parser.add_argument("--synthetic", type=int, default=4, help="synthetic poses per training picture")
    parser.add_argument("--held-out", default="KS-FR-NANTES,KS-FR-POITIERS", help="test arenas, comma-separated")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> int:
    make_output_safe()
    import cv2  # noqa: PLC0415 (lazy)
    from tqdm import tqdm  # noqa: PLC0415 (lazy)

    args = _parser().parse_args(argv)
    if args.out.exists() and any(args.out.iterdir()):
        print(f"ERROR: {args.out} is not empty; write to a new folder (pictures of an earlier split would "
              "stay in train and leak the held-out arenas into training)")
        return 1
    held_out = set(filter(None, args.held_out.split(",")))
    rng = np.random.default_rng(args.seed)
    held = 0
    for view in tqdm(list(iter_views(args.source)), desc="pictures"):
        image = cv2.imread(str(view.image_path))
        split = "test" if view.arena in held_out else "train"
        folder = args.out / split / view.arena
        _write(folder, f"{view.stem}_orig", _original(view, image, args.width))
        if split == "test":
            held += 1
            continue
        for k in range(args.synthetic):
            sample = _synthetic(view, image, args.width, rng)
            if sample is not None:
                _write(folder, f"{view.stem}_s{k}", sample)
    print(f"{held} test pictures; data in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
