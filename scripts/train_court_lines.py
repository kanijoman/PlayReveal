"""Train the court line model (#174): U-Net ResNet34 over the 7 line classes + background.

    python scripts/train_court_lines.py data/court_dataset [--epochs 25] [--install]

Data from deepsport_court_dataset.py: ``train/<arena>/{images,masks}``, validated (mean IoU of the line
classes) on the first held-out arena. Cross-entropy (background weighted down) plus Dice, because the
lines are a few pixels of each picture; random scale, crop, horizontal flip (the classes have no side)
and colour jitter (floors and lights differ from arena to arena). Lab run (#170): 25 epochs, 55 min on
an RTX 5070 Laptop, mean IoU 0.69 on Nantes. ``--install`` copies the weights to
CourtModelsConfig.line_weights.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from playreveal.config import CourtModelsConfig  # noqa: E402
from playreveal.court.court_lines import LINE_CLASSES  # noqa: E402
from playreveal.court.court_models import PAD_GREY, build_line_network, line_input  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling helpers, also when loaded by path
from console_output import make_output_safe  # noqa: E402

CROP = (512, 960)  # rows, columns: multiples of 32
SCALE_RANGE = (0.6, 1.4)
BACKGROUND_WEIGHT = 0.2
N_CLASSES = len(LINE_CLASSES)


def pairs_of(folders: list[Path]) -> list[tuple[Path, Path]]:
    """(picture, mask) pairs of the given arena folders; pictures without mask are skipped."""
    pairs = []
    for folder in folders:
        for image in sorted((folder / "images").glob("*.jpg")):
            mask = folder / "masks" / f"{image.stem}.png"
            if mask.is_file():
                pairs.append((image, mask))
    return pairs


def augment(image: np.ndarray, mask: np.ndarray, rng: np.random.Generator,
            crop: tuple[int, int] = CROP) -> tuple[np.ndarray, np.ndarray]:
    """Random scale and crop (padded if small), horizontal flip, hue/saturation/brightness jitter and blur."""
    import cv2  # noqa: PLC0415 (lazy)

    s = rng.uniform(*SCALE_RANGE)
    image = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(mask, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
    pad_h, pad_w = max(0, crop[0] - mask.shape[0]), max(0, crop[1] - mask.shape[1])
    image = cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(PAD_GREY,) * 3)
    mask = cv2.copyMakeBorder(mask, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)
    y = int(rng.integers(0, mask.shape[0] - crop[0] + 1))
    x = int(rng.integers(0, mask.shape[1] - crop[1] + 1))
    image, mask = image[y:y + crop[0], x:x + crop[1]], mask[y:y + crop[0], x:x + crop[1]]
    if rng.random() < 0.5:
        image, mask = image[:, ::-1], mask[:, ::-1]
    hsv = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-18, 18)) % 180
    hsv[..., 1] *= rng.uniform(0.6, 1.4)
    hsv[..., 2] = hsv[..., 2] * rng.uniform(0.6, 1.4) + rng.uniform(-25, 25)
    image = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    if rng.random() < 0.3:
        image = cv2.GaussianBlur(image, (0, 0), rng.uniform(0.5, 1.5))
    return image, np.ascontiguousarray(mask)


class LineSet:
    """Picture and class-mask pairs as tensors, augmented for training. At module level so that the
    DataLoader workers can receive it by pickling (Windows starts them with spawn)."""

    def __init__(self, pairs: list[tuple[Path, Path]], train: bool, seed: int) -> None:
        self.pairs, self.train, self.seed = pairs, train, seed

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, i: int) -> tuple[Any, Any]:
        import cv2  # noqa: PLC0415 (lazy)
        import torch  # noqa: PLC0415 (lazy, heavy)

        image, mask = cv2.imread(str(self.pairs[i][0])), cv2.imread(str(self.pairs[i][1]), 0)
        if self.train:
            image, mask = augment(image, mask, np.random.default_rng([self.seed, i, int(time.time_ns() % 1_000_000)]))
        else:
            h, w = mask.shape
            mask = cv2.copyMakeBorder(mask, 0, (-h) % 32, 0, (-w) % 32, cv2.BORDER_CONSTANT, value=0)
        return torch.from_numpy(line_input(image)), torch.from_numpy(mask.astype(np.int64))


def _mean_iou(model: Any, loader: Any, device: str) -> np.ndarray:
    import torch  # noqa: PLC0415 (lazy, heavy)

    inter, union = np.zeros(N_CLASSES), np.zeros(N_CLASSES)
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
        for x, y in loader:
            pred = model(x.to(device)).argmax(1).cpu()
            for c in range(1, N_CLASSES):
                inter[c] += ((pred == c) & (y == c)).sum().item()
                union[c] += ((pred == c) | (y == c)).sum().item()
    model.train()
    iou: np.ndarray = inter[1:] / np.maximum(union[1:], 1)
    return iou


def _train(args: argparse.Namespace, train_pairs: list[tuple[Path, Path]], val_pairs: list[tuple[Path, Path]]) -> Path:
    import segmentation_models_pytorch as smp  # noqa: PLC0415 (lazy, heavy)
    import torch  # noqa: PLC0415 (lazy, heavy)
    from tqdm import tqdm  # noqa: PLC0415 (lazy)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_line_network(CourtModelsConfig().line_encoder, pretrained=True).to(device)
    train_loader = torch.utils.data.DataLoader(LineSet(train_pairs, True, args.seed), batch_size=args.batch,
                                               shuffle=True, num_workers=args.workers, drop_last=True)
    val_loader = torch.utils.data.DataLoader(LineSet(val_pairs, False, args.seed), batch_size=1)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=args.lr, total_steps=args.epochs * len(train_loader),
                                                   pct_start=0.1)
    weights = torch.tensor([BACKGROUND_WEIGHT] + [1.0] * (N_CLASSES - 1), device=device)
    ce, dice = torch.nn.CrossEntropyLoss(weight=weights), smp.losses.DiceLoss("multiclass", classes=list(range(1, N_CLASSES)))
    scaler, start, out = torch.amp.GradScaler(enabled=device == "cuda"), time.time(), args.runs / args.name
    out.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        losses = []
        for x, y in tqdm(train_loader, desc=f"epoch {epoch + 1}/{args.epochs}", mininterval=30):
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                logits = model(x.to(device))
                loss = ce(logits, y.to(device)) + dice(logits, y.to(device))
            optimiser.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
            losses.append(loss.item())
        iou, elapsed = _mean_iou(model, val_loader, device), time.time() - start
        print(f"epoch {epoch + 1}/{args.epochs} loss {np.mean(losses):.3f} val mIoU {iou.mean():.3f} "
              f"per class {np.round(iou, 2).tolist()} elapsed {elapsed / 60:.1f} min "
              f"eta {elapsed / (epoch + 1) * (args.epochs - epoch - 1) / 60:.1f} min", flush=True)
        torch.save(model.state_dict(), out / "last.pt")
    return out / "last.pt"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data", type=Path, help="output folder of deepsport_court_dataset.py")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--runs", type=Path, default=Path("models/runs"))
    parser.add_argument("--name", default="court_lines")
    parser.add_argument("--install", action="store_true", help="copy the weights to the configured path")
    return parser


def _arenas(split: Path) -> list[Path]:
    return sorted(p for p in split.glob("*") if p.is_dir())  # none if the split has no folder


def main(argv: list[str] | None = None) -> int:
    make_output_safe()
    args = _parser().parse_args(argv)
    train_pairs = pairs_of(_arenas(args.data / "train"))
    held_out = _arenas(args.data / "test")
    if not train_pairs or not held_out:
        print("ERROR: no training pictures or no held-out arena under", args.data)
        return 1
    print(f"{len(train_pairs)} training pictures, validation on {held_out[0].name}", flush=True)
    weights = _train(args, train_pairs, pairs_of(held_out[:1]))
    if args.install:
        shutil.copy(weights, CourtModelsConfig().line_weights)
        print("installed", CourtModelsConfig().line_weights)
    print("weights:", weights)
    return 0


if __name__ == "__main__":
    sys.exit(main())
