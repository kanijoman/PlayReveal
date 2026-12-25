"""Train the court line model (#188) on samples made on the fly (scripts/court_samples.py) from pictures of courts.

    python scripts/train_court_lines.py data/court-lines/deepsport data/court-lines/bench --hold-out claret-tgn oses-castellon
    python scripts/train_court_lines.py data/court-lines/deepsport data/court-lines/bench --init models/court_lines.pt --install

The folders come from scripts/court_pictures.py; each counts alike, and each hall within it. The halls held out take
no part, and are what says how good the model is: every so many steps, the share of their lines that it sees and the
share of what it sees that is right. Hold out some halls at a time to compare ways of training, and none for the
weights that the product uses. About an hour for 6,000 steps on an RTX 5070 Laptop (8 GB). ``--install`` copies the
weights to CourtModelsConfig.line_weights.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from collections.abc import Collection, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling helpers, also when loaded by path

from console_output import make_output_safe  # noqa: E402
from court_lines_measure import measure_halls  # noqa: E402
from court_samples import IGNORE, Maker  # noqa: E402
from court_shots import Shot, load_people, load_shots  # noqa: E402

from playreveal.config import CourtModelsConfig, Phase1Config  # noqa: E402
from playreveal.court.court_lines import LINE_CLASSES  # noqa: E402
from playreveal.court.court_models import CourtLineModel, build_line_network, line_input  # noqa: E402

_CLASSES = len(LINE_CLASSES)
_BACKGROUND_WEIGHT = 0.2  # of the pixels without line, which are nearly all
_WARM_UP = 0.08  # of the steps, until the learning rate is at its highest
_LARGEST_STEP = 1.0  # norm of the gradient
_LOSS_OVER = 100  # steps


class Samples:
    """The samples of a training: number i is always the same one. At module level so that the DataLoader
    workers can receive it by pickling (Windows starts them with spawn)."""

    def __init__(self, folders: Sequence[Path], held_out: Collection[str], seed: int, count: int) -> None:
        self.seed, self.count = seed, count
        self.sources = [halls for folder in folders if (halls := _halls(folder, held_out))]
        shots = tuple(shot for halls in self.sources for hall in halls for shot in hall)
        self.maker = Maker(shots, tuple(person for folder in folders for person in load_people(folder, held_out)))

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, i: int) -> tuple[Any, Any]:
        import torch  # noqa: PLC0415 (lazy, heavy)

        rng, choice = np.random.default_rng([self.seed, i]), self.sources
        for _ in range(3):  # a source, a hall of it and a shot of that hall
            choice = choice[rng.integers(len(choice))]  # type: ignore[assignment]
        image, labels = self.maker.make(choice, rng)  # type: ignore[arg-type]
        return torch.from_numpy(line_input(image)), torch.from_numpy(labels.astype(np.int64))


def _halls(folder: Path, held_out: Collection[str]) -> list[list[Shot]]:
    halls: dict[str, list[Shot]] = {}
    for shot in load_shots(folder):
        if shot.hall not in held_out:
            halls.setdefault(shot.hall, []).append(shot)
    return list(halls.values())


def _one_thread(_worker: int) -> None:
    import cv2  # noqa: PLC0415 (lazy)

    cv2.setNumThreads(1)  # each keeps to its core


def _batches(samples: Samples, args: argparse.Namespace) -> Iterator[tuple[Any, Any]]:
    import torch  # noqa: PLC0415 (lazy, heavy)

    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")  # of the workers
    return iter(torch.utils.data.DataLoader(samples, batch_size=args.batch, num_workers=args.workers, pin_memory=args.device != "cpu",
                                            worker_init_fn=_one_thread if args.workers else None))


def _mixed_precision(device: str) -> bool:
    return device.startswith("cuda")  # also one with a number


def _loss() -> Any:
    """Cross-entropy, that hardly minds the floor, plus Dice: the lines are a few pixels of each picture."""
    import segmentation_models_pytorch as smp  # noqa: PLC0415 (lazy, heavy)
    import torch  # noqa: PLC0415 (lazy, heavy)

    weight = torch.tensor([_BACKGROUND_WEIGHT] + [1.0] * (_CLASSES - 1))
    dice = smp.losses.DiceLoss("multiclass", classes=list(range(1, _CLASSES)), ignore_index=IGNORE)

    def loss(logits: Any, labels: Any) -> Any:
        logits = logits.float()
        return torch.nn.functional.cross_entropy(logits, labels, weight.to(logits.device), ignore_index=IGNORE) + dice(logits, labels)

    return loss


def _print_measure(net: Any, held_out: Sequence[Shot], device: str, step: int) -> None:
    import torch  # noqa: PLC0415 (lazy, heavy)

    def look(x: np.ndarray) -> np.ndarray:
        with torch.no_grad(), torch.autocast(device, enabled=_mixed_precision(device)):
            return np.asarray(net(torch.from_numpy(x)[None].to(device))[0].argmax(dim=0).to(torch.uint8).cpu())

    net.eval()
    halls = measure_halls(CourtLineModel(Path(), CourtModelsConfig(), device, loader=lambda: look), held_out)
    net.train()
    found, right = (np.mean([getattr(score, name) for score in halls.values()]) for name in ("found", "right"))
    each = "  ".join(f"{hall} {score.found:.2f}/{score.right:.2f}" for hall, score in sorted(halls.items()))
    tqdm.write(f"paso {step}: ve {found:.3f} de las líneas y acierta {right:.3f} de lo que ve | {each}")


def _train(samples: Samples, held_out: Sequence[Shot], args: argparse.Namespace) -> Path:
    import torch  # noqa: PLC0415 (lazy, heavy)

    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    net = build_line_network(CourtModelsConfig().line_encoder, pretrained=args.init is None)
    if args.init is not None:
        net.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=True))
    net = net.to(args.device).to(memory_format=torch.channels_last).train()
    optimiser = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, args.lr, total_steps=args.steps, pct_start=_WARM_UP)
    loss_of, scaler, losses = _loss(), torch.amp.GradScaler(args.device, enabled=_mixed_precision(args.device)), []
    weights = args.runs / args.name / "last.pt"
    weights.parent.mkdir(parents=True, exist_ok=True)
    progress = tqdm(_batches(samples, args), total=args.steps, desc=args.name, unit="paso", mininterval=10)
    for step, (x, y) in enumerate(progress, start=1):
        with torch.autocast(args.device, enabled=_mixed_precision(args.device)):
            logits = net(x.to(args.device, non_blocking=True).to(memory_format=torch.channels_last))
        loss = loss_of(logits, y.to(args.device, non_blocking=True))
        optimiser.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimiser)
        torch.nn.utils.clip_grad_norm_(net.parameters(), _LARGEST_STEP)
        scaler.step(optimiser)
        scaler.update()
        schedule.step()
        losses.append(loss.detach())
        if step % _LOSS_OVER == 0:
            progress.set_postfix(loss=f"{torch.stack(losses[-_LOSS_OVER:]).mean().item():.3f}")
        if step % args.every == 0 or step == args.steps:
            torch.save(net.state_dict(), weights)
            if held_out:
                _print_measure(net, held_out, args.device, step)
    return Path(weights)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folders", type=Path, nargs="+", help="output folders of court_pictures.py")
    parser.add_argument("--hold-out", nargs="*", default=[], metavar="HALL", help="halls to measure with instead of learning from them")
    parser.add_argument("--init", type=Path, help="weights to go on from (default: an encoder that knows ImageNet)")
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--workers", type=int, default=4, help="processes that make samples: each takes 1.5 GB of memory, and 3 keep up")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--every", type=int, default=1000, help="steps between one measure and the next")
    parser.add_argument("--device", help="cuda, cuda:1, cpu... (default: the best there is)")
    parser.add_argument("--runs", type=Path, default=Path("models/runs"))
    parser.add_argument("--name", default="court_lines")
    parser.add_argument("--install", action="store_true", help="copy the weights to the configured path")
    return parser


def main(argv: list[str] | None = None) -> int:
    make_output_safe()
    args = _parser().parse_args(argv)
    args.device = args.device or Phase1Config().device
    by_folder = {folder: load_shots(folder) for folder in args.folders}
    if empty := [str(folder) for folder, shots in by_folder.items() if not shots]:
        print("ERROR: no hay imágenes de la pista en", ", ".join(empty))
        return 1
    every_shot = [shot for shots in by_folder.values() for shot in shots]
    halls = {shot.hall for shot in every_shot}
    if unknown := set(args.hold_out) - halls:
        print("ERROR: no hay ningún pabellón con ese nombre:", ", ".join(sorted(unknown)))
        return 1
    if not halls - set(args.hold_out):
        print("ERROR: no queda ningún pabellón del que aprender en", ", ".join(map(str, args.folders)))
        return 1
    samples = Samples(args.folders, args.hold_out, args.seed, args.steps * args.batch)
    print(f"{len(samples.maker.shots)} instantes de {len(halls - set(args.hold_out))} pabellones; fuera: {', '.join(args.hold_out) or 'ninguno'}", flush=True)
    weights = _train(samples, [shot for shot in every_shot if shot.hall in args.hold_out], args)
    if args.install:
        shutil.copy(weights, CourtModelsConfig().line_weights)
        print("instalados en", CourtModelsConfig().line_weights)
    print("pesos:", weights)
    return 0


if __name__ == "__main__":
    sys.exit(main())
