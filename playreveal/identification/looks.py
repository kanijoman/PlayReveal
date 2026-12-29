"""How each person looks, in a few numbers (#22): who dresses like whom, and who looks like a player, a referee or a coach.

It takes two ways of looking. A network that has seen pictures of everything (the half of SigLIP 2 that sees them) knows
what a referee or somebody on a chair looks like, but is not good at telling a shirt from another. Counting the colours of
the shirt and the shorts is, and knows nothing else. What the network adds to that is seen when both teams dress in dark.

What each says is turned into those numbers by what was learnt from the people of the bench (`looks.npz`, which
`scripts/learn_looks.py` writes).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from io import BytesIO
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from playreveal.config import LooksConfig
from playreveal.identification.models import Looks
from playreveal.offline import require_local_weights
from playreveal.utils.atomic import write_bytes_atomic
from playreveal.utils.iteration import in_batches

WEIGHTS_FILE = "model.safetensors"  # in the folder of the network
HOW_TO_GET_THEM = "python scripts/fetch_looks_weights.py"

Network = Callable[[np.ndarray], np.ndarray]  # n x 256 x 256 x 3, RGB -> n x 768, what it sees in each

_SIDE = 256  # px of the pictures of the network
# Where the shirt and the shorts are, in the box of someone who stands: parts of its height, and of its width.
_GARMENTS, _MIDDLE = ((0.18, 0.48), (0.52, 0.68)), (0.28, 0.72)
_PATCH = 16  # px: each garment is reduced to so many by side before counting its colours
# The colours that are counted (CIE Lab), and how far from each one a pixel still counts for it.
_LIGHT, _LIGHT_WIDTH = np.linspace(10, 90, 5, dtype=np.float32), 12.0
_HUE, _HUE_WIDTH = np.array([-60, -30, -10, 10, 30, 60], np.float32), 14.0


class Learnt(NamedTuple):
    """What was learnt from the people of the bench: how to read what the network sees, and the colours."""

    role_weights: np.ndarray  # 768 x 3: how much a player, a referee and somebody else each one looks like
    role_bias: np.ndarray
    picture_mean: np.ndarray  # the ways in which what the network sees changes the most from a person to another
    picture_axes: np.ndarray  # 768 x k
    colour_mean: np.ndarray  # the same, of the colours
    colour_axes: np.ndarray  # 360 x k

    def roles(self, seen: np.ndarray) -> np.ndarray:
        score = seen @ self.role_weights + self.role_bias
        likely: np.ndarray = score - np.logaddexp.reduce(score, axis=1, keepdims=True)
        return likely

    def style(self, seen: np.ndarray, colours: np.ndarray) -> np.ndarray:
        return np.hstack([(seen - self.picture_mean) @ self.picture_axes, (colours - self.colour_mean) @ self.colour_axes])


def learnt_from_file(path: Path) -> Learnt:
    with np.load(path, allow_pickle=False) as arrays:
        return Learnt(**{name: arrays[name].astype(np.float32) for name in Learnt._fields})


def write_learnt(path: Path, learnt: Learnt) -> None:
    """In half precision, which is enough: it is part of the program."""
    path.parent.mkdir(parents=True, exist_ok=True)
    content = BytesIO()
    np.savez_compressed(content, **{name: array.astype(np.float16) for name, array in learnt._asdict().items()})
    write_bytes_atomic(path, content.getvalue())


def garments(pictures: Sequence[np.ndarray]) -> np.ndarray:
    """The shirt and the shorts of whoever is in each picture (BGR): n x 2 x 256 x 3, CIE Lab."""
    import cv2  # noqa: PLC0415 (lazy)

    small = [cv2.resize(_part(picture, *rows), (_PATCH, _PATCH), interpolation=cv2.INTER_AREA)
             for picture in pictures for rows in _GARMENTS]
    lab: np.ndarray = cv2.cvtColor(np.concatenate(small).astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    return lab.reshape(len(pictures), len(_GARMENTS), _PATCH * _PATCH, 3)


def _part(picture: np.ndarray, top: float, bottom: float) -> np.ndarray:
    height, width = picture.shape[:2]
    first, left = int(height * top), int(width * _MIDDLE[0])
    return picture[first:max(int(height * bottom), first + 1), left:max(int(width * _MIDDLE[1]), left + 1)]


def colour_counts(clothes: np.ndarray) -> np.ndarray:
    """How much of each colour there is in the `garments` of each person (n x 360). A pixel counts for all the colours
    near its own, so that a bit more light does not make another shirt of it."""
    light, red, yellow = (_near(clothes[..., 0], _LIGHT, _LIGHT_WIDTH), _near(clothes[..., 1], _HUE, _HUE_WIDTH),
                          _near(clothes[..., 2], _HUE, _HUE_WIDTH))
    counts = np.einsum("npxi,npxj,npxk->npijk", light, red, yellow, optimize=True) / clothes.shape[2]
    rooted: np.ndarray = np.sqrt(counts.reshape(len(clothes), -1))  # or one large patch would be all that counts
    return rooted


def usual_colours(clothes: np.ndarray) -> np.ndarray:
    """The colour of the shirt and of the shorts of each one (n x 6, CIE Lab): in the middle, as there is floor at the sides."""
    side = _PATCH // 3
    middle = clothes.reshape(len(clothes), len(_GARMENTS), _PATCH, _PATCH, 3)[:, :, :, side:_PATCH - side]
    colours: np.ndarray = np.median(middle, axis=(2, 3)).reshape(len(clothes), -1)
    return colours


def _near(values: np.ndarray, centres: np.ndarray, width: float) -> np.ndarray:
    weight = np.exp(-(((values[..., None] - centres) / width) ** 2)) + 1e-9
    share: np.ndarray = weight / weight.sum(-1, keepdims=True)
    return share


def hidden_share(boxes: np.ndarray) -> np.ndarray:
    """How much of each of the people of a frame (n x 4) is behind others: those whose feet are lower in the picture."""
    corner, end = np.maximum(boxes[:, None, :2], boxes[None, :, :2]), np.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
    shared = np.clip(end - corner, 0, None).prod(-1) * (boxes[None, :, 3] > boxes[:, None, 3])
    covered: np.ndarray = np.minimum(shared.sum(1) / (boxes[:, 2:] - boxes[:, :2]).prod(1), 1.0)
    return covered


def cut_out(frame: np.ndarray, box: Sequence[float] | np.ndarray) -> np.ndarray:
    """The picture of whoever is in that *box* of a frame; at least a pixel of it, also if the box is out of the frame."""
    height, width = frame.shape[:2]
    left, top = min(max(int(box[0]), 0), width - 1), min(max(int(box[1]), 0), height - 1)
    return frame[top:max(int(box[3]) + 1, top + 1), left:max(int(box[2]) + 1, left + 1)]


class LookModel:
    """What there is to know of how someone looks from their picture. The network comes from local weights only."""

    def __init__(self, cfg: LooksConfig, device: str, loader: Callable[[], Network] | None = None,
                 learnt: Learnt | None = None) -> None:
        self._cfg, self._device = cfg, device
        self._loader, self._learnt = loader or self._load, learnt
        self._network: Network | None = None

    def load(self) -> None:
        """Get everything ready now. Raises FileNotFoundError without its weights. Doing it again does nothing."""
        self._network = self._network or self._loader()
        self._learnt = self._learnt or learnt_from_file(self._cfg.learnt)

    def look(self, pictures: Sequence[np.ndarray], hidden: np.ndarray) -> Looks:
        """At each of those people (BGR), of whom that share is *hidden*."""
        self.load()
        assert self._learnt is not None
        if not pictures:
            return Looks.of_nobody(self._learnt.picture_axes.shape[1] + self._learnt.colour_axes.shape[1])
        clothes = garments(pictures)
        style = self._learnt.style(seen := self.see(pictures), colour_counts(clothes))
        return Looks(*(np.asarray(array, np.float16) for array in (self._learnt.roles(seen), style, usual_colours(clothes), hidden)))

    def see(self, pictures: Sequence[np.ndarray]) -> np.ndarray:
        """What the network sees in each picture (BGR), before reading it with what was learnt from the bench."""
        self._network = self._network or self._loader()
        return np.concatenate([self._network(np.stack([_for_the_network(picture) for picture in some]))
                               for some in in_batches(pictures, self._cfg.batch_size)])

    def _load(self) -> Network:
        require_local_weights(self._cfg.weights / WEIGHTS_FILE, how=HOW_TO_GET_THEM)
        import torch  # noqa: PLC0415 (lazy, heavy)
        from transformers import SiglipVisionModel  # noqa: PLC0415 (lazy, heavy)

        kind = torch.float16 if self._device.startswith("cuda") else torch.float32
        net: Any = SiglipVisionModel.from_pretrained(self._cfg.weights, dtype=kind, local_files_only=True)
        net = net.to(self._device).eval()

        def run(pictures: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                x = torch.from_numpy(pictures).to(self._device).permute(0, 3, 1, 2).to(kind) / 127.5 - 1.0
                seen: np.ndarray = torch.nn.functional.normalize(net(x).pooler_output.float(), dim=1).cpu().numpy()
            return seen

        return run


def _for_the_network(picture: np.ndarray) -> np.ndarray:
    """Someone as the network sees everybody: a square, whatever the box."""
    import cv2  # noqa: PLC0415 (lazy)

    height, width = picture.shape[:2]
    if height > _SIDE:
        picture = cv2.resize(picture, (max(1, round(width * _SIDE / height)), _SIDE), interpolation=cv2.INTER_AREA)
    square: np.ndarray = cv2.cvtColor(cv2.resize(picture, (_SIDE, _SIDE), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    return square
