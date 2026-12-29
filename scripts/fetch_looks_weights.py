"""Download the network that sees how people look (#22), on purpose (never during a run, #108).

    python scripts/fetch_looks_weights.py [--folder DIR]

It is a step of the installation (docs/OPERATIONS.md). SigLIP 2 has a half that sees pictures and another that reads: only
the first is used, and in half precision it takes 190 MB of the 1,500 that are downloaded.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from playreveal.config import get_config  # noqa: E402
from playreveal.identification.looks import WEIGHTS_FILE  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling helpers, also when loaded by path
from console_output import make_output_safe  # noqa: E402

# What was learnt from the bench (playreveal/identification/looks.npz) reads what this very version sees.
MODEL, REVISION = "google/siglip2-base-patch32-256", "94dffa8cb1179de3e03f091dbc3917e5d5a9ae84"


def main(argv: list[str] | None = None) -> int:
    make_output_safe()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folder", type=Path, default=get_config().looks.weights)
    folder: Path = parser.parse_args(argv).folder
    target = folder / WEIGHTS_FILE
    if target.is_file():
        print(f"{target} ya existe")
        return 0
    folder.mkdir(parents=True, exist_ok=True)
    from transformers import SiglipVisionModel

    SiglipVisionModel.from_pretrained(MODEL, revision=REVISION, dtype="float16").save_pretrained(folder)
    print(f"{target}: {'descargado' if target.is_file() else 'NO se ha descargado'}")
    return 0 if target.is_file() else 1


if __name__ == "__main__":
    sys.exit(main())
