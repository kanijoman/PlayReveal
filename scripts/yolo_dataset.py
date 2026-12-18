"""A YOLOv8 dataset on disk: streamed download, extraction and a ``data.yaml`` Ultralytics can read.

Used by ``download_models.py``. Errors are ``DatasetError`` (the URL of a signed export is not
quoted in them).
"""

from __future__ import annotations

import zipfile
from pathlib import Path

_CHUNK = 1 << 16


class DatasetError(RuntimeError):
    """The dataset could not be downloaded, extracted or located."""


def download_zip(url: str, target: Path) -> None:
    """Stream *url* into *target* with a progress bar (the zip is never held in memory)."""
    import requests  # noqa: PLC0415 (lazy)
    from tqdm import tqdm  # noqa: PLC0415 (lazy)

    target.parent.mkdir(parents=True, exist_ok=True)
    failure = ""
    try:
        with requests.request("GET", url, timeout=120, stream=True) as resp:
            if resp.status_code >= 400:
                failure = f"HTTP {resp.status_code}"
            else:
                total = int(resp.headers.get("content-length") or 0) or None
                with open(target, "wb") as out, tqdm(total=total, unit="B", unit_scale=True, desc="dataset") as bar:
                    for chunk in resp.iter_content(chunk_size=_CHUNK):
                        out.write(chunk)
                        bar.update(len(chunk))
    except requests.RequestException as exc:
        failure = type(exc).__name__  # the URL of a signed export stays out of the message
    if failure:
        raise DatasetError(f"download failed: {failure}")


def extract_dataset(archive: Path, dest: Path) -> Path:
    """Extract a Roboflow YOLOv8 zip into *dest* and return its ``data.yaml``."""
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {archive} → {dest}…")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(dest)
        print(f"Extracted {len(zf.namelist())} files.")
    found = sorted(dest.rglob("data.yaml"))
    if not found:
        raise DatasetError(f"data.yaml not found after extraction in {dest}")
    return found[0]


def _resolve_split(base: Path, rel: str) -> Path | None:
    """A split folder; Roboflow writes ``../split/images`` when it is really ``base/split/images``."""
    candidate = (base / rel).resolve()
    if candidate.exists():
        return candidate
    parts = Path(rel).parts
    split = parts[-2] if len(parts) >= 2 else Path(rel).stem
    fallback = (base / split / "images").resolve()
    return fallback if fallback.exists() else None


def patch_data_yaml(data_yaml: Path) -> Path:
    """Write ``data_patched.yaml`` next to *data_yaml*: absolute paths, train standing in for a missing val."""
    import yaml  # noqa: PLC0415 (pyyaml comes with ultralytics)

    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    base = data_yaml.parent
    train = _resolve_split(base, cfg["train"])
    if train is None:
        raise DatasetError(f"cannot locate the train images, expected near {base / cfg['train']}")
    val = _resolve_split(base, cfg["val"]) if cfg.get("val") else None
    test = _resolve_split(base, cfg["test"]) if cfg.get("test") else None
    cfg["train"], cfg["val"] = str(train), str(val or train)
    if test:
        cfg["test"] = str(test)
    else:
        cfg.pop("test", None)
    patched = base / "data_patched.yaml"
    patched.write_text(yaml.dump(cfg, default_flow_style=False), encoding="utf-8")
    print(f"Patched data.yaml written: {patched}\n  train → {cfg['train']}\n  val   → {cfg['val']}")
    return patched
