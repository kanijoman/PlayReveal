"""Move bench annotations in and out of CVAT ("CVAT for video 1.1").

    python scripts/cvat_bench.py labels                      # JSON for the task's raw label constructor
    python scripts/cvat_bench.py export <clip> [--source data/bench/preannotations] [--out c.xml]
    python scripts/cvat_bench.py import <clip> <export.zip|annotations.xml>

import replaces boxes, track attributes and court keypoints of
<bench_dir>/annotations/<clip>/ and keeps its segments, events and clock readings.
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from playreveal.config import get_config  # noqa: E402
from playreveal.evaluation.annotations import load_annotation, save_annotation  # noqa: E402
from playreveal.evaluation.bench import ANNOTATIONS_SUBDIR, BenchClip, load_manifest  # noqa: E402
from playreveal.evaluation.cvat import (  # noqa: E402
    annotation_to_cvat_xml,
    cvat_labels,
    cvat_xml_to_annotation,
)


def _parser() -> argparse.ArgumentParser:
    cfg = get_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bench-dir", type=Path, default=cfg.bench_dir)
    parser.add_argument("--manifest", type=Path, default=cfg.bench_manifest_path)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("labels")
    exp = sub.add_parser("export")
    exp.add_argument("clip")
    exp.add_argument("--source", type=Path, help="annotation root (default: <bench_dir>/annotations)")
    exp.add_argument("--out", type=Path)
    imp = sub.add_parser("import")
    imp.add_argument("clip")
    imp.add_argument("export_file", type=Path)
    return parser


def _read_export(path: Path) -> str:
    if path.suffix.lower() != ".zip":
        return path.read_text(encoding="utf-8")
    with zipfile.ZipFile(path) as zf:
        return zf.read("annotations.xml").decode("utf-8")


def _export(clip: BenchClip, args: argparse.Namespace) -> int:
    root = args.source or args.bench_dir / ANNOTATIONS_SUBDIR
    annotation = load_annotation(root / clip.id, clip_id=clip.id, n_frames=clip.frames)
    xml = annotation_to_cvat_xml(annotation, n_frames=clip.frames, width=clip.width, height=clip.height)
    out = args.out or Path(f"{clip.id}.cvat.xml")
    out.write_text(xml, encoding="utf-8")
    print(f"{clip.id}: {out}")
    return 0


def _import(clip: BenchClip, args: argparse.Namespace) -> int:
    imported = cvat_xml_to_annotation(_read_export(args.export_file), clip_id=clip.id, n_frames=clip.frames)
    target = args.bench_dir / ANNOTATIONS_SUBDIR / clip.id
    if (target / "tracks.txt").is_file():
        current = load_annotation(target, clip_id=clip.id, n_frames=clip.frames)
        imported = current.model_copy(update={
            "boxes": imported.boxes, "tracks": imported.tracks, "keypoints": imported.keypoints})
    save_annotation(imported, target)
    load_annotation(target, clip_id=clip.id, n_frames=clip.frames)  # validates the result
    print(f"{clip.id}: {len(imported.boxes)} cajas, {len(imported.keypoints)} frames con keypoints")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "labels":
        print(json.dumps(cvat_labels(), ensure_ascii=False, indent=1))
        return 0
    clip = load_manifest(args.manifest).get(args.clip)
    return _export(clip, args) if args.command == "export" else _import(clip, args)


if __name__ == "__main__":
    sys.exit(main())
