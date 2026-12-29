"""Score a candidate's predictions on the evaluation bench and write a markdown report.

    python scripts/evaluate.py --predictions <dir> --label "línea base" \
        --out docs/evaluaciones/AAAA-MM-DD_slug.md

<dir> holds one sub-directory per clip id (format: playreveal/evaluation/predictions.py).
Clips without annotation or without predictions are listed, not scored.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from playreveal.config import EvaluationConfig, get_config  # noqa: E402
from playreveal.evaluation.annotations import ClipAnnotation, load_annotation  # noqa: E402
from playreveal.evaluation.bench import ANNOTATIONS_SUBDIR, load_manifest  # noqa: E402
from playreveal.evaluation.errors import describe_error  # noqa: E402
from playreveal.evaluation.people import load_people  # noqa: E402
from playreveal.evaluation.predictions import load_prediction  # noqa: E402
from playreveal.evaluation.report import ClipResult, evaluate_clip, render_report  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling helpers, also when loaded by path
from console_output import make_output_safe  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    cfg = get_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bench-dir", type=Path, default=cfg.bench_dir)
    parser.add_argument("--manifest", type=Path, default=cfg.bench_manifest_path)
    parser.add_argument("--people", type=Path, default=cfg.bench_people_path)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--label", required=True, help="candidate name shown in the report")
    parser.add_argument("--out", type=Path, help="markdown file (default: stdout)")
    return parser


def main(argv: list[str] | None = None) -> int:
    make_output_safe()
    args = _parser().parse_args(argv)
    manifest = load_manifest(args.manifest)
    cfg, people = EvaluationConfig(), load_people(args.people, manifest.clips)
    results: list[ClipResult] = []
    skipped: list[str] = []
    for clip in tqdm(manifest.clips, desc="evaluación", unit="clip"):
        annotation_dir = args.bench_dir / ANNOTATIONS_SUBDIR / clip.id
        prediction_dir = args.predictions / clip.id
        labelled, annotated = people.get(clip.id, []), annotation_dir.is_dir()
        if labelled and not (annotation_dir / "tracks.txt").is_file():
            annotated = False  # at most, its court is
        if not annotated and not labelled:
            skipped.append(f"{clip.id}: sin anotar")
            continue
        if not prediction_dir.is_dir():
            skipped.append(f"{clip.id}: sin predicciones")
            continue
        try:  # one clip with a broken annotation or prediction must not lose the whole report
            annotation = (load_annotation(annotation_dir, clip_id=clip.id, n_frames=clip.frames) if annotated
                          else ClipAnnotation(clip_id=clip.id))
        except (OSError, ValueError) as err:
            skipped.append(f"{clip.id}: anotación no válida: {describe_error(err)}")
            continue
        try:
            prediction = load_prediction(prediction_dir, clip_id=clip.id, n_frames=clip.frames)
        except (OSError, ValueError) as err:
            skipped.append(f"{clip.id}: predicciones no válidas: {describe_error(err)}")
            continue
        results.append(evaluate_clip(clip, annotation, prediction, cfg, labelled))
    report = render_report(args.label, results, skipped)
    if args.out:
        args.out.write_text(report, encoding="utf-8")
    else:
        sys.stdout.write(report)
    return 0 if results else 1


if __name__ == "__main__":
    sys.exit(main())
