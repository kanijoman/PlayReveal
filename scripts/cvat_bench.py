"""Move bench annotations in and out of CVAT ("CVAT for video 1.1").

    python scripts/cvat_bench.py labels                      # JSON for the task's raw label constructor
    python scripts/cvat_bench.py export <clip> [--source data/bench/preannotations] [--out c.xml]
    python scripts/cvat_bench.py import <clip> <export.zip|annotations.xml> [--force]
    python scripts/cvat_bench.py upload <clip> [--source data/bench/preannotations] [--force]
    python scripts/cvat_bench.py download <clip> [--force]
    python scripts/cvat_bench.py link <clip> <keep>:<other>[:<other>...] [...]
    python scripts/cvat_bench.py update-labels [<clip> ...] [--dry-run]
    python scripts/cvat_bench.py court-draft <clip> [--dry-run]
    python scripts/cvat_bench.py court-propagate <clip> --frames N [N ...] [--anchors f.json] [--dry-run]

import (and download) replaces boxes, track attributes and court keypoints of
<bench_dir>/annotations/<clip>/ and never rewrites its segments, events, clock readings and identity
links, nor the court of a clip annotated in the web (bench/court-frames.json, #184). It refuses (FALLO,
nothing written) an export whose task name, frame count or frame size are not the clip's, as when the
zip of another clip is passed (--force imports it anyway), and always a keyframe past the clip's last
frame, which would otherwise be cut silently. It warns
(AVISO, never blocks), on live play only when segments are declared, about attributes that break the conventions of docs/DATA_FORMATS.md and
about court nodes far from where the others of their keyframe put them, and suggests
(SUGERENCIA, read-only) which cut person tracks look like one person to merge in CVAT.
link records that tracks are one person (after a replay or a cut the person comes back as a new
track and merging in CVAT drops the attributes): the boxes of <other> go to <keep>, whose
attributes win, in the bench now and in every later import (links.json). The ids are those of the
last import, and they must exist. CVAT numbers the tracks by position and renumbers them on every
export, so each linked track also stores the signature of its first box: a later import finds it
wherever its id moved to and rewrites links.json with the new ids. A link that cannot hold
(overlapping frames, other class, contradicting attribute, a track that is not found) is skipped
with an AVISO. Download before linking: the ids are those the bench holds.
upload/download talk to the CVAT server in CVAT_URL with CVAT_USER/CVAT_PASSWORD
(.env); the task of a clip is named after its id. upload refuses a task that
already has annotations (a person's corrections) unless --force, and brings its labels up to date
first (CVAT refuses a file with node names the task does not have).
update-labels adds to existing tasks the label attributes they lack (a task keeps the labels
it was created with) and gives the court nodes their readable names; it never touches annotations
or existing attributes, and a task that is up to date is left alone (no clips = every clip of the
manifest that has a task).
court-draft completes the `court` skeleton of a task: in every keyframe where the person placed
at least 4 nodes, the others are added at their projected position (court_draft.py) so they
only drag what is off. Nodes already placed are never moved; boxes are never touched.
court-propagate replaces the court skeleton's keyframes by a draft carried from landmarks you
measured by hand (--anchors, default <bench_dir>/court-anchors/<clip>.json: {"<frame>": {"<id>":
[u, v]}}, frames from 1) with image features until a cut (playreveal/court/propagation.py): the
nodes of the --frames keyframes inside the image, closed where the segments leave live play. A
frame the chain does not reach gets no draft (FALLO) and nothing is changed. Boxes are never touched.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from playreveal.config import PreannotationConfig, get_config  # noqa: E402
from playreveal.evaluation.annotations import (  # noqa: E402
    MANUAL_PARTS,
    ClipAnnotation,
    SegmentKind,
    TrackClass,
    load_annotation,
    load_segments,
    read_json_parts,
    save_annotation,
)
from playreveal.evaluation.atomic import write_text_atomic  # noqa: E402
from playreveal.evaluation.bench import ANNOTATIONS_SUBDIR, CLIPS_SUBDIR, BenchClip, load_manifest  # noqa: E402
from playreveal.evaluation.calibration_bench import draft_keypoints, grey_frames, load_anchors  # noqa: E402
from playreveal.evaluation.consistency import (  # noqa: E402
    annotation_warnings,
    crowd_warnings,
    duplicate_warnings,
    identity_warnings,
    keypoint_warnings,
    live_view,
)
from playreveal.evaluation.court_annotation import court_is_annotated_in_the_web  # noqa: E402
from playreveal.evaluation.cvat import (  # noqa: E402
    COURT_LABEL,
    annotation_to_cvat_xml,
    court_label_update,
    cvat_labels,
    cvat_xml_to_annotation,
    export_mismatches,
    label_attribute_updates,
)
from playreveal.evaluation.cvat_court import draft_court_track, propagated_court_track  # noqa: E402
from playreveal.evaluation.cvat_template import landmark_of  # noqa: E402
from playreveal.evaluation.errors import describe_error  # noqa: E402
from playreveal.evaluation.links import Links, add_group, apply_links, join_tracks, parse_links  # noqa: E402
from playreveal.evaluation.merge_hints import merge_suggestions  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling helpers, also when loaded by path
from console_output import make_output_safe  # noqa: E402

ClientFactory = Callable[[], Any]
_ENV = ("CVAT_URL", "CVAT_USER", "CVAT_PASSWORD")
_FORCE_HELP = "import an export whose task name, frame count or size does not match the clip"


def cvat_client_from_env() -> Any:
    """cvat-sdk client logged in with the CVAT_* variables (read from .env by get_config)."""
    missing = [name for name in _ENV if not os.environ.get(name)]
    if missing:
        raise SystemExit(f"Faltan variables de entorno para CVAT: {', '.join(missing)} (añádelas a .env)")
    from cvat_sdk import make_client

    return make_client(os.environ["CVAT_URL"],
                       credentials=(os.environ["CVAT_USER"], os.environ["CVAT_PASSWORD"]))


def _parser() -> argparse.ArgumentParser:
    cfg = get_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bench-dir", type=Path, default=cfg.bench_dir)
    parser.add_argument("--manifest", type=Path, default=cfg.bench_manifest_path)
    parser.add_argument("--court-frames", type=Path, default=cfg.bench_court_frames_path)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("labels")
    exp = sub.add_parser("export")
    exp.add_argument("clip")
    exp.add_argument("--source", type=Path, help="annotation root (default: <bench_dir>/annotations)")
    exp.add_argument("--out", type=Path)
    imp = sub.add_parser("import")
    imp.add_argument("clip")
    imp.add_argument("export_file", type=Path)
    imp.add_argument("--force", action="store_true", help=_FORCE_HELP)
    up = sub.add_parser("upload")
    up.add_argument("clip")
    up.add_argument("--source", type=Path, help="annotation root (default: <bench_dir>/annotations)")
    up.add_argument("--force", action="store_true", help="replace the annotations of an existing task")
    down = sub.add_parser("download")
    down.add_argument("clip")
    down.add_argument("--force", action="store_true", help=_FORCE_HELP)
    upd = sub.add_parser("update-labels")
    upd.add_argument("clips", nargs="*", help="clip ids (default: every clip of the manifest)")
    upd.add_argument("--dry-run", action="store_true", help="report what would change, change nothing")
    link = sub.add_parser("link")
    link.add_argument("clip")
    link.add_argument("groups", nargs="+", metavar="KEEP:OTHER[:OTHER...]",
                      help="track ids of one person; the first one is kept")
    cdr = sub.add_parser("court-draft")
    cdr.add_argument("clip")
    cdr.add_argument("--dry-run", action="store_true", help="report what would be added, change nothing")
    cpr = sub.add_parser("court-propagate")
    cpr.add_argument("clip")
    cpr.add_argument("--frames", type=int, nargs="+", required=True, metavar="N",
                     help="frames (from 1) to draft the court on")
    cpr.add_argument("--anchors", type=Path, help="measured landmarks (default: <bench_dir>/court-anchors/<clip>.json)")
    cpr.add_argument("--dry-run", action="store_true", help="report what would be drafted, change nothing")
    return parser


def _read_export(path: Path) -> str:
    if path.suffix.lower() != ".zip":
        return path.read_text(encoding="utf-8")
    with zipfile.ZipFile(path) as zf:
        return zf.read("annotations.xml").decode("utf-8")


def _clip_xml(clip: BenchClip, root: Path) -> str:
    annotation = load_annotation(root / clip.id, clip_id=clip.id, n_frames=clip.frames)
    return annotation_to_cvat_xml(annotation, n_frames=clip.frames, width=clip.width, height=clip.height,
                                  keyframe_tolerance_px=PreannotationConfig().cvat_keyframe_tolerance_px)


def _export(clip: BenchClip, args: argparse.Namespace) -> int:
    out = args.out or Path(f"{clip.id}.cvat.xml")
    out.write_text(_clip_xml(clip, args.source or args.bench_dir / ANNOTATIONS_SUBDIR), encoding="utf-8")
    print(f"{clip.id}: {out}")
    return 0


_LINKS_FILE = "links.json"  # identity links, a manual part applied (not merged) at import


def _with_manual_parts(joined: ClipAnnotation, target: Path, clip: BenchClip, *, web_court: bool) -> ClipAnnotation:
    """The imported annotation plus the hand-edited parts already in the bench, checked against the clip.

    Only validated: those parts are never rewritten (a key the model does not know would be lost).
    With *web_court* the court is one of them, also when there is none yet: CVAT only has old drafts.
    """
    parts = read_json_parts(target, (*MANUAL_PARTS, "keypoints") if web_court else MANUAL_PARTS)
    court = {"keypoints": {}} if web_court else {}
    merged = ClipAnnotation.model_validate({**joined.model_dump(), **court, **parts, "clip_id": clip.id})
    merged.check_fits_clip(clip.frames)
    return merged


def _warnings(annotation: ClipAnnotation, pre: PreannotationConfig) -> list[str]:
    """Every consistency warning of an imported annotation (conventions, court, crowd, duplicates)."""
    limits = {TrackClass.REFEREE: pre.max_referees_on_court, TrackClass.PLAYER: pre.max_players_on_court,
              TrackClass.BALL: pre.max_balls_on_court}
    live = live_view(annotation)  # replays and wipes are not annotated: no people warnings there
    return [*annotation_warnings(live),
            *keypoint_warnings(annotation.keypoints, deviation_px=pre.court_node_deviation_px),
            *crowd_warnings(live, limits=limits),
            *duplicate_warnings(live, iou_threshold=pre.duplicate_iou, min_frames=pre.duplicate_min_frames,
                                min_share=pre.duplicate_min_share),
            *identity_warnings(live)]


def _read_links(target: Path) -> Links:
    path = target / _LINKS_FILE
    if not path.is_file():
        return Links()
    try:
        return parse_links(json.loads(path.read_text(encoding="utf-8")))
    except ValueError as err:
        raise ValueError(f"{_LINKS_FILE} no es válido: {err}") from err


def _parse_export(clip: BenchClip, args: argparse.Namespace) -> ClipAnnotation:
    """The CVAT export as a bench annotation; a ValueError says why it is not this clip's."""
    try:
        xml = _read_export(args.export_file)
        problems = [] if args.force else export_mismatches(
            xml, clip_id=clip.id, n_frames=clip.frames, width=clip.width, height=clip.height)
        if problems:
            raise ValueError(f"el export {'; '.join(problems)} (--force lo importa igualmente)")
        return cvat_xml_to_annotation(xml, clip_id=clip.id, n_frames=clip.frames)
    except (OSError, zipfile.BadZipFile, KeyError, UnicodeDecodeError, ET.ParseError) as err:
        raise ValueError(f"no se puede leer {args.export_file.name} como export de CVAT: {err}") from err


def _import(clip: BenchClip, args: argparse.Namespace) -> int:
    target = args.bench_dir / ANNOTATIONS_SUBDIR / clip.id
    try:
        imported = _parse_export(clip, args)
        links = _read_links(target)
    except ValueError as err:  # checked before any bench file is overwritten
        print(f"FALLO {clip.id}: {err}")
        return 1
    joined, followed, link_warnings = apply_links(imported, links)
    web_court = court_is_annotated_in_the_web(args.court_frames, clip.id)
    try:
        merged = _with_manual_parts(joined, target, clip, web_court=web_court)
    except ValueError as err:  # a mistyped key or a frame beyond the clip: nothing is written
        print(f"FALLO {clip.id}: la anotación resultante no es válida, no se escribe nada: {describe_error(err)}")
        return 1
    save_annotation(merged, target, manual=False)
    load_annotation(target, clip_id=clip.id, n_frames=clip.frames)  # validates the result
    print(f"{clip.id}: {len(merged.boxes)} cajas, {len(merged.keypoints)} frames con keypoints")
    if web_court:
        print(f"{clip.id}: la pista se anota en la web; no se importa la de CVAT")
    if followed != links:  # CVAT renumbered the tracks: links.json follows them (their signatures found them)
        write_text_atomic(target / _LINKS_FILE, followed.to_text())
        print(f"{clip.id}: CVAT cambió los ids de los tracks enlazados; enlaces ahora {_listing(followed)}")
    pre = PreannotationConfig()
    for warning in [*link_warnings, *_warnings(merged, pre)]:
        print(f"AVISO {clip.id}: {warning}")  # conventions of docs/DATA_FORMATS.md; never blocks
    for hint in merge_suggestions(live_view(merged), max_gap_frames=pre.merge_max_gap_frames,
                                  max_shift_heights=pre.merge_max_shift_heights):
        print(f"SUGERENCIA {clip.id}: {hint}")  # read-only: merging stays manual in CVAT
    return 0


def _listing(links: Links) -> str:
    return " ".join(":".join(str(i) for i in group) for group in links.groups)


def _link(clip: BenchClip, args: argparse.Namespace) -> int:
    target = args.bench_dir / ANNOTATIONS_SUBDIR / clip.id
    has_tracks = (target / "tracks.txt").is_file()  # not imported yet: the first import applies them
    try:
        links = _read_links(target)
        annotation = load_annotation(target, clip_id=clip.id, n_frames=clip.frames) if has_tracks else None
        apart: list[tuple[int, list[int]]] = []  # (kept track, tracks of its group still to join)
        for spec in args.groups:
            ids = [int(part) for part in spec.split(":")]
            links, to_join = add_group(links, ids, annotation)
            apart.append((ids[0], to_join))
    except ValueError as err:
        print(f"FALLO {clip.id}: enlace no válido ({' '.join(args.groups)}): {err}")
        return 1
    write_text_atomic(target / _LINKS_FILE, links.to_text())
    if annotation is None:
        print(f"{clip.id}: enlaces {_listing(links)} (se aplicarán al importar)")
        return 0
    for keep, to_join in apart:
        annotation, warnings = join_tracks(annotation, keep, to_join)
        for warning in warnings:
            print(f"AVISO {clip.id}: {warning}")
    save_annotation(annotation, target, manual=False)
    print(f"{clip.id}: enlaces {_listing(links)}")
    return 0


def _find_task(client: Any, name: str) -> Any | None:
    return next((task for task in client.tasks.list() if task.name == name), None)


def _has_annotations(task: Any) -> bool:
    labeled = task.get_annotations()
    return bool(labeled.tracks or labeled.shapes or labeled.tags)


def _upload(clip: BenchClip, args: argparse.Namespace, client: Any) -> int:
    xml = _clip_xml(clip, args.source or args.bench_dir / ANNOTATIONS_SUBDIR)
    task = _find_task(client, clip.id)
    if task is not None and _has_annotations(task) and not args.force:
        print(f"FALLO {clip.id}: la tarea {task.id} ya tiene anotaciones (¿correcciones?); "
              f"--force para reemplazarlas")
        return 1
    if task is None:
        task = client.tasks.create_from_data(
            spec={"name": clip.id, "labels": cvat_labels()},
            resources=[str(args.bench_dir / CLIPS_SUBDIR / clip.file)],
        )
    elif updates := _label_updates(task)[0]:
        task.update({"labels": updates})
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "annotations.xml"
        path.write_text(xml, encoding="utf-8")
        task.import_annotations(format_name="CVAT 1.1", filename=str(path))
    print(f"{clip.id}: subido a la tarea {task.id}")
    return 0


def _download(clip: BenchClip, args: argparse.Namespace, client: Any) -> int:
    task = _find_task(client, clip.id)
    if task is None:
        print(f"FALLO {clip.id}: no hay ninguna tarea de CVAT con ese nombre")
        return 1
    with tempfile.TemporaryDirectory() as tmp:
        args.export_file = Path(tmp) / f"{clip.id}.zip"
        task.export_dataset(format_name="CVAT for video 1.1", filename=str(args.export_file),
                            include_images=False)
        return _import(clip, args)


def _label_updates(task: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """Label patches the task needs and what they add, readable (attribute names, court node names)."""
    labels = task.get_labels()
    updates = label_attribute_updates([(lab.id, lab.name, [a.name for a in lab.attributes]) for lab in labels])
    names = sorted({a["name"] for u in updates for a in u["attributes"]})
    court = next((lab for lab in labels if lab.name == COURT_LABEL), None)
    rename = court_label_update(court.id, [(n.id, n.name) for n in court.sublabels], svg=court.svg) if court else None
    if rename:
        updates.append(rename)
        names.append("nombres de los nodos de la pista")
    return updates, names


def _court_nodes(court: Any) -> dict[int, str]:
    """Landmark id of every node of the task's court skeleton, by its label id."""
    return {n.id: landmark_of(n.name) or n.name for n in court.sublabels}


def _update_labels(clip_ids: list[str], explicit: bool, dry_run: bool, client: Any) -> int:
    """Add the missing label attributes to each clip's task; a named clip without a task fails."""
    tasks = {task.name: task for task in client.tasks.list()}
    updated = current = missing = 0
    for clip_id in tqdm(clip_ids, desc="etiquetas", unit="tarea"):
        task = tasks.get(clip_id)
        if task is None:
            missing += 1
            print(f"{clip_id}: sin tarea en CVAT")
            continue
        updates, names = _label_updates(task)
        if not updates:
            current += 1
            print(f"{clip_id}: tarea {task.id} al día")
            continue
        updated += 1
        print(f"{clip_id}: tarea {task.id} {'necesita' if dry_run else 'actualizada con'} {', '.join(names)}")
        if not dry_run:
            task.update({"labels": updates})
    print(f"{'por actualizar' if dry_run else 'actualizadas'}: {updated} · al día: {current} · sin tarea: {missing}")
    return 1 if explicit and missing else 0


def _court_draft(clip: BenchClip, args: argparse.Namespace, client: Any) -> int:
    task = _find_task(client, clip.id)
    if task is None:
        print(f"FALLO {clip.id}: no hay ninguna tarea de CVAT con ese nombre")
        return 1
    court = next((label for label in task.get_labels() if label.name == COURT_LABEL), None)
    tracks = [t.to_dict() for t in task.get_annotations().tracks if court and t.label_id == court.id]
    if not tracks:
        print(f"FALLO {clip.id}: la tarea no tiene ningún esqueleto court; coloca al menos 4 nodos "
              f"en un fotograma clave y vuelve a ejecutarlo")
        return 1
    sublabels = _court_nodes(court)
    changed, added = [], 0
    for track in tracks:
        drafted, report = draft_court_track(track, sublabels, width=clip.width, height=clip.height)
        for r in report:
            note = r.skipped or f"+{r.added} nodos propuestos" + (f", {r.hidden} cerrados como outside" if r.hidden else "")
            print(f"{clip.id}: fotograma clave {r.frame} (0-based, como en el XML): {r.placed} colocados, {note}")
        if drafted != track:
            changed.append(drafted)
        added += sum(r.added for r in report)
    if changed and not args.dry_run:
        task.update_annotations({"tracks": changed})
    print(f"{clip.id}: {'por proponer' if args.dry_run else 'propuestos'} {added} nodos en la tarea {task.id}")
    return 0


def _annotated_frames(track: dict[str, Any]) -> set[int]:
    """Frames (from 1) where the court skeleton has a measured node: what a draft would replace."""
    return {s["frame"] + 1 for e in track["elements"] for s in e["shapes"] if not s["outside"]}


def _court_propagate(clip: BenchClip, args: argparse.Namespace, client: Any) -> int:
    path = args.anchors or args.bench_dir / "court-anchors" / f"{clip.id}.json"
    try:
        anchors = load_anchors(path)
        task = _find_task(client, clip.id)
        if task is None:
            raise ValueError("no hay ninguna tarea de CVAT con ese nombre")
        court = next((label for label in task.get_labels() if label.name == COURT_LABEL), None)
        tracks = [t.to_dict() for t in task.get_annotations().tracks if court and t.label_id == court.id]
        if len(tracks) != 1:
            raise ValueError(f"la tarea tiene {len(tracks)} esqueletos court y hace falta exactamente uno "
                             f"(dibuja uno en cualquier fotograma si no hay ninguno)")
        cfg = get_config().court_tracking
        with tqdm(total=clip.frames, desc=f"{clip.id} (lectura)", unit="frame", mininterval=5) as bar:
            grays, scale = grey_frames(args.bench_dir / CLIPS_SUBDIR / clip.file, clip, cfg,
                                       progress_cb=lambda done: bar.update(done - bar.n))
        segments = load_segments(args.bench_dir / ANNOTATIONS_SUBDIR / clip.id, clip_id=clip.id, n_frames=clip.frames)
        not_live = [s for s in segments if s.kind != SegmentKind.LIVE]
        inside = sorted(f for f in args.frames if any(s.start <= f <= s.end for s in not_live))
        if inside:
            raise ValueError(f"los fotogramas {inside} caen en tramos que segments.json no marca como directo: "
                             f"la pista se cierra ahí")
        drafts = draft_keypoints(grays, anchors, args.frames, scale=scale, frame_size=(clip.width, clip.height), cfg=cfg)
    except (OSError, ValueError) as err:
        print(f"FALLO {clip.id}: {err}")
        return 1
    missing = sorted(set(args.frames) - set(drafts))
    for frame in missing:
        print(f"FALLO {clip.id}: fotograma {frame}: la cadena desde las anclas no llega (otro plano o sin movimiento fiable)")
    if missing:
        return 1
    close_at = [s.start for s in not_live]
    sublabels = _court_nodes(court)
    lost = sorted(_annotated_frames(tracks[0]) - set(drafts))
    if lost:
        print(f"AVISO {clip.id}: se pierden las anotaciones de los fotogramas {lost}: inclúyelos en --frames "
              f"o recupéralos del banco")
    track = propagated_court_track(tracks[0], sublabels, drafts, close_at=close_at)
    for frame in sorted(drafts):
        print(f"{clip.id}: fotograma {frame} (0-based {frame - 1}): {len(drafts[frame])} nodos propuestos")
    if not args.dry_run:
        task.update_annotations({"tracks": [track]})
    print(f"{clip.id}: {'por proponer' if args.dry_run else 'propuestos'} {sum(map(len, drafts.values()))} nodos "
          f"en {len(drafts)} fotogramas de la tarea {task.id} (los anteriores se sustituyen)")
    return 0


def main(argv: list[str] | None = None, client_factory: ClientFactory | None = None) -> int:
    make_output_safe()
    args = _parser().parse_args(argv)
    if args.command == "labels":
        print(json.dumps(cvat_labels(), ensure_ascii=False, indent=1))
        return 0
    manifest = load_manifest(args.manifest)
    if args.command == "update-labels":
        ids = [manifest.get(c).id for c in args.clips] or [c.id for c in manifest.clips]
        with (client_factory or cvat_client_from_env)() as client:
            return _update_labels(ids, bool(args.clips), args.dry_run, client)
    clip = manifest.get(args.clip)
    if args.command in ("export", "import", "link"):
        return {"export": _export, "import": _import, "link": _link}[args.command](clip, args)
    with (client_factory or cvat_client_from_env)() as client:
        run = {"upload": _upload, "download": _download, "court-draft": _court_draft,
               "court-propagate": _court_propagate}[args.command]
        return run(clip, args, client)


if __name__ == "__main__":
    sys.exit(main())
