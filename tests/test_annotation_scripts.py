"""Tests for scripts/preannotate_sam.py and scripts/cvat_bench.py (fake SAM, synthetic bench)."""

from __future__ import annotations

import importlib.util
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from playreveal.config import PreannotationConfig
from playreveal.court.landmarks import COURT_LANDMARKS
from playreveal.evaluation.annotations import (
    AnnotatedBox,
    ClipAnnotation,
    Segment,
    SegmentKind,
    TrackAttributes,
    TrackClass,
    load_annotation,
    save_annotation,
)
from playreveal.evaluation.bench import BenchClip, BenchManifest, ClipKind, save_manifest
from playreveal.evaluation.cvat import annotation_to_cvat_xml
from playreveal.evaluation.cvat_template import NODE_NAMES
from playreveal.evaluation.preannotation import SamFrame
from tests.cvat_fakes import FakeClient as _FakeClient

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_script", _SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[f"{name}_script"] = module
    spec.loader.exec_module(module)
    return module


def _manifest(tmp_path: Path, ids: tuple[str, ...] = ("c1",)) -> Path:
    clips = [BenchClip(id=i, game_id="g", file=f"{i}.mp4", sha256="0" * 64, fps=30.0, frames=6,
                       width=320, height=180, kind=ClipKind.BROADCAST, source="s", rights="r")
             for i in ids]
    path = tmp_path / "manifest.json"
    save_manifest(BenchManifest(clips=clips), path)
    return path


def _fake_runner(video_path: Path, prompts: list[str], *, model_id: str, device: str,
                 chunk_frames: int, stitch_iou: float, max_objects: int,
                 vram_fraction: float, stitch_grace_frames: int, person_prompts: frozenset[str]):
    assert video_path.suffix == ".mp4" and "basketball player" in prompts
    assert stitch_grace_frames == PreannotationConfig().stitch_grace_frames  # the config reaches the runner
    assert person_prompts == {"basketball player", "referee"}  # people only: never ball or hoop
    for idx in range(6):
        ids = [5] if idx < 3 else []
        yield SamFrame(frame_idx=idx, object_ids=ids, boxes_xyxy=[(10.0, 20.0, 50.0, 110.0)] * len(ids),
                       prompt_to_obj_ids={"basketball player": ids})


def test_preannotate_writes_bench_annotation_and_cvat_xml(tmp_path: Path) -> None:
    script = _load("preannotate_sam")
    out = tmp_path / "pre"
    code = script.main(["--bench-dir", str(tmp_path / "bench"), "--manifest", str(_manifest(tmp_path)),
                        "--out", str(out), "--device", "cpu"], runner=_fake_runner)
    assert code == 0
    annotation = load_annotation(out / "c1", clip_id="c1", n_frames=6)
    assert [b.frame for b in annotation.boxes] == [1, 2, 3]
    assert {b.cls for b in annotation.boxes} == {TrackClass.PLAYER}
    assert (out / "c1" / "cvat.xml").read_text(encoding="utf-8").startswith("<annotations>")


def test_cvat_labels_prints_json(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    script = _load("cvat_bench")
    assert script.main(["--manifest", str(_manifest(tmp_path)), "labels"]) == 0
    names = {label["name"] for label in json.loads(capsys.readouterr().out)}
    assert "court" in names and "player" in names


def test_cvat_import_from_zip_keeps_segments_and_validates(tmp_path: Path) -> None:
    script = _load("cvat_bench")
    bench_dir = tmp_path / "bench"
    target = bench_dir / "annotations" / "c1"
    save_annotation(
        ClipAnnotation(clip_id="c1", boxes=[AnnotatedBox(frame=1, track_id=1, x=0, y=0, w=5, h=5,
                                                         cls=TrackClass.BALL)],
                       segments=[Segment(start=1, end=6, kind=SegmentKind.LIVE)]),
        target,
    )
    corrected = ClipAnnotation(
        clip_id="c1",
        boxes=[AnnotatedBox(frame=f, track_id=2, x=10, y=20, w=40, h=90, cls=TrackClass.PLAYER)
               for f in (1, 2)],
        tracks={2: TrackAttributes(team="A", jersey="35")},
    )
    export = tmp_path / "export.zip"
    with zipfile.ZipFile(export, "w") as zf:
        zf.writestr("annotations.xml", annotation_to_cvat_xml(corrected, n_frames=6, width=320, height=180))

    code = script.main(["--bench-dir", str(bench_dir), "--manifest", str(_manifest(tmp_path)),
                        "import", "c1", str(export)])

    assert code == 0
    merged = load_annotation(target, clip_id="c1", n_frames=6)
    assert merged.boxes == corrected.boxes and merged.tracks == corrected.tracks
    assert merged.segments == [Segment(start=1, end=6, kind=SegmentKind.LIVE)]


def test_cvat_import_warns_about_inconsistent_attributes_but_still_imports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = _load("cvat_bench")
    bench_dir = tmp_path / "bench"
    corrected = ClipAnnotation(
        clip_id="c1",
        boxes=[AnnotatedBox(frame=1, track_id=2, x=10, y=20, w=40, h=90, cls=TrackClass.REFEREE)],
        tracks={2: TrackAttributes(team="arbitro", name="cabecera")},
    )
    export = tmp_path / "export.xml"
    export.write_text(annotation_to_cvat_xml(corrected, n_frames=6, width=320, height=180), encoding="utf-8")

    code = script.main(["--bench-dir", str(bench_dir), "--manifest", str(_manifest(tmp_path)),
                        "import", "c1", str(export)])

    out = capsys.readouterr().out
    assert code == 0 and "AVISO c1" in out and "árbitro con team" in out
    assert load_annotation(bench_dir / "annotations" / "c1", clip_id="c1", n_frames=6).tracks == corrected.tracks


def test_cvat_import_suggests_merging_cut_tracks_with_the_attributes_to_refill(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = _load("cvat_bench")
    boxes = [AnnotatedBox(frame=f, track_id=1, x=100, y=50, w=40, h=90, cls=TrackClass.PLAYER) for f in (1, 2)]
    boxes += [AnnotatedBox(frame=f, track_id=2, x=104, y=50, w=40, h=90, cls=TrackClass.PLAYER) for f in (4, 5)]
    corrected = ClipAnnotation(clip_id="c1", boxes=boxes, tracks={1: TrackAttributes(team="A", jersey="7")})
    export = tmp_path / "export.xml"
    export.write_text(annotation_to_cvat_xml(corrected, n_frames=6, width=320, height=180), encoding="utf-8")

    code = script.main(["--bench-dir", str(tmp_path / "bench"), "--manifest", str(_manifest(tmp_path)),
                        "import", "c1", str(export)])

    out = capsys.readouterr().out
    assert code == 0 and "SUGERENCIA c1: track 2" in out and "team=A jersey=7" in out


def test_cvat_export_from_preannotation(tmp_path: Path) -> None:
    script = _load("cvat_bench")
    pre = tmp_path / "pre"
    save_annotation(ClipAnnotation(clip_id="c1", boxes=[
        AnnotatedBox(frame=1, track_id=1, x=0, y=0, w=5, h=5, cls=TrackClass.BALL)]), pre / "c1")
    out = tmp_path / "c1.xml"
    code = script.main(["--manifest", str(_manifest(tmp_path)), "export", "c1",
                        "--source", str(pre), "--out", str(out)])
    assert code == 0 and 'label="ball"' in out.read_text(encoding="utf-8")


def test_preannotate_reports_frame_progress(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """SAM runs for minutes per clip: stderr shows the clip id and frames done out of the total."""
    script = _load("preannotate_sam")
    script.main(["--bench-dir", str(tmp_path / "bench"), "--manifest", str(_manifest(tmp_path)),
                 "--out", str(tmp_path / "pre"), "--device", "cpu"], runner=_fake_runner)
    err = capsys.readouterr().err
    assert "c1" in err and "6/6" in err



def _pre_args(tmp_path: Path, manifest: Path, *extra: str) -> list[str]:
    return ["--bench-dir", str(tmp_path / "bench"), "--manifest", str(manifest),
            "--out", str(tmp_path / "pre"), "--device", "cpu", *extra]


def test_preannotate_skips_clips_already_done_unless_forced(tmp_path: Path) -> None:
    """A multi-hour run can be resumed: finished clips (cvat.xml written) are not recomputed."""
    script = _load("preannotate_sam")
    manifest = _manifest(tmp_path)
    calls: list[str] = []

    def counting_runner(video_path: Path, prompts: list[str], **kwargs):
        calls.append(video_path.stem)
        yield from _fake_runner(video_path, prompts, **kwargs)

    assert script.main(_pre_args(tmp_path, manifest), runner=counting_runner) == 0
    assert script.main(_pre_args(tmp_path, manifest), runner=counting_runner) == 0
    assert calls == ["c1"]
    assert script.main(_pre_args(tmp_path, manifest, "--force"), runner=counting_runner) == 0
    assert calls == ["c1", "c1"]


def test_preannotate_failed_clip_does_not_stop_the_others(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = _load("preannotate_sam")
    manifest = _manifest(tmp_path, ids=("c1", "c2"))

    def flaky_runner(video_path: Path, prompts: list[str], **kwargs):
        if video_path.stem == "c1":
            raise RuntimeError("CUDA error: out of memory")
        yield from _fake_runner(video_path, prompts, **kwargs)

    assert script.main(_pre_args(tmp_path, manifest), runner=flaky_runner) == 1
    out = capsys.readouterr().out
    assert "FALLO c1" in out and "out of memory" in out
    assert (tmp_path / "pre" / "c2" / "cvat.xml").is_file()
    assert not (tmp_path / "pre" / "c1").exists()



def test_preannotate_drops_court_sized_ball_boxes(tmp_path: Path) -> None:
    script = _load("preannotate_sam")

    def court_as_ball(video_path: Path, prompts: list[str], **kwargs):
        yield SamFrame(frame_idx=0, object_ids=[1, 2], boxes_xyxy=[(0.0, 0.0, 300.0, 150.0), (10.0, 10.0, 20.0, 20.0)],
                       prompt_to_obj_ids={"basketball": [1, 2]})
        for idx in range(1, 6):
            yield SamFrame(frame_idx=idx, object_ids=[], boxes_xyxy=[], prompt_to_obj_ids={})

    script.main(_pre_args(tmp_path, _manifest(tmp_path)), runner=court_as_ball)
    annotation = load_annotation(tmp_path / "pre" / "c1", clip_id="c1", n_frames=6)
    assert [b.track_id for b in annotation.boxes] == [2]


def _pre_annotation(tmp_path: Path) -> Path:
    pre = tmp_path / "pre"
    save_annotation(ClipAnnotation(clip_id="c1", boxes=[
        AnnotatedBox(frame=f, track_id=1, x=10, y=20, w=40, h=90, cls=TrackClass.PLAYER) for f in (1, 2, 3)]),
        pre / "c1")
    return pre


def test_cvat_upload_creates_the_task_with_video_labels_and_annotations(tmp_path: Path) -> None:
    script = _load("cvat_bench")
    client = _FakeClient()
    code = script.main(["--bench-dir", str(tmp_path / "bench"), "--manifest", str(_manifest(tmp_path)),
                        "upload", "c1", "--source", str(_pre_annotation(tmp_path))], client_factory=lambda: client)
    assert code == 0
    (created,) = client.tasks.created
    assert created["spec"]["name"] == "c1"
    assert {label["name"] for label in created["spec"]["labels"]} >= {"player", "court"}
    assert created["resources"] == [str(tmp_path / "bench" / "clips" / "c1.mp4")]
    assert 'label="player"' in (client.tasks.items[0].xml or "")


def test_cvat_upload_never_overwrites_a_task_that_has_annotations(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Re-uploading the SAM draft must not wipe a person's corrections."""
    script = _load("cvat_bench")
    client = _FakeClient()
    args = ["--bench-dir", str(tmp_path / "bench"), "--manifest", str(_manifest(tmp_path)),
            "upload", "c1", "--source", str(_pre_annotation(tmp_path))]
    assert script.main(args, client_factory=lambda: client) == 0
    client.tasks.items[0].xml = client.tasks.items[0].xml.replace('xtl="10.0"', 'xtl="99.0"')  # "corrected"
    corrected = client.tasks.items[0].xml

    assert script.main(args, client_factory=lambda: client) == 1
    assert client.tasks.items[0].xml == corrected
    assert len(client.tasks.created) == 1
    assert "--force" in capsys.readouterr().out
    assert script.main([*args, "--force"], client_factory=lambda: client) == 0
    assert client.tasks.items[0].xml != corrected


def test_cvat_download_imports_the_task_into_the_bench(tmp_path: Path) -> None:
    script = _load("cvat_bench")
    client = _FakeClient()
    bench_dir = tmp_path / "bench"
    common = ["--bench-dir", str(bench_dir), "--manifest", str(_manifest(tmp_path))]
    script.main([*common, "upload", "c1", "--source", str(_pre_annotation(tmp_path))], client_factory=lambda: client)

    assert script.main([*common, "download", "c1"], client_factory=lambda: client) == 0
    annotation = load_annotation(bench_dir / "annotations" / "c1", clip_id="c1", n_frames=6)
    assert [b.frame for b in annotation.boxes] == [1, 2, 3]


def test_cvat_download_without_a_task_fails_with_a_clear_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = _load("cvat_bench")
    code = script.main(["--bench-dir", str(tmp_path / "bench"), "--manifest", str(_manifest(tmp_path)),
                        "download", "c1"], client_factory=_FakeClient)
    assert code == 1
    assert "c1" in capsys.readouterr().out


def test_cvat_client_requires_the_env_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    script = _load("cvat_bench")
    for name in ("CVAT_URL", "CVAT_USER", "CVAT_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(SystemExit, match="CVAT_USER"):
        script.cvat_client_from_env()



def _write_xml(tmp_path: Path, annotation: ClipAnnotation, n_frames: int = 6) -> Path:
    path = tmp_path / "export.xml"
    path.write_text(annotation_to_cvat_xml(annotation, n_frames=n_frames, width=320, height=180), encoding="utf-8")
    return path


def test_cvat_first_import_keeps_manual_json(tmp_path: Path) -> None:
    """Segments annotated by hand before the first import (no tracks.txt yet) survive it."""
    script = _load("cvat_bench")
    target = tmp_path / "bench" / "annotations" / "c1"
    target.mkdir(parents=True)
    (target / "segments.json").write_text('[{"start": 1, "end": 6, "kind": "live"}]', encoding="utf-8")
    xml = _write_xml(tmp_path, ClipAnnotation(clip_id="c1", boxes=[
        AnnotatedBox(frame=1, track_id=1, x=0, y=0, w=5, h=5, cls=TrackClass.BALL)]))
    assert script.main(["--bench-dir", str(tmp_path / "bench"), "--manifest", str(_manifest(tmp_path)),
                        "import", "c1", str(xml)]) == 0
    merged = load_annotation(target, clip_id="c1", n_frames=6)
    assert merged.segments == [Segment(start=1, end=6, kind=SegmentKind.LIVE)]


def test_cvat_import_out_of_range_leaves_the_bench_untouched(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = _load("cvat_bench")
    target = tmp_path / "bench" / "annotations" / "c1"
    original = ClipAnnotation(clip_id="c1", boxes=[
        AnnotatedBox(frame=1, track_id=1, x=0, y=0, w=5, h=5, cls=TrackClass.BALL)])
    save_annotation(original, target)
    before = {p.name: p.read_bytes() for p in target.iterdir()}
    too_long = ClipAnnotation(clip_id="c1", boxes=[
        AnnotatedBox(frame=1, track_id=2, x=0, y=0, w=5, h=5, cls=TrackClass.BALL)],
        keypoints={9: {"m_c": (10.0, 10.0)}})  # court keypoint past the clip's last frame
    xml = _write_xml(tmp_path, too_long, n_frames=12)
    code = script.main(["--bench-dir", str(tmp_path / "bench"), "--manifest", str(_manifest(tmp_path)),
                        "import", "c1", str(xml)])
    assert code == 1 and "FALLO c1" in capsys.readouterr().out
    assert {p.name: p.read_bytes() for p in target.iterdir()} == before


def test_preannotate_incomplete_clip_is_a_failure_and_not_marked_done(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A video that stops early must not be saved as finished (resume would skip it)."""
    script = _load("preannotate_sam")

    def short_runner(video_path: Path, prompts: list[str], **kwargs):
        yield from list(_fake_runner(video_path, prompts, **kwargs))[:3]

    assert script.main(_pre_args(tmp_path, _manifest(tmp_path)), runner=short_runner) == 1
    assert "FALLO c1" in capsys.readouterr().out
    assert not (tmp_path / "pre" / "c1" / "cvat.xml").exists()


def test_preannotate_force_invalidates_the_done_marker_first(tmp_path: Path) -> None:
    script = _load("preannotate_sam")
    manifest = _manifest(tmp_path)
    assert script.main(_pre_args(tmp_path, manifest), runner=_fake_runner) == 0

    def broken(video_path: Path, prompts: list[str], **kwargs):
        raise RuntimeError("CUDA error: out of memory")
        yield  # pragma: no cover

    assert script.main(_pre_args(tmp_path, manifest, "--force"), runner=broken) == 1
    assert not (tmp_path / "pre" / "c1" / "cvat.xml").exists()


class _LegacyTask:
    """A CVAT task created before the `name` attribute: its labels are fixed, updates add attributes."""

    def __init__(self, task_id: int, name: str, *, with_name: bool = False) -> None:
        self.id, self.name = task_id, name
        people = ["team", "jersey", *(["name"] if with_name else [])]
        self.labels = {"player": (1, people), "referee": (2, list(people)), "other_person": (3, [])}
        self.updates: list[dict] = []

    def get_labels(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(id=i, name=n, attributes=[SimpleNamespace(name=a) for a in attrs])
                for n, (i, attrs) in self.labels.items()]

    def update(self, payload: dict) -> None:
        self.updates.append(payload)
        by_id = {i: n for n, (i, _) in self.labels.items()}
        for label in payload["labels"]:
            self.labels[by_id[label["id"]]][1].extend(a["name"] for a in label["attributes"])


def _labels_client() -> _FakeClient:
    client = _FakeClient()
    client.tasks.items = [_LegacyTask(1, "c1"), _LegacyTask(2, "c2", with_name=True)]
    return client


def _update_labels(tmp_path: Path, client: _FakeClient, *extra: str) -> int:
    ids = ("c1", "c2", "c3")
    return _load("cvat_bench").main(
        ["--bench-dir", str(tmp_path / "bench"), "--manifest", str(_manifest(tmp_path, ids)),
         "update-labels", *extra], client_factory=lambda: client)


def test_update_labels_adds_the_missing_attribute_only_to_tasks_that_lack_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    client = _labels_client()
    assert _update_labels(tmp_path, client) == 0  # c3 has no task: reported, not an error
    c1, c2 = client.tasks.items
    (update,) = c1.updates
    assert [(lab["id"], [a["name"] for a in lab["attributes"]]) for lab in update["labels"]] == [
        (1, ["name"]), (2, ["name"])]
    assert c2.updates == []
    out = capsys.readouterr().out
    assert "c1" in out and "c2" in out and "c3" in out


def test_update_labels_is_idempotent(tmp_path: Path) -> None:
    client = _labels_client()
    _update_labels(tmp_path, client)
    _update_labels(tmp_path, client)
    assert len(client.tasks.items[0].updates) == 1


def test_update_labels_dry_run_changes_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    client = _labels_client()
    assert _update_labels(tmp_path, client, "--dry-run") == 0
    assert all(task.updates == [] for task in client.tasks.items)
    assert "c1" in capsys.readouterr().out


def test_update_labels_with_clips_touches_only_those_and_fails_when_one_has_no_task(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    client = _labels_client()
    assert _update_labels(tmp_path, client, "c2", "c3") == 1
    assert all(task.updates == [] for task in client.tasks.items)
    assert "c3" in capsys.readouterr().out


class _CourtIdsTask(_LegacyTask):
    """A task whose court skeleton was created with the landmark ids as node names (before #179)."""

    def __init__(self, task_id: int, name: str) -> None:
        super().__init__(task_id, name, with_name=True)
        self.nodes = {100 + i: lm.id for i, lm in enumerate(COURT_LANDMARKS)}

    def get_labels(self) -> list[SimpleNamespace]:
        court = SimpleNamespace(id=9, name="court", attributes=[], svg="<svg/>",
                                sublabels=[SimpleNamespace(id=i, name=n) for i, n in self.nodes.items()])
        return [*super().get_labels(), court]

    def update(self, payload: dict) -> None:
        self.updates.append(payload)
        for label in payload["labels"]:
            self.nodes |= {s["id"]: s["name"] for s in label.get("sublabels", [])}


def test_update_labels_gives_the_court_nodes_their_readable_names_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    client = _FakeClient()
    task = _CourtIdsTask(1, "c1")
    client.tasks.items = [task]
    assert _update_labels(tmp_path, client, "c1") == 0
    ((court,),) = [update["labels"] for update in task.updates]
    assert court["id"] == 9 and court["svg"] == "<svg/>"
    assert task.nodes == {100 + i: NODE_NAMES[lm.id] for i, lm in enumerate(COURT_LANDMARKS)}
    assert "nodos de la pista" in capsys.readouterr().out
    assert _update_labels(tmp_path, client, "c1") == 0 and len(task.updates) == 1


def test_upload_renames_the_nodes_of_an_existing_task_before_sending_them_regression(tmp_path: Path) -> None:
    """The file carries the readable names, and CVAT refuses it in a task whose nodes still have the ids."""
    client, nodes_at_import = _FakeClient(), []
    task = _CourtIdsTask(1, "c1")
    task.get_annotations = lambda: SimpleNamespace(tracks=[1], shapes=[], tags=[])
    task.import_annotations = lambda **kwargs: nodes_at_import.append(dict(task.nodes))
    client.tasks.items = [task]
    assert _load("cvat_bench").main(
        ["--bench-dir", str(tmp_path / "bench"), "--manifest", str(_manifest(tmp_path)), "upload", "c1",
         "--source", str(_pre_annotation(tmp_path)), "--force"], client_factory=lambda: client) == 0
    assert nodes_at_import == [{100 + i: NODE_NAMES[lm.id] for i, lm in enumerate(COURT_LANDMARKS)}]
