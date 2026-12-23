"""scripts/cvat_bench.py import: what a CVAT export may and may not change in the bench (#127)."""

from __future__ import annotations

from pathlib import Path

import pytest

from playreveal.evaluation.annotations import (
    AnnotatedBox,
    ClipAnnotation,
    TrackAttributes,
    TrackClass,
    load_annotation,
    save_annotation,
)
from playreveal.evaluation.cvat import annotation_to_cvat_xml
from tests.test_annotation_scripts import _load, _manifest

_MANUAL = {  # valid, but not what the model would write back (compact, no trailing newline)
    "segments.json": b'[{"start":1,"end":6,"kind":"live"}]',
    "events.json": b'[{"frame":4,"kind":"shot"}]',
    "clock.json": b'[{"frame":2,"period":1,"clock_s":319.0}]',
}


def _export(tmp_path: Path) -> Path:
    boxes = [AnnotatedBox(frame=f, track_id=2, x=10, y=20, w=40, h=90, cls=TrackClass.PLAYER) for f in (1, 2)]
    corrected = ClipAnnotation(clip_id="c1", boxes=boxes, tracks={2: TrackAttributes(team="A", jersey="35")})
    path = tmp_path / "export.xml"
    path.write_text(annotation_to_cvat_xml(corrected, n_frames=6, width=320, height=180), encoding="utf-8")
    return path


def _bench(tmp_path: Path) -> tuple[list[str], Path]:
    base = ["--bench-dir", str(tmp_path / "bench"), "--manifest", str(_manifest(tmp_path))]
    return base, tmp_path / "bench" / "annotations" / "c1"


def _with_manual_files(target: Path, manual: dict[str, bytes]) -> None:
    target.mkdir(parents=True)
    for name, content in manual.items():
        (target / name).write_bytes(content)


def test_import_leaves_the_hand_edited_files_byte_identical(tmp_path: Path) -> None:
    """Regression: the manual parts went through the model and were rewritten (extra keys lost)."""
    script, (base, target) = _load("cvat_bench"), _bench(tmp_path)
    _with_manual_files(target, _MANUAL)
    assert script.main([*base, "import", "c1", str(_export(tmp_path))]) == 0
    assert {name: (target / name).read_bytes() for name in _MANUAL} == _MANUAL
    assert {b.track_id for b in load_annotation(target, clip_id="c1", n_frames=6).boxes} == {2}


def test_a_mistyped_key_in_a_manual_file_stops_the_import_before_writing(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Regression: `shotclock_s` for `shot_clock_s` was dropped without an error on the next import."""
    script, (base, target) = _load("cvat_bench"), _bench(tmp_path)
    _with_manual_files(target, {**_MANUAL, "clock.json": b'[{"frame":2,"period":1,"clock_s":3.0,"shotclock_s":18.0}]'})
    assert script.main([*base, "import", "c1", str(_export(tmp_path))]) == 1
    out = capsys.readouterr().out
    assert "FALLO c1" in out and "clock" in out and "shotclock_s" in out
    assert not (target / "tracks.txt").exists()


def _task_export(tmp_path: Path, *, name: str, size: int, boxes: tuple[int, ...] = (1, 2)) -> Path:
    """A CVAT-style export whose task declares its name and size, as the real server's does."""
    keyframes = "".join(
        f'<box frame="{f - 1}" keyframe="1" outside="0" occluded="0" xtl="10" ytl="20" xbr="50" ybr="110"/>'
        for f in boxes)
    path = tmp_path / "export.xml"
    path.write_text(
        f"<annotations><version>1.1</version><meta><task><name>{name}</name><size>{size}</size>"
        "<mode>interpolation</mode><original_size><width>320</width><height>180</height></original_size>"
        f'</task></meta><track id="0" label="player">{keyframes}'
        f'<box frame="{max(boxes)}" keyframe="1" outside="1" occluded="0" xtl="10" ytl="20" xbr="50" ybr="110"/>'
        "</track></annotations>", encoding="utf-8")
    return path


@pytest.mark.parametrize("on_disk", [{3: {"c_bl": (11.0, 21.0)}}, None])
def test_import_keeps_the_court_annotated_in_the_web_regression(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], on_disk: dict | None) -> None:
    """#184: the old draft of the CVAT task replaced the points a person had placed in the web (#183)."""
    script, (base, target) = _load("cvat_bench"), _bench(tmp_path)
    if on_disk:
        save_annotation(ClipAnnotation(clip_id="c1", keypoints=on_disk), target, manual=False)
    draft = ClipAnnotation(clip_id="c1", keypoints={2: {"c_bl": (99.0, 99.0), "c_tl": (5.0, 5.0)}}, boxes=[
        AnnotatedBox(frame=1, track_id=2, x=10, y=20, w=40, h=90, cls=TrackClass.PLAYER)])
    export = tmp_path / "export.xml"
    export.write_text(annotation_to_cvat_xml(draft, n_frames=6, width=320, height=180), encoding="utf-8")
    listed = tmp_path / "court-frames.json"
    listed.write_text('{"c1": [3]}', encoding="utf-8")
    assert script.main([*base, "--court-frames", str(listed), "import", "c1", str(export)]) == 0
    annotation = load_annotation(target, clip_id="c1", n_frames=6)
    assert annotation.keypoints == (on_disk or {}) and len(annotation.boxes) == 1
    assert "c1: la pista se anota en la web; no se importa la de CVAT" in capsys.readouterr().out


@pytest.mark.parametrize(("name", "size", "mentions"), [
    ("otro-clip", 6, ("otro-clip", "c1")),
    ("c1", 30, ("30", "6")),
])
def test_import_refuses_an_export_of_another_clip_and_force_overrides_it(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str, size: int, mentions: tuple[str, ...]) -> None:
    """Regression: `import c1 <zip of another clip>` replaced the reviewed annotation and exited with 0."""
    script, (base, target) = _load("cvat_bench"), _bench(tmp_path)
    export = _task_export(tmp_path, name=name, size=size)
    assert script.main([*base, "import", "c1", str(export)]) == 1
    out = capsys.readouterr().out
    assert "FALLO c1" in out and "--force" in out and all(text in out for text in mentions)
    assert not target.exists()
    assert script.main([*base, "import", "c1", str(export), "--force"]) == 0
    assert {b.track_id for b in load_annotation(target, clip_id="c1", n_frames=6).boxes} == {0}


def test_a_keyframe_beyond_the_clip_stops_the_import_even_with_force(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script, (base, target) = _load("cvat_bench"), _bench(tmp_path)
    export = _task_export(tmp_path, name="c1", size=30, boxes=(2, 3, 12))  # frame 12: past the 6-frame clip
    assert script.main([*base, "import", "c1", str(export), "--force"]) == 1
    assert "FALLO c1" in capsys.readouterr().out and not target.exists()


def test_import_of_a_file_that_is_not_a_cvat_export_is_a_readable_failure(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script, (base, _) = _load("cvat_bench"), _bench(tmp_path)
    broken = tmp_path / "broken.xml"
    broken.write_text("<annotations><track", encoding="utf-8")
    assert script.main([*base, "import", "c1", str(broken)]) == 1
    assert "FALLO c1" in capsys.readouterr().out


def test_import_warns_of_two_balls_in_a_frame(tmp_path: Path) -> None:
    """#131: the ground truth keeps one ball per frame; the cart ball is not annotated."""
    from playreveal.config import PreannotationConfig

    boxes = [AnnotatedBox(frame=f, track_id=t, x=10 + 100 * t, y=20, w=10, h=10, cls=TrackClass.BALL)
             for f in (1, 2) for t in (11, 25)]
    warnings = _load("cvat_bench")._warnings(ClipAnnotation(clip_id="c1", boxes=boxes), PreannotationConfig())
    assert any("más de 1 balón" in w and "tracks 11, 25" in w for w in warnings)
