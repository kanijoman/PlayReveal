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
