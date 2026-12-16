"""scripts/cvat_bench.py: identity links (links.json, `link` command) survive and shape every import (#91)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from playreveal.evaluation.annotations import (
    AnnotatedBox,
    ClipAnnotation,
    TrackAttributes,
    TrackClass,
    load_annotation,
)
from playreveal.evaluation.bench import BenchClip, BenchManifest, ClipKind, save_manifest
from playreveal.evaluation.cvat import annotation_to_cvat_xml

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "cvat_bench.py"


def _script():
    spec = importlib.util.spec_from_file_location("cvat_bench_links", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["cvat_bench_links"] = module
    spec.loader.exec_module(module)
    return module


def _setup(tmp_path: Path) -> tuple[list[str], Path, Path]:
    clip = BenchClip(id="c1", game_id="g", file="c1.mp4", sha256="0" * 64, fps=30.0, frames=6, width=320,
                     height=180, kind=ClipKind.BROADCAST, source="s", rights="r")
    manifest = tmp_path / "manifest.json"
    save_manifest(BenchManifest(clips=[clip]), manifest)
    boxes = [AnnotatedBox(frame=f, track_id=tid, x=10, y=20, w=40, h=90, cls=TrackClass.PLAYER)
             for tid, frames in ((3, (1, 2)), (65, (5, 6))) for f in frames]
    xml = tmp_path / "export.xml"
    xml.write_text(annotation_to_cvat_xml(
        ClipAnnotation(clip_id="c1", boxes=boxes, tracks={3: TrackAttributes(team="Domusa", jersey="21")}),
        n_frames=6, width=320, height=180), encoding="utf-8")
    return ["--bench-dir", str(tmp_path / "bench"), "--manifest", str(manifest)], xml, tmp_path / "bench" / "annotations" / "c1"


def test_link_command_stores_the_group_and_joins_the_current_annotation(tmp_path: Path) -> None:
    script, (base, xml, target) = _script(), _setup(tmp_path)
    assert script.main([*base, "import", "c1", str(xml)]) == 0
    assert script.main([*base, "link", "c1", "3:65"]) == 0
    assert json.loads((target / "links.json").read_text(encoding="utf-8")) == [[3, 65]]
    joined = load_annotation(target, clip_id="c1", n_frames=6)
    assert {b.track_id for b in joined.boxes} == {3}


def test_links_are_applied_again_by_every_later_import(tmp_path: Path) -> None:
    """Regression: a fresh CVAT download brings track 65 back; the stored link joins it again."""
    script, (base, xml, target) = _script(), _setup(tmp_path)
    script.main([*base, "import", "c1", str(xml)])
    script.main([*base, "link", "c1", "3:65"])
    assert script.main([*base, "import", "c1", str(xml)]) == 0
    again = load_annotation(target, clip_id="c1", n_frames=6)
    assert {b.track_id for b in again.boxes} == {3} and len(again.boxes) == 4
    assert again.tracks == {3: TrackAttributes(team="Domusa", jersey="21")}


def test_link_extends_a_group_and_rejects_bad_specs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script, (base, xml, target) = _script(), _setup(tmp_path)
    script.main([*base, "import", "c1", str(xml)])
    script.main([*base, "link", "c1", "3:65", "62:66"])
    script.main([*base, "link", "c1", "3:70"])
    assert json.loads((target / "links.json").read_text(encoding="utf-8")) == [[3, 65, 70], [62, 66]]
    assert script.main([*base, "link", "c1", "3-65"]) == 1
    assert "3-65" in capsys.readouterr().out


def test_an_impossible_link_is_reported_by_import_without_blocking(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script, (base, xml, target) = _script(), _setup(tmp_path)
    target.mkdir(parents=True)
    (target / "links.json").write_text("[[3, 3]]", encoding="utf-8")
    assert script.main([*base, "import", "c1", str(xml)]) == 1
    assert "links.json" in capsys.readouterr().out


def test_link_before_the_first_import_only_stores_the_group(tmp_path: Path) -> None:
    """Links can be declared while the clip is still being annotated; the first import applies them."""
    script, (base, xml, target) = _script(), _setup(tmp_path)
    assert script.main([*base, "link", "c1", "3:65"]) == 0
    assert not (target / "tracks.txt").exists()  # no half-made annotation that would break verify
    assert script.main([*base, "import", "c1", str(xml)]) == 0
    assert {b.track_id for b in load_annotation(target, clip_id="c1", n_frames=6).boxes} == {3}


def test_import_warns_only_about_the_live_play(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Regression: replay tracks (no team, crowds, duplicates) flooded the import with warnings."""
    script, (base, _, target) = _script(), _setup(tmp_path)
    target.mkdir(parents=True)
    (target / "segments.json").write_text(
        '[{"start": 1, "end": 2, "kind": "live"}, {"start": 3, "end": 6, "kind": "replay"}]', encoding="utf-8")
    boxes = [AnnotatedBox(frame=f, track_id=7, x=10, y=20, w=40, h=90, cls=TrackClass.PLAYER) for f in (4, 5)]
    xml = tmp_path / "replay.xml"
    xml.write_text(annotation_to_cvat_xml(ClipAnnotation(clip_id="c1", boxes=[
        AnnotatedBox(frame=1, track_id=3, x=10, y=20, w=40, h=90, cls=TrackClass.PLAYER), *boxes],
        tracks={3: TrackAttributes(team="Domusa")}), n_frames=6, width=320, height=180), encoding="utf-8")
    assert script.main([*base, "import", "c1", str(xml)]) == 0
    out = capsys.readouterr().out
    assert "sin team" not in out and "SUGERENCIA" not in out
