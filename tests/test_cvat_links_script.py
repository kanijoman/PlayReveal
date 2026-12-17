"""scripts/cvat_bench.py: identity links (links.json, `link` command) survive and shape every import (#91, #125)."""

from __future__ import annotations

import json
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
from tests.cvat_fakes import FakeClient
from tests.test_annotation_scripts import _load, _manifest

_DOMUSA_21 = TrackAttributes(team="Domusa", jersey="21")


def _tracks(spec: dict[int, tuple[tuple[int, ...], float]]) -> list[AnnotatedBox]:
    """{track id: (frames, x)} as player boxes; x makes the first box of every track its own."""
    return [AnnotatedBox(frame=f, track_id=tid, x=x, y=20, w=40, h=90, cls=TrackClass.PLAYER)
            for tid, (frames, x) in spec.items() for f in frames]


def _export(tmp_path: Path, spec: dict[int, tuple[tuple[int, ...], float]],
            tracks: dict[int, TrackAttributes] | None = None) -> Path:
    path = tmp_path / "export.xml"
    path.write_text(annotation_to_cvat_xml(
        ClipAnnotation(clip_id="c1", boxes=_tracks(spec), tracks=tracks or {}),
        n_frames=6, width=320, height=180), encoding="utf-8")
    return path


def _setup(tmp_path: Path) -> tuple[list[str], Path, Path]:
    """A 6-frame clip with the same player twice (3 before the cut, 65 after) and a second pair."""
    xml = _export(tmp_path, {3: ((1, 2), 10), 65: ((5, 6), 30), 62: ((1, 2), 50), 66: ((5, 6), 70), 70: ((3, 4), 90)},
                  {3: _DOMUSA_21})
    base = ["--bench-dir", str(tmp_path / "bench"), "--manifest", str(_manifest(tmp_path))]
    return base, xml, tmp_path / "bench" / "annotations" / "c1"


def _links_file(target: Path) -> dict:
    return json.loads((target / "links.json").read_text(encoding="utf-8"))


def test_link_command_stores_the_group_with_a_signature_per_track_and_joins_the_annotation(tmp_path: Path) -> None:
    script, (base, xml, target) = _load("cvat_bench"), _setup(tmp_path)
    assert script.main([*base, "import", "c1", str(xml)]) == 0
    assert script.main([*base, "link", "c1", "3:65"]) == 0
    stored = _links_file(target)
    assert stored["groups"] == [[3, 65]] and set(stored["signatures"]) == {"3", "65"}
    ids = {b.track_id for b in load_annotation(target, clip_id="c1", n_frames=6).boxes}
    assert 3 in ids and 65 not in ids


def test_links_are_applied_again_by_every_later_import(tmp_path: Path) -> None:
    """Regression: a fresh CVAT download brings track 65 back; the stored link joins it again."""
    script, (base, xml, target) = _load("cvat_bench"), _setup(tmp_path)
    script.main([*base, "import", "c1", str(xml)])
    script.main([*base, "link", "c1", "3:65"])
    assert script.main([*base, "import", "c1", str(xml)]) == 0
    again = load_annotation(target, clip_id="c1", n_frames=6)
    joined = [b for b in again.boxes if b.x in (10.0, 30.0)]  # the boxes of the old 3 and of the old 65
    assert len(joined) == 4 and {b.track_id for b in joined} == {3}
    assert again.tracks[3] == _DOMUSA_21


def test_link_extends_a_group_and_rejects_bad_specs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script, (base, xml, target) = _load("cvat_bench"), _setup(tmp_path)
    script.main([*base, "import", "c1", str(xml)])
    script.main([*base, "link", "c1", "3:65", "62:66"])
    script.main([*base, "link", "c1", "3:70"])
    assert _links_file(target)["groups"] == [[3, 65, 70], [62, 66]]
    assert script.main([*base, "link", "c1", "3-65"]) == 1
    assert "3-65" in capsys.readouterr().out


def test_link_to_a_track_that_does_not_exist_is_refused_and_stores_nothing(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Regression: any id was accepted and a wrong one was skipped silently on every import."""
    script, (base, xml, target) = _load("cvat_bench"), _setup(tmp_path)
    script.main([*base, "import", "c1", str(xml)])
    assert script.main([*base, "link", "c1", "3:99"]) == 1
    assert "99" in capsys.readouterr().out and not (target / "links.json").exists()


def test_an_impossible_link_is_reported_by_import_without_blocking(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script, (base, xml, target) = _load("cvat_bench"), _setup(tmp_path)
    target.mkdir(parents=True)
    (target / "links.json").write_text("[[3, 3]]", encoding="utf-8")
    assert script.main([*base, "import", "c1", str(xml)]) == 1
    assert "links.json" in capsys.readouterr().out


def test_link_before_the_first_import_only_stores_the_group(tmp_path: Path) -> None:
    """Links can be declared while the clip is still being annotated; the first import applies them."""
    script, (base, xml, target) = _load("cvat_bench"), _setup(tmp_path)
    assert script.main([*base, "link", "c1", "3:65"]) == 0
    assert not (target / "tracks.txt").exists()  # no half-made annotation that would break verify
    assert script.main([*base, "import", "c1", str(xml)]) == 0
    assert 65 not in {b.track_id for b in load_annotation(target, clip_id="c1", n_frames=6).boxes}


def test_a_stored_link_to_a_track_that_is_no_longer_there_is_a_warning_not_silence(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Regression: `domusa-caceres-1` kept `[[3, 65]]` after CVAT renumbered; 65 was gone and nothing was said."""
    script, (base, xml, target) = _load("cvat_bench"), _setup(tmp_path)
    target.mkdir(parents=True)
    (target / "links.json").write_text("[[3, 99]]", encoding="utf-8")
    assert script.main([*base, "import", "c1", str(xml)]) == 0
    assert "AVISO c1: enlace 3+99" in capsys.readouterr().out


def test_the_same_player_on_two_unlinked_tracks_is_a_warning_with_the_command_to_link_them(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script, base = _load("cvat_bench"), ["--bench-dir", str(tmp_path / "bench"), "--manifest", str(_manifest(tmp_path))]
    xml = _export(tmp_path, {3: ((1, 2), 10), 61: ((5, 6), 30)}, {3: _DOMUSA_21, 61: _DOMUSA_21})
    assert script.main([*base, "import", "c1", str(xml)]) == 0
    assert "AVISO c1" in (out := capsys.readouterr().out) and "link c1 3:61" in out
    assert script.main([*base, "link", "c1", "3:61"]) == 0
    capsys.readouterr()
    assert script.main([*base, "import", "c1", str(xml)]) == 0
    assert "link c1" not in capsys.readouterr().out  # linked: one person now


def _task_with(tmp_path: Path) -> tuple[FakeClient, list[str]]:
    """A fake CVAT task holding four tracks: 0 and 1 are other people, 2 and 3 are Domusa #21 before and after a cut."""
    pre = tmp_path / "pre"
    save_annotation(ClipAnnotation(
        clip_id="c1", boxes=_tracks({0: ((1, 2, 3, 4, 5, 6), 5), 1: ((1, 2, 3, 4, 5, 6), 15), 2: ((1, 2), 25),
                                     3: ((5, 6), 35)}),
        tracks={2: _DOMUSA_21, 3: _DOMUSA_21}), pre / "c1")
    client = FakeClient()
    base = ["--bench-dir", str(tmp_path / "bench"), "--manifest", str(_manifest(tmp_path))]
    assert _load("cvat_bench").main([*base, "upload", "c1", "--source", str(pre)], client_factory=lambda: client) == 0
    return client, base


def test_a_link_survives_deleting_a_track_in_cvat_and_downloading_again(tmp_path: Path) -> None:
    """Regression (#125): CVAT renumbers the tracks on every export; the link joined the wrong ones, silently."""
    script, (client, base) = _load("cvat_bench"), _task_with(tmp_path)
    target = tmp_path / "bench" / "annotations" / "c1"
    assert script.main([*base, "download", "c1"], client_factory=lambda: client) == 0
    assert script.main([*base, "link", "c1", "2:3"]) == 0
    client.tasks.items[0].delete_track(1)  # a duplicate deleted in CVAT: old 2 -> 1, old 3 -> 2

    assert script.main([*base, "download", "c1"], client_factory=lambda: client) == 0

    joined = load_annotation(target, clip_id="c1", n_frames=6)
    assert {b.track_id for b in joined.boxes} == {0, 1}
    assert sorted({b.x for b in joined.boxes if b.track_id == 1}) == [25.0, 35.0]  # the old 2 and the old 3
    assert _links_file(target)["groups"] == [[1, 2]]  # links.json follows the numbering it was applied to
    assert joined.tracks == {1: _DOMUSA_21}


def test_linking_again_repairs_a_link_whose_track_was_edited_in_cvat(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Review of #142: the import leaves the tracks apart and warns; repeating `link` joined nothing and
    kept the stale signature, so every later import warned again."""
    script, (base, xml, target) = _load("cvat_bench"), _setup(tmp_path)
    script.main([*base, "import", "c1", str(xml)])
    script.main([*base, "link", "c1", "3:65"])
    spec = {3: ((1, 2), 10), 65: ((5, 6), 31), 62: ((1, 2), 50), 66: ((5, 6), 70), 70: ((3, 4), 90)}
    edited = _export(tmp_path, spec, {3: _DOMUSA_21})  # the first box of 65 now starts at x=31
    capsys.readouterr()
    assert script.main([*base, "import", "c1", str(edited)]) == 0
    assert "AVISO c1: enlace 3+65" in capsys.readouterr().out
    assert 65 in {b.track_id for b in load_annotation(target, clip_id="c1", n_frames=6).boxes}  # left apart

    assert script.main([*base, "link", "c1", "3:65"]) == 0

    assert 65 not in {b.track_id for b in load_annotation(target, clip_id="c1", n_frames=6).boxes}
    assert _links_file(target)["signatures"]["65"][2] == 31.0
    capsys.readouterr()
    assert script.main([*base, "import", "c1", str(edited)]) == 0
    assert "enlace 3+65" not in capsys.readouterr().out
