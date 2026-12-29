"""People of the bench labelled one by one (#22): how well a candidate says what each one is."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from playreveal.config import Phase1Config
from playreveal.evaluation.annotations import AnnotatedBox, TrackClass
from playreveal.evaluation.bench import BenchClip, ClipKind, load_manifest
from playreveal.evaluation.people import Hits, LabelledPerson, Who, load_people, people_scores

pytestmark = pytest.mark.unit


def _clip(frames: int = 100) -> BenchClip:
    return BenchClip(id="c1", game_id="g1", file="c1.mp4", sha256="0" * 64, fps=30.0, frames=frames, width=100, height=100,
                     kind=ClipKind.BROADCAST, source="s", rights="r")


def _file(tmp_path: Path, *people: list[object]) -> Path:
    path = tmp_path / "people.json"
    path.write_text(json.dumps({"schema_version": 1, "clips": {"c1": people}}), encoding="utf-8")
    return path


def _person(who: Who, x: float = 0.0, frame: int = 1) -> LabelledPerson:
    return LabelledPerson(frame, x, 0.0, x + 10, 30.0, who)


def _box(track: int, x: float = 0.0, cls: TrackClass = TrackClass.PLAYER, frame: int = 1) -> AnnotatedBox:
    return AnnotatedBox(frame=frame, track_id=track, x=x, y=0.0, w=10.0, h=30.0, cls=cls)


def _scores(labelled: list[LabelledPerson], boxes: list[AnnotatedBox], teams: dict[int, str]):  # noqa: ANN202
    scores = people_scores(labelled, boxes, teams, iou_threshold=0.5)
    assert scores is not None
    return scores


class TestTheFile:
    def test_what_it_has_of_each_person(self, tmp_path: Path) -> None:
        people = load_people(_file(tmp_path, [7, 1.0, 2.0, 11.5, 32.0, "home"]), [_clip()])
        assert people == {"c1": [LabelledPerson(7, 1.0, 2.0, 11.5, 32.0, Who.HOME)]} and people["c1"][0].box == (1.0, 2.0, 11.5, 32.0)

    def test_without_it_nobody_is_labelled(self, tmp_path: Path) -> None:
        assert load_people(tmp_path / "none.json", [_clip()]) == {}

    @pytest.mark.parametrize("person", [
        pytest.param([101, 0, 0, 1, 1, "home"], id="past the end of the clip"),
        pytest.param([0, 0, 0, 1, 1, "home"], id="frames count from 1"),
        pytest.param([5, 9, 0, 1, 1, "home"], id="inside out"),
        pytest.param([5, 0, 0, 1, 1, "coach"], id="a label that does not exist"),
    ])
    def test_whoever_does_not_fit_is_an_error(self, tmp_path: Path, person: list[object]) -> None:
        with pytest.raises(ValueError):
            load_people(_file(tmp_path, person), [_clip()])

    def test_that_of_the_repository_fits_its_clips(self) -> None:
        cfg = Phase1Config()
        people = load_people(cfg.bench_people_path, load_manifest(cfg.bench_manifest_path).clips)
        assert len(people) == len(json.loads(cfg.bench_people_path.read_text(encoding="utf-8"))["clips"]) > 20
        assert all({person.who for person in labelled} >= {Who.HOME, Who.AWAY} for labelled in people.values())


class TestScores:
    def test_the_two_teams_may_go_by_any_name(self) -> None:
        labelled = [_person(Who.HOME), _person(Who.AWAY, 50), _person(Who.AWAY, 80)]
        scores = _scores(labelled, [_box(1), _box(2, 50), _box(3, 80)], {1: "B", 2: "A", 3: "B"})
        assert scores.players == Hits(2, 3) and scores.players.share == pytest.approx(2 / 3)

    def test_a_player_who_is_missing_or_without_a_team_is_not_right(self) -> None:
        labelled = [_person(Who.HOME), _person(Who.HOME, 50), _person(Who.AWAY, 80)]
        assert _scores(labelled, [_box(2, 50), _box(3, 80)], {3: "A"}).players == Hits(1, 3)

    def test_referees_and_the_rest(self) -> None:
        labelled = [_person(Who.REFEREE), _person(Who.REFEREE, 50), _person(Who.OTHER, 80), _person(Who.OTHER, 200)]
        boxes = [_box(1, cls=TrackClass.REFEREE), _box(2, 50), _box(3, 80, TrackClass.OTHER_PERSON)]
        scores = _scores(labelled, boxes, {2: "A"})
        assert scores.referees == Hits(1, 2) and scores.others == Hits(2, 2)  # nobody at 200: that person was left out

    def test_the_box_that_counts_is_the_one_in_the_same_place_and_frame(self) -> None:
        boxes = [_box(1, frame=2), _box(2, x=6.0), _box(9, cls=TrackClass.BALL)]
        assert _scores([_person(Who.HOME)], boxes, {1: "A", 2: "A"}).players == Hits(0, 1)

    def test_a_single_team(self) -> None:
        assert _scores([_person(Who.AWAY)], [_box(1)], {1: "A"}).players == Hits(1, 1)
        assert _scores([_person(Who.AWAY)], [_box(1)], {}).players == Hits(0, 1)

    def test_nobody_labelled(self) -> None:
        assert people_scores([], [_box(1)], {1: "A"}, iou_threshold=0.5) is None
