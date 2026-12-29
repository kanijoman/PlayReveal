"""Smoke test (#158): the analysis that a plain install does, with its real models, on a clip of the bench.

Needs the weights of the default detector, of the court lines and of how people look (docs/OPERATIONS.md) and the bench clip
domusa-caceres-1 (data/bench, outside git).
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from playreveal.config import Phase1Config
from playreveal.evaluation.bench import load_manifest
from playreveal.evaluation.people import load_people, people_scores
from playreveal.evaluation.pipeline_adapter import timeline_to_prediction
from playreveal.export.track_exporter import read_timeline
from playreveal.metrics.quality import CalibrationSource
from playreveal.pipeline.phase1 import Phase1Pipeline, Phase1Result
from playreveal.pipeline.weights import missing_weights
from playreveal.tables import IS_PLAYER

_CFG = Phase1Config(target_fps=5.0)  # 21 s of video: a hundred frames
_VIDEO = _CFG.bench_dir / "clips" / "domusa-caceres-1.mp4"
_MISSING = [path.name for path in missing_weights(_CFG)]

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.skipif(bool(_MISSING), reason=f"weights not found: {', '.join(_MISSING)}"),
    pytest.mark.skipif(not _VIDEO.is_file(), reason=f"bench clip not found: {_VIDEO}"),
]


@pytest.fixture(scope="module")
def result(tmp_path_factory: pytest.TempPathFactory) -> Phase1Result:
    cfg = _CFG.model_copy(update={"output_dir": tmp_path_factory.mktemp("analysis")})
    return Phase1Pipeline(cfg).run(_VIDEO)


def test_the_court_is_found_and_most_of_those_who_play_are_on_it(result: Phase1Result) -> None:
    assert result.success and result.errors == [] and result.timeline_path is not None
    report = result.quality_report
    assert report is not None and report.calibration_source is CalibrationSource.AUTOMATIC
    assert (report.court_frames_ratio or 0.0) > 0.95

    # Of each frame, but those with nobody on the court.
    people = read_timeline(result.timeline_path).records.filter(IS_PLAYER, pl.col("is_in_court")).group_by("frame_idx").len()["len"]
    # Ten players; so few frames a second lose the tracker some.
    counts = [*people, *[0] * (report.total_frames - len(people))]
    assert 6 <= np.median(counts) <= 11


def test_the_two_teams_and_the_referees_are_told_apart(result: Phase1Result) -> None:
    """#199: those labelled one by one in the clip. The weights know its match, so this says that all is in place, and not
    how good it is with others (docs/evaluaciones/2026-12-28_equipos.md)."""
    assert result.timeline_path is not None
    timeline, clips = read_timeline(result.timeline_path), load_manifest(_CFG.bench_manifest_path).clips
    clip = next(clip for clip in clips if clip.id == _VIDEO.stem)
    prediction = timeline_to_prediction(timeline, clip=clip)
    step = round(clip.fps / timeline.fps)
    labelled = [person for person in load_people(_CFG.bench_people_path, clips)[clip.id] if (person.frame - 1) % step == 0]
    scores = people_scores(labelled, prediction.boxes, prediction.teams, iou_threshold=0.5)
    assert scores is not None and scores.players.total >= 10
    # So few frames a second lose the tracker one out of five players; of those it follows, all are with their team.
    assert (scores.players.share or 0) > 0.7 and (scores.referees.share or 1) > 0.8
    red, blue = (int(timeline.teams[0].shirt[n:n + 2], 16) for n in (1, 5))
    assert red > 1.5 * blue and len(list((result.timeline_path.parent / "teams").glob("*.jpg"))) == 8  # one in red, one in black
