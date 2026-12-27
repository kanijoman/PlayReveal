"""Smoke test (#158): the analysis that a plain install does, with its real models, on a clip of the bench.

Needs the weights of the default detector and of the court lines (docs/OPERATIONS.md) and the bench clip
domusa-caceres-1 (data/bench, outside git).
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from playreveal.config import Phase1Config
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
    # Ten players and two referees, that the detector takes for players; so few frames a second lose the tracker some.
    counts = [*people, *[0] * (report.total_frames - len(people))]
    assert 7 <= np.median(counts) <= 14
