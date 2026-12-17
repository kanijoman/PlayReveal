"""evaluate_clip: only the live play is scored, events included (playreveal/evaluation/report.py, #129)."""

from __future__ import annotations

import pytest

from playreveal.config import EvaluationConfig
from playreveal.evaluation.annotations import (
    AnnotatedBox,
    AnnotatedEvent,
    ClipAnnotation,
    Segment,
    SegmentKind,
    TrackClass,
)
from playreveal.evaluation.bench import BenchClip, ClipKind
from playreveal.evaluation.predictions import ClipPrediction
from playreveal.evaluation.report import evaluate_clip

pytestmark = pytest.mark.unit

_CLIP = BenchClip(id="c1", game_id="g", file="c1.mp4", sha256="0" * 64, fps=30.0, frames=10, width=320,
                  height=180, kind=ClipKind.BROADCAST, source="s", rights="r")
_LIVE_THEN_REPLAY = [Segment(start=1, end=5, kind=SegmentKind.LIVE), Segment(start=6, end=10, kind=SegmentKind.REPLAY)]


def _events(*frames: int) -> list[AnnotatedEvent]:
    return [AnnotatedEvent(frame=f, kind="shot") for f in frames]


def _truth(events: list[AnnotatedEvent], segments: list[Segment]) -> ClipAnnotation:
    boxes = [AnnotatedBox(frame=f, track_id=1, x=10, y=20, w=40, h=90, cls=TrackClass.PLAYER) for f in range(1, 11)]
    return ClipAnnotation(clip_id="c1", boxes=boxes, events=events, segments=segments)


def _score(truth: ClipAnnotation, predicted: list[AnnotatedEvent]):
    return evaluate_clip(_CLIP, truth, ClipPrediction(clip_id="c1", events=predicted), EvaluationConfig()).events


def test_a_shot_and_its_replay_both_predicted_are_one_hit_not_a_false_positive() -> None:
    """Regression: the replay's event counted as a prediction without a match (precision 0.5)."""
    scores = _score(_truth(_events(2), _LIVE_THEN_REPLAY), _events(2, 9))
    assert scores is not None and (scores.precision, scores.recall) == (1.0, 1.0)


def test_an_event_in_a_replay_is_not_expected_either() -> None:
    scores = _score(_truth(_events(2, 9), _LIVE_THEN_REPLAY), _events(2))
    assert scores is not None and (scores.recall, scores.gt_events) == (1.0, 1)


def test_without_segments_every_event_counts() -> None:
    scores = _score(_truth(_events(2, 9), []), _events(2))
    assert scores is not None and (scores.recall, scores.gt_events) == (0.5, 2)
