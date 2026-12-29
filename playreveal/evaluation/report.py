"""Score a candidate on the bench and render the markdown report (docs/evaluaciones/)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from playreveal.config import EvaluationConfig
from playreveal.evaluation.annotations import ClipAnnotation
from playreveal.evaluation.bench import BenchClip
from playreveal.evaluation.metrics import (
    DetectionScores,
    EventScores,
    ReprojectionScores,
    TrackingScores,
    ball_scores,
    event_scores,
    reprojection_scores,
    scored_frames,
    tracking_scores,
)
from playreveal.evaluation.people import Hits, LabelledPerson, PeopleScores, people_scores
from playreveal.evaluation.predictions import ClipPrediction, RunStats

_COLUMNS = (
    "Clip", "Frames", "HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW",
    "Equipo", "Árbitros", "Otros", "Balón R/P", "Reproy. media/p90 (m)", "Eventos F1", "fps", "VRAM (MB)",
)


@dataclass(frozen=True)
class ClipResult:
    clip: BenchClip
    frames_scored: int
    tracking: TrackingScores | None
    ball: DetectionScores | None
    reprojection: ReprojectionScores | None
    events: EventScores | None
    people: PeopleScores | None
    run: RunStats | None


def evaluate_clip(
    clip: BenchClip, annotation: ClipAnnotation, prediction: ClipPrediction, cfg: EvaluationConfig,
    labelled: Sequence[LabelledPerson] = (),
) -> ClipResult:
    frames = scored_frames(annotation)
    homographies = {f: np.asarray(m) for f, m in prediction.homographies.items()}
    keypoints = {
        f: pts for f, pts in annotation.keypoints.items() if frames is None or f in frames
    }
    return ClipResult(
        clip=clip,
        frames_scored=clip.frames if frames is None else len(frames),
        tracking=tracking_scores(
            annotation.boxes, prediction.boxes, iou_threshold=cfg.iou_threshold, frames=frames
        ),
        ball=ball_scores(
            annotation.boxes, prediction.boxes, match_factor=cfg.ball_match_factor, frames=frames
        ),
        reprojection=reprojection_scores(keypoints, homographies, prediction.court),
        events=event_scores(
            annotation.events, prediction.events,
            tolerance_frames=round(cfg.event_tolerance_s * clip.fps), frames=frames,
        ),
        people=people_scores(labelled, prediction.boxes, prediction.teams, iou_threshold=cfg.iou_threshold),
        run=prediction.run,
    )


def _num(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _share(hits: Hits | None) -> str:
    return "—" if hits is None or hits.share is None else f"{100 * hits.share:.0f} % ({hits.right}/{hits.total})"


def _row(r: ClipResult) -> str:
    t, b, p, e = r.tracking, r.ball, r.reprojection, r.events
    cells = [
        r.clip.id,
        str(r.frames_scored),
        *(
            [_num(t.hota), _num(t.deta), _num(t.assa), _num(t.idf1), _num(t.mota), str(t.id_switches)]
            if t else ["—"] * 6
        ),
        *map(_share, (r.people.players, r.people.referees, r.people.others) if r.people else (None,) * 3),
        f"{_num(b.recall)}/{_num(b.precision)}" if b else "—",
        f"{_num(p.mean_m, 2)}/{_num(p.p90_m, 2)} ({p.frames_evaluated}/{p.frames_annotated})"
        if p else "—",
        _num(e.f1) if e else "—",
        _num(r.run.processed_fps, 1) if r.run else "—",
        _num(r.run.vram_peak_mb, 0) if r.run and r.run.vram_peak_mb is not None else "—",
    ]
    return "| " + " | ".join(cells) + " |"


def render_report(label: str, results: list[ClipResult], skipped: list[str]) -> str:
    lines = [
        f"# Evaluación en el banco: {label}",
        "",
        "Frames: los puntuados (solo juego en directo si el clip tiene planos anotados). "
        "Equipo, árbitros y otros: de las personas etiquetadas una a una, las que se dan por lo que son. "
        "Reproyección: error en metros (frames evaluados/anotados). — = sin verdad o sin predicción.",
    ]
    games: dict[str, list[ClipResult]] = {}
    for result in results:
        games.setdefault(result.clip.game_id, []).append(result)
    for game_id, game_results in games.items():
        lines += ["", f"## Partido {game_id}", "", "| " + " | ".join(_COLUMNS) + " |",
                  "|" + "---|" * len(_COLUMNS)]
        lines += [_row(r) for r in game_results]
    if skipped:
        lines += ["", "## Sin evaluar", ""] + [f"- {s}" for s in skipped]
    return "\n".join(lines) + "\n"
