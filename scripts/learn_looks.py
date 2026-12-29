"""Learn to read what is seen of each person (#22) from those of the bench that are labelled one by one (bench/people.json).

    python scripts/learn_looks.py            # leaves it in playreveal/identification/looks.npz
    python scripts/learn_looks.py --check    # how well it goes with matches that did not teach; writes nothing
    python scripts/learn_looks.py --each-without-itself DIR    # one file for each match, with what the others teach

It takes a minute, nearly all of it to go through the clips. Do it again when more people are labelled or the network is
another one. A match is judged only with a file that has not learnt from it: the last form writes them, for
scripts/predict_pipeline.py --looks DIR.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from playreveal.config import get_config  # noqa: E402
from playreveal.evaluation.bench import CLIPS_SUBDIR, BenchClip, load_manifest  # noqa: E402
from playreveal.evaluation.people import LabelledPerson, Who, load_people  # noqa: E402
from playreveal.identification.looks import (  # noqa: E402
    Learnt,
    LookModel,
    colour_counts,
    cut_out,
    garments,
    write_learnt,
)
from playreveal.ingestion.video_reader import VideoReader  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling helpers, also when loaded by path
from console_output import make_output_safe  # noqa: E402

# Of what each way of looking says, how many numbers are kept: half as many tell people apart almost as well.
PICTURE_AXES, COLOUR_AXES = 64, 32
_ROLES = {Who.HOME: 0, Who.AWAY: 0, Who.REFEREE: 1, Who.OTHER: 2}  # the columns of `Looks.roles`
_FIRMNESS = 30.0  # C of the logistic regression: the best of 0.1-100 with the matches that did not teach
_READERS = 6  # clips that are read at once


class People(NamedTuple):
    """The labelled people of some matches, one in each row."""

    game: np.ndarray
    who: np.ndarray
    seen: np.ndarray  # by the network
    colours: np.ndarray

    def of(self, rows: np.ndarray) -> People:
        return People(*(array[rows] for array in self))


def learn(people: People) -> Learnt:
    """What a player, a referee and somebody else look like, and the ways in which people differ the most."""
    from sklearn.linear_model import LogisticRegression  # noqa: PLC0415 (lazy)

    probe = LogisticRegression(C=_FIRMNESS, max_iter=500, class_weight="balanced")
    probe.fit(people.seen, [_ROLES[Who(who)] for who in people.who])
    return Learnt(probe.coef_.T, probe.intercept_, *_axes(people.seen, PICTURE_AXES), *_axes(people.colours, COLOUR_AXES))


def _axes(rows: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """The mean of the *rows* and the first *count* principal axes, over how much a number of theirs varies: the two ways
    of looking weigh the same."""
    spread = np.cov(rows.T.astype(np.float64))
    _, axes = np.linalg.eigh(spread)
    return rows.mean(axis=0), axes[:, ::-1][:, :count] / np.sqrt(np.trace(spread) / len(spread))


def _pictures(clip: BenchClip, labelled: Sequence[LabelledPerson], clips_dir: Path) -> list[np.ndarray]:
    """What is in the box of each of the *labelled* people."""
    rows: dict[int, list[int]] = {}
    for row, person in enumerate(labelled):
        rows.setdefault(person.frame - 1, []).append(row)  # the bench counts them from 1
    found = {row: cut_out(picture, labelled[row].box).copy()
             for number, picture in VideoReader(clips_dir / clip.file).pictures_along(rows) for row in rows[number]}
    return [found[row] for row in range(len(labelled))]


def _look_at(clips: Sequence[BenchClip], labelled: dict[str, list[LabelledPerson]], clips_dir: Path, model: LookModel) -> People:
    parts = []
    with ThreadPoolExecutor(_READERS) as pool:
        reading = pool.map(lambda clip: _pictures(clip, labelled[clip.id], clips_dir), clips)
        for clip, pictures in tqdm(zip(clips, reading, strict=True), desc="personas", unit="clip", total=len(clips)):
            who = np.array([person.who.value for person in labelled[clip.id]])
            parts.append(People(np.full(len(who), clip.game_id), who, model.see(pictures), colour_counts(garments(pictures))))
    return People(*map(np.concatenate, zip(*parts, strict=True)))


def _teams_right(people: People, learnt: Learnt) -> float:
    """Share of the players of a match who end up with their team when it is told by their looks alone, one by one."""
    from sklearn.mixture import GaussianMixture  # noqa: PLC0415 (lazy)

    players = people.of(np.isin(people.who, (Who.HOME, Who.AWAY)))
    style = learnt.style(players.seen, players.colours)
    groups = GaussianMixture(2, covariance_type="tied", n_init=5, random_state=0).fit_predict(style)
    right = float(np.mean((groups == 0) == (players.who == Who.HOME)))
    return max(right, 1 - right)


def _check(people: People) -> None:
    print("partido                   qué son   equipo   (cada mirada por separado)")
    kinds, teams = [], []
    for game in tqdm(np.unique(people.game), desc="partidos", unit="partido"):
        learnt, mine = learn(people.of(people.game != game)), people.of(people.game == game)
        kinds.append(float(np.mean(learnt.roles(mine.seen).argmax(1) == [_ROLES[Who(who)] for who in mine.who])))
        teams.append(_teams_right(mine, learnt))
        tqdm.write(f"{game:24s} {100 * kinds[-1]:6.0f} %  {100 * teams[-1]:5.0f} %", file=sys.stdout)
    print(f"{'media':24s} {100 * np.mean(kinds):6.1f} %  {100 * np.mean(teams):5.1f} %")


def main(argv: list[str] | None = None) -> int:
    make_output_safe()
    args = _parser().parse_args(argv)
    manifest = load_manifest(args.manifest)
    labelled = load_people(args.people, manifest.clips)
    clips = [clip for clip in manifest.clips if clip.id in labelled]
    missing = [clip.id for clip in clips if not (args.bench_dir / CLIPS_SUBDIR / clip.file).is_file()]
    if missing or not clips:
        print(f"Faltan clips del banco (docs/OPERATIONS.md): {', '.join(missing) or 'no hay personas etiquetadas'}")
        return 1
    people = _look_at(clips, labelled, args.bench_dir / CLIPS_SUBDIR, LookModel(get_config().looks, args.device))
    if args.check:
        _check(people)
    elif args.each_without_itself:
        for game in np.unique(people.game):
            write_learnt(args.each_without_itself / f"{game}.npz", learn(people.of(people.game != game)))
    else:
        write_learnt(args.out, learn(people))
        print(f"{args.out}: lo aprendido de {len(people.who)} personas de {len(np.unique(people.game))} partidos")
    return 0


def _parser() -> argparse.ArgumentParser:
    cfg = get_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bench-dir", type=Path, default=cfg.bench_dir)
    parser.add_argument("--manifest", type=Path, default=cfg.bench_manifest_path)
    parser.add_argument("--people", type=Path, default=cfg.bench_people_path)
    parser.add_argument("--device", default=cfg.device)
    parser.add_argument("--out", type=Path, default=cfg.looks.learnt)
    parser.add_argument("--check", action="store_true", help="judge it with matches that did not teach, and write nothing")
    parser.add_argument("--each-without-itself", type=Path, metavar="DIR", help="one file for each match, with what the others teach")
    return parser


if __name__ == "__main__":
    sys.exit(main())
