"""Who plays in each team, who referees and who is not in play, from how each person looks and where they stand (#22, #219).

Nobody has to say which teams they are: those who are surely players dress in two ways, whatever they are, and each match
has its own. What someone is gets decided along their whole track and not in each look, which may be of whoever covers
them, of a back that bends or of a blur.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import polars as pl

from playreveal.config import TeamsConfig
from playreveal.court.coordinates import VideoCourt
from playreveal.detection.models import DetectionClass
from playreveal.identification.models import Looks, Team, TeamKit
from playreveal.tables import BOX, IDENTIFIED, IS_BALL, as_table, feet_of

# What each person may be: of the first team, of the second, a referee or somebody else.
_CLASS = (DetectionClass.PLAYER, DetectionClass.PLAYER, DetectionClass.REFEREE, DetectionClass.OTHER)
_TEAM = (Team.A, Team.B, None, None)
_ROLE = [0, 0, 1, 2]  # the column of `Looks.roles` of each
_SHOWN = pl.Schema({"team": pl.Enum(Team), "track_id": pl.Int32(), "frame_idx": pl.Int32(), **dict.fromkeys(BOX, pl.Float32())})


class WhoIsWho(NamedTuple):
    tracks: pl.DataFrame  # `tables.IDENTIFIED`
    teams: list[TeamKit]  # none if two teams could not be told apart
    shown: pl.DataFrame  # a few well seen players of each: team, track_id, frame_idx and their box


def who_is_who(tracks: pl.DataFrame, looks: Looks | None, court: VideoCourt, cfg: TeamsConfig) -> WhoIsWho:
    """What everyone in the *tracks* of a video (`tables.TRACKS`) is, from the *looks* taken of them, in the same order.

    A track that goes from one person to another, as happens when two of them cross, is cut there: what follows gets a number
    of its own. Whoever was never looked at is a player of an unknown team.
    """
    seen = tracks.filter(pl.col("look").is_not_null()).sort("track_id", "frame_idx")
    if looks is None or seen.is_empty():
        return WhoIsWho(_told(tracks, seen.with_columns(state=pl.lit(None, pl.Int8))), [], pl.DataFrame(schema=_SHOWN))
    looks = looks.take(seen["look"].to_numpy())
    inside = _metres_inside(seen, court)
    first = _share_of_the_first_team(looks, inside, cfg)
    said = _said(looks, inside, np.full(len(seen), 0.5) if first is None else first, cfg)
    numbers = seen["track_id"].to_numpy()
    states = _along_each_track(said, numbers, cfg.change_cost)
    if first is not None:  # or the two teams are one
        states = _along_each_track(said - _one_too_many(said, states, seen["frame_idx"].to_numpy(), cfg), numbers, cfg.change_cost)
    seen = _numbered(seen.with_columns(state=pl.Series(states, dtype=pl.Int8)), int(tracks["track_id"].max()))  # type: ignore[arg-type]
    told = _told(tracks, seen)
    if first is None:
        return WhoIsWho(told.with_columns(team=pl.lit(None, pl.Enum(Team))), [], pl.DataFrame(schema=_SHOWN))
    return WhoIsWho(told, _kits(looks, states, cfg), _shown(seen, looks, said, cfg))


def _metres_inside(seen: pl.DataFrame, court: VideoCourt) -> np.ndarray:
    """How far inside the lines each one stands, negative for those outside; NaN if it is not known."""
    x, y = court.places(seen["frame_idx"].to_numpy(), feet_of(seen)).T
    nearest: np.ndarray = np.min([x, court.size.length_m - x, y, court.size.width_m - y], axis=0)
    return nearest


def _share_of_the_first_team(looks: Looks, inside: np.ndarray, cfg: TeamsConfig) -> np.ndarray | None:
    """How much each one looks like the team of the lighter shirt, next to the other; None without two teams to tell apart."""
    from sklearn.mixture import GaussianMixture  # noqa: PLC0415 (lazy)

    sure = (np.exp(looks.roles[:, 0]) > cfg.min_player_share) & (looks.hidden < cfg.max_hidden)
    if not np.isnan(inside).all():
        sure &= np.nan_to_num(inside, nan=-1.0) > cfg.min_inside_m
    players = np.flatnonzero(sure)
    if len(players) < cfg.min_looks:
        return None
    if len(players) > cfg.max_looks:
        players = np.sort(np.random.default_rng(0).choice(players, cfg.max_looks, replace=False))
    style = looks.style.astype(np.float64)
    ways: Any = GaussianMixture(2, covariance_type="tied", n_init=cfg.starts, random_state=0).fit(style[players])
    share: np.ndarray = ways.predict_proba(style)[:, 0]
    of_first, light = share[players] > 0.5, looks.colours[players, 0].astype(np.float64)
    if min(of_first.mean(), 1 - of_first.mean()) < cfg.min_team_looks_share:
        return None
    return share if np.median(light[of_first]) >= np.median(light[~of_first]) else 1 - share


def _said(looks: Looks, inside: np.ndarray, first: np.ndarray, cfg: TeamsConfig) -> np.ndarray:
    """What each look says of its person being each thing (n x 4, natural logarithm). Whoever is behind others says less."""
    role = np.maximum(looks.roles.astype(np.float64), np.log(cfg.min_role_share))[:, _ROLE]
    share = np.clip(first, cfg.min_team_share, 1 - cfg.min_team_share)
    team = np.column_stack([np.log(share), np.log(1 - share), np.zeros((len(share), 2))])
    within = np.array([cfg.inside_player, cfg.inside_player, cfg.inside_referee, cfg.inside_other])
    place = np.where(inside[:, None] > 0, np.log(within), np.log(1 - within))
    place[np.isnan(inside)] = 0.0
    trust = 1 - cfg.hidden_discount * looks.hidden.astype(np.float64)
    said: np.ndarray = (role + team) * trust[:, None] + cfg.place_weight * place
    return said


def _along_each_track(said: np.ndarray, tracks: np.ndarray, change_cost: float) -> np.ndarray:
    """What each person is at each of their looks: what best explains all of them, if becoming something else half way has
    that cost (Viterbi). The looks go by tracks and, in each, in order; from a track to the next, changing is free."""
    same = np.diff(tracks, prepend=tracks[:1] - 1) == 0
    best, came = [0.0] * said.shape[1], []
    for look, cost in zip(said.tolist(), (same * change_cost).tolist(), strict=True):
        top = max(best)
        likeliest = best.index(top)
        came.append([state if score >= top - cost else likeliest for state, score in enumerate(best)])
        best = [max(score, top - cost) + more for score, more in zip(best, look, strict=True)]
    state, states = best.index(max(best)), []
    for before in reversed(came):
        states.append(state)
        state = before[state]
    return np.array(states[::-1])


def _one_too_many(said: np.ndarray, states: np.ndarray, frames: np.ndarray, cfg: TeamsConfig) -> np.ndarray:
    """What to take from *said*: something from each one who is too many in a frame for what they seem, the least sure of them.
    Whoever sits on the bench is so again and again, and a player only when somebody else is mistaken."""
    rows = np.arange(len(said))
    others = said.copy()
    others[rows, states] = -np.inf
    seem = pl.DataFrame({"frame": frames, "state": states, "sure": said[rows, states] - others.max(axis=1)})
    place = seem.select(pl.col("sure").rank("ordinal", descending=True).over("frame", "state")).to_series().to_numpy()
    allowed = np.array([cfg.max_players, cfg.max_players, cfg.max_referees, np.inf])
    taken = np.zeros_like(said)
    taken[rows, states] = cfg.too_many_cost * (place > allowed[states])
    return taken


def _numbered(seen: pl.DataFrame, highest: int) -> pl.DataFrame:
    """With `number`, that of the person: the one of their track until they become somebody else, and from there on one of
    its own, after the *highest*, by the order in which they appear."""
    changes = pl.col("state").ne(pl.col("state").shift(1)).fill_null(value=False)
    seen = seen.with_columns(run=changes.cum_sum().over("track_id", order_by="frame_idx"))
    later = seen.filter(pl.col("run") > 0).group_by("track_id", "run").agg(pl.col("frame_idx").min()).sort("frame_idx", "track_id")
    new = later.select("track_id", "run", number=pl.int_range(pl.len(), dtype=pl.Int32) + highest + 1)
    return seen.join(new, on=["track_id", "run"], how="left", maintain_order="left").with_columns(
        pl.col("number").fill_null(pl.col("track_id")))


def _told(tracks: pl.DataFrame, seen: pl.DataFrame) -> pl.DataFrame:
    """The *tracks* with what each person is (`tables.IDENTIFIED`): in each frame, what they were at the nearest look."""
    states = pl.col("state")
    if "number" not in seen.columns:
        seen = seen.with_columns(number="track_id")
    nearest = tracks.drop("look").with_row_index("row").sort("track_id", "frame_idx").join_asof(
        seen.select("track_id", "frame_idx", "state", "number"), on="frame_idx", by="track_id", strategy="nearest", check_sortedness=False)
    told = nearest.with_columns(
        detection_class=pl.when(IS_BALL | states.is_null()).then("detection_class").otherwise(
            states.replace_strict(dict(enumerate(_CLASS)), default=None, return_dtype=pl.Enum(DetectionClass))),
        team=states.replace_strict(dict(enumerate(_TEAM)), default=None, return_dtype=pl.Enum(Team)),
        track_id=pl.coalesce("number", "track_id"))
    return as_table(told.sort("row"), IDENTIFIED)


def _kits(looks: Looks, states: np.ndarray, cfg: TeamsConfig) -> list[TeamKit]:
    """What each team wears, from its players whom nobody covers."""
    clear = looks.hidden < cfg.max_hidden
    worn = [looks.colours[clear & (states == state)].astype(np.float32) for state in (0, 1)]
    return [TeamKit(team=team, shirt=_hex(_colour_of(colours[:, :3], cfg)), shorts=_hex(_colour_of(colours[:, 3:], cfg)))
            for team, colours in zip((Team.A, Team.B), worn, strict=True)]


def _colour_of(garment: np.ndarray, cfg: TeamsConfig) -> np.ndarray:
    """The usual one among those in whom it is most vivid: the floor and the shade only take colour away. But one that has
    none, black, grey or white, takes that of the floor: it is the usual one among all."""
    vivid = np.hypot(garment[:, 1], garment[:, 2])
    colour: np.ndarray = np.median(garment[vivid >= np.quantile(vivid, 1 - cfg.vivid_share)], axis=0)
    usual: np.ndarray = np.median(garment, axis=0)
    return colour if np.hypot(colour[1], colour[2]) >= cfg.min_vividness else usual


def _hex(lab: np.ndarray) -> str:
    import cv2  # noqa: PLC0415 (lazy)

    colour = cv2.cvtColor(lab.astype(np.float32).reshape(1, 1, 3), cv2.COLOR_LAB2RGB).reshape(3)
    return "#" + "".join(f"{round(255 * float(part)):02x}" for part in np.clip(colour, 0, 1))


def _shown(seen: pl.DataFrame, looks: Looks, said: np.ndarray, cfg: TeamsConfig) -> pl.DataFrame:
    """Of each team, the player who is best seen in each stretch of the match: large, with nobody before them and surely
    one of theirs."""
    likely = np.exp(said - said.max(axis=1, keepdims=True))
    share = likely[np.arange(len(seen)), seen["state"].to_numpy()] / likely.sum(axis=1)
    clearness = pl.Series(share * (1 - looks.hidden.astype(np.float64))) * (seen["y_max"] - seen["y_min"])
    players = seen.with_columns(clearness=clearness).filter(pl.col("state") < 2).sort("frame_idx", "number")
    stretch = (pl.int_range(pl.len()) * cfg.pictures // pl.len()).over("state")
    best = players.with_columns(stretch=stretch).sort("clearness", descending=True, maintain_order=True).unique(
        ["state", "stretch"], keep="first", maintain_order=True).sort("state", "stretch")
    team = pl.col("state").replace_strict({0: Team.A, 1: Team.B}, return_dtype=pl.Enum(Team))
    return as_table(best.with_columns(team=team, track_id="number"), _SHOWN)
