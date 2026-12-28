"""One calibration per match (#187): the camera is found once, and every other frame is placed on it.

The camera of a broadcast stands on its tripod for the whole match, so a hundred keyframes say all there is
to know about it: where it stands, its lens, and what the hall looks like from there. They are adjusted
together to the links between them and to the court lines in all of them. A frame is then placed by what it
has in common with the keyframes; its own lines, half hidden by the players, would only make it worse.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np

from playreveal.camera.adjust import Evidence, UsualCourt, UsualLens, adjust, free_unknowns
from playreveal.camera.court_search import find_court
from playreveal.camera.keyframe_map import (
    KeyframeMap,
    Motions,
    map_keyframes,
    put_back,
    turned_through,
)
from playreveal.camera.line_evidence import LineEvidence, LineMaps, line_maps, line_share
from playreveal.camera.links import LinkEvidence, link_errors, pack_links
from playreveal.camera.model import (
    SHARED_UNKNOWNS,
    VIEW_UNKNOWNS,
    CameraViews,
    closest_views,
    from_centre,
    spread_views,
)
from playreveal.config import CameraConfig, CourtTrackingConfig
from playreveal.court.matching import FrameFeatures, FrameMotion, extract_features, match_frames
from playreveal.court.models import OFFICIAL_COURT
from playreveal.court.overlay import static_overlay_mask

_THREADS = 8
MIN_KEYFRAMES = 2


class CourtNotFoundError(ValueError):
    """The court cannot be placed in this video; the message, which the user reads, says why."""


@dataclass(frozen=True)
class MatchCamera:
    """The calibrated camera of a match: its keyframes, in court axes."""

    members: list[int]  # the keyframes it was found with, by their number
    features: list[FrameFeatures]  # theirs
    views: CameraViews  # theirs
    score: float  # share of the court lines in view (or of the marks) that are where the camera says
    hidden: np.ndarray | None  # the burnt-in graphics
    cfg: CameraConfig
    track: CourtTrackingConfig

    def see(self, grey: np.ndarray) -> FrameFeatures:
        """What `locate` needs to know of a frame: a grey picture of the analysis size."""
        return extract_features(grey, self.track, self.hidden)

    def locate(self, features: FrameFeatures, near: CameraViews | None = None) -> CameraViews | None:
        """The camera (one view) in a frame with those features; None when it does not show this hall from here.

        *near* is where it was a moment before: the keyframes that look the same way are tried first.
        """
        motions = self._links_from([] if near is None else closest_views(self.views, near, self.cfg.locate_closest), features)
        if sum(m.inliers for m in motions.values()) < self.cfg.locate_inliers:
            motions |= self._links_from(spread_views(self.views, self.cfg.locate_spread), features)
            if not motions:
                return None
            best = max(motions, key=lambda row: motions[row].inliers)
            alike = closest_views(self.views, self.views.take([best]), self.cfg.locate_closest)
            motions |= self._links_from([row for row in alike if row not in motions], features)
        return self._placed(motions)

    def _links_from(self, rows: Iterable[int], features: FrameFeatures) -> dict[int, FrameMotion]:
        found = {row: match_frames(self.features[row], features, self.track) for row in rows}
        return {row: motion for row, motion in found.items() if motion is not None}

    def _placed(self, motions: dict[int, FrameMotion]) -> CameraViews | None:
        """The view that agrees best with its links to some keyframes, which stay where they are."""
        known, size, last = self.views.take(list(motions)), self.views.size, len(motions)
        links = pack_links({(i, last): m for i, m in enumerate(motions.values())}, size, self.cfg)
        to_centre = from_centre(size)
        starts = [_with_view(known, *turned_through(to_centre @ m.matrix @ np.linalg.inv(to_centre), rotation, focal))
                  for m, rotation, focal in zip(motions.values(), known.rotations, known.focals, strict=True)]
        views = min(starts, key=LinkEvidence(links, self.cfg.locate_scales_px[0]).cost)
        free = np.zeros(VIEW_UNKNOWNS * (last + 1) + SHARED_UNKNOWNS, bool)
        free[VIEW_UNKNOWNS * last :][:VIEW_UNKNOWNS] = True
        for scale in self.cfg.locate_scales_px:
            views = adjust(views, [LinkEvidence(links, scale)], free, self.cfg)
        return views.take([last]) if link_errors(links, views).min() < self.cfg.agree_px else None


def _with_view(views: CameraViews, rotation: np.ndarray, focal: float) -> CameraViews:
    return CameraViews(np.concatenate([views.rotations, rotation[None]]), np.append(views.focals, focal),
                       views.position, views.lens, views.size, views.court)


def calibrate_match(
    grays: Sequence[np.ndarray], labels: Sequence[np.ndarray], cfg: CameraConfig, track: CourtTrackingConfig
) -> MatchCamera:
    """The camera of a match from the pictures of its keyframes (grey, of the analysis size) and their court lines.

    Raises CourtNotFoundError like `calibrate_camera`, which says what the lines are.
    """
    features, size, hidden = look_at(grays, track)
    return calibrate_camera(features, labels, size, hidden, cfg, track)


def look_at(
    grays: Sequence[np.ndarray], track: CourtTrackingConfig
) -> tuple[list[FrameFeatures], tuple[int, int], np.ndarray | None]:
    """The features of the keyframes, the size of their pictures, and the graphics burnt into all of them."""
    if not grays:
        raise CourtNotFoundError("no hay fotogramas con los que calibrar")
    hidden, (height, width) = static_overlay_mask(grays, track), grays[0].shape
    with ThreadPoolExecutor(_THREADS) as pool:
        return list(pool.map(lambda grey: extract_features(grey, track, hidden), grays)), (width, height), hidden


def calibrate_camera(
    features: Sequence[FrameFeatures],
    labels: Sequence[np.ndarray],
    size: tuple[int, int],
    hidden: np.ndarray | None,
    cfg: CameraConfig,
    track: CourtTrackingConfig,
) -> MatchCamera:
    """The camera of a match from its keyframes: their local features (pixels of a picture of *size*) and court
    lines (class images of the line model, of any width). *hidden* marks the burnt-in graphics.

    Raises CourtNotFoundError when the keyframes do not show a court: better no court than a wrong one.
    """
    found, motions = join_keyframes(features, size, cfg, track)
    members = found.members
    maps = line_maps([labels[i] for i in members], size, hidden)
    camera = find_court(found, maps, [labels[i] for i in members], cfg)
    if camera is None:
        raise CourtNotFoundError("no se ve ninguna línea de la pista")
    camera, score = _with_the_size_of_the_court(camera, found.agreeing(motions, cfg), maps, cfg)
    if score < cfg.min_score:
        raise CourtNotFoundError(f"solo el {score:.0%} de las líneas de la pista queda en su sitio")
    check_place(camera, cfg)
    return MatchCamera(members, [features[i] for i in members], camera, score, hidden, cfg, track)


def join_keyframes(
    features: Sequence[FrameFeatures], size: tuple[int, int], cfg: CameraConfig, track: CourtTrackingConfig
) -> tuple[KeyframeMap, Motions]:
    """The map of the keyframes and all the links between them. Raises CourtNotFoundError when nothing joins them."""
    motions = links_between(features, track)
    found = map_keyframes(motions, len(features), size, cfg)
    if len(found.members) < MIN_KEYFRAMES:
        raise CourtNotFoundError("los fotogramas clave no tienen nada en común")
    return found, motions


def links_between(features: Sequence[FrameFeatures], track: CourtTrackingConfig) -> dict[tuple[int, int], FrameMotion]:
    """What every two of the keyframes have in common, if anything."""
    pairs = [(i, j) for i in range(len(features)) for j in range(i + 1, len(features))]
    with ThreadPoolExecutor(_THREADS) as pool:
        found = pool.map(lambda pair: match_frames(features[pair[0]], features[pair[1]], track), pairs)
        return {pair: motion for pair, motion in zip(pairs, found, strict=True) if motion is not None}


def _with_the_size_of_the_court(
    camera: CameraViews, motions: Motions, maps: LineMaps, cfg: CameraConfig
) -> tuple[CameraViews, float]:
    """The camera adjusted, and the share of the lines in their place. The court is the official one unless it measures
    something else beyond doubt, and its lines agree better with that (#191). If they do and it is no other size, the
    free one got out of a wrong place where the official one was stuck: it is adjusted again from there (#215)."""
    official = _adjusted(camera, motions, maps, cfg)
    measured = _adjusted(official, motions, maps, cfg, court=True)
    score, better = (line_share(maps, views, cfg) for views in (official, measured))
    apart = max(abs(own - usual) for own, usual in zip(measured.court, OFFICIAL_COURT, strict=True))
    possible = all(low <= side <= high for side, (low, high) in zip(measured.court, cfg.court_sizes_m, strict=True))
    sure = possible and apart > cfg.official_within_m and better > max(score, cfg.other_size_min_score)
    if sure:
        return measured, better
    if better > score:
        again = _adjusted(replace(measured, court=OFFICIAL_COURT), motions, maps, cfg)
        if (rescued := line_share(maps, again, cfg)) > score:
            return again, rescued
    return official, score


def _adjusted(camera: CameraViews, motions: Motions, maps: LineMaps, cfg: CameraConfig, *, court: bool = False) -> CameraViews:
    """Every unknown at once: rotations and focals, the position and the lens, to the links and the lines; also the size
    of the *court*, if asked.

    The lines may drag away the views that see the fewest, and a link that far off no longer pulls: they start again
    from where their links put them, and stay there if everything agrees better (#214).
    """
    links, free = pack_links(motions, camera.size, cfg), free_unknowns(len(camera), position=True, lens=True, court=court)

    def evidence(scale: float, cap: float) -> list[Evidence]:
        return [LinkEvidence(links, scale), LineEvidence(maps, cap, cfg), UsualLens(cfg.usual_lens), UsualCourt(cfg.usual_court_m)]

    def cost(views: CameraViews) -> float:
        return sum(e.cost(views) for e in evidence(*cfg.adjust_stages_px[-1]))

    for stage in cfg.adjust_stages_px:
        camera = adjust(camera, evidence(*stage), free, cfg)
    again = put_back(camera, motions, cfg)
    if again is None:
        return camera
    for stage in cfg.adjust_stages_px[-cfg.put_back_stages :]:
        again = adjust(again, evidence(*stage), free, cfg)
    return min(camera, again, key=cost)


def check_place(camera: CameraViews, cfg: CameraConfig) -> None:
    """Raises CourtNotFoundError when the camera would stand where there can be none."""
    low, high = np.array(cfg.camera_ranges_m).T
    if not ((camera.position >= low) & (camera.position <= high)).all():
        place = ", ".join(f"{v:.1f}" for v in camera.position)
        raise CourtNotFoundError(f"la cámara estaría en ({place}) m, donde no puede haber ninguna")
