"""The keyframes of a match on one map: how the camera turned and zoomed in each, from their links (#187).

A link between two keyframes says how to go from one to the other. The map begins along the best path of
links from a root and is then adjusted to all of them at once, so no error piles up on the way. A wrong link
(two ends of the court that look alike) contradicts the rest: whatever began through one starts again from
the links that agree, and the keyframes that none of those reaches are left out.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np

from playreveal.camera.adjust import adjust, free_unknowns
from playreveal.camera.links import LinkEvidence, Links, link_errors, pack_links
from playreveal.camera.model import VIEW_UNKNOWNS, CameraViews, from_centre
from playreveal.config import CameraConfig
from playreveal.court.matching import FrameMotion

Motions = Mapping[tuple[int, int], FrameMotion]  # by pair of keyframes, from the first to the second


@dataclass(frozen=True)
class KeyframeMap:
    """The keyframes that see the same place, and how the camera was in each of them."""

    members: list[int]  # their numbers, the root first
    views: CameraViews  # one per member, in the axes of the root's camera; the position is still unknown

    def rows(self) -> dict[int, int]:
        """Which of the views is that of each member."""
        return {keyframe: i for i, keyframe in enumerate(self.members)}

    def own(self, motions: Motions) -> Motions:
        """The links between its members, by the numbers of their views."""
        row = self.rows()
        return {(row[a], row[b]): m for (a, b), m in motions.items() if a in row and b in row}

    def agreeing(self, motions: Motions, cfg: CameraConfig) -> Motions:
        """Its own links (`own`) that say the same as the map."""
        own = self.own(motions)
        return _agreeing(own, pack_links(own, self.views.size, cfg), self.views, cfg)


@dataclass(frozen=True)
class _Tree:
    """Best paths of links from a root: the keyframes they reach, nearest first, and the one before each."""

    order: list[int]
    previous: np.ndarray


def map_keyframes(motions: Motions, count: int, size: tuple[int, int], cfg: CameraConfig) -> KeyframeMap:
    """Map of the largest group of the *count* keyframes that their links join."""
    if not motions:
        return KeyframeMap(list(range(min(count, 1))), _still(min(count, 1), size[0], size))
    members = sorted(_best_paths(motions, count, cfg).order)
    row = {keyframe: i for i, keyframe in enumerate(members)}
    known = {(row[a], row[b]): m for (a, b), m in motions.items() if a in row}
    links = pack_links(known, size, cfg)
    tree = _best_paths(known, len(members), cfg)
    views = _fitted(_first_guess(known, tree, links, size, cfg), links, cfg.map_scales_px, tree, cfg)
    for _ in range(cfg.map_restarts):
        again = _agreeing_paths(known, links, views, cfg, root=tree.order[0])
        views = _fitted(_along(known, again, views), links, cfg.map_scales_px[1:], tree, cfg)
    group = _agreeing_paths(known, links, views, cfg).order
    kept = views.take(group)
    seen_from_root = CameraViews(kept.rotations @ kept.rotations[0].T, kept.focals, kept.position, kept.lens, size)
    return KeyframeMap([members[i] for i in group], seen_from_root)


def put_back(views: CameraViews, motions: Motions, cfg: CameraConfig) -> CameraViews | None:
    """The *views* with those that came loose from the rest where their links put them; None if none did.

    Loose is not to be joined to the largest group by any of *motions*, which are right. The rest does not move.
    """
    links = pack_links(motions, views.size, cfg)
    held = _agreeing_paths(motions, links, views, cfg).order
    if len(held) == len(views):
        return None
    free = free_unknowns(len(views))
    free[: VIEW_UNKNOWNS * len(views)].reshape(-1, VIEW_UNKNOWNS)[held] = False
    views = _along(motions, _best_paths(motions, len(views), cfg, root=held[0]), views, held)
    for scale in cfg.map_scales_px:
        views = adjust(views, [LinkEvidence(links, scale)], free, cfg)
    return views


def turned_through(matrix: np.ndarray, rotation: np.ndarray, focal: float) -> tuple[np.ndarray, float]:
    """Rotation and focal of a view, given those of another and the homography (pixels from the centre) from it."""
    seen = matrix @ np.diag([focal, focal, 1.0]) @ rotation
    seen = seen / np.linalg.norm(seen[2]) * np.sign(np.linalg.det(seen))
    second = float(np.linalg.norm(seen[:2], axis=1).mean())
    left, _, right = np.linalg.svd(np.diag([1 / second, 1 / second, 1.0]) @ seen)
    return left @ np.diag([1.0, 1.0, np.linalg.det(left @ right)]) @ right, second


def _still(count: int, focal: float, size: tuple[int, int]) -> CameraViews:
    return CameraViews(np.tile(np.eye(3), (count, 1, 1)), np.full(count, float(focal)), np.zeros(3), 0.0, size)


def _best_paths(motions: Motions, count: int, cfg: CameraConfig, root: int | None = None) -> _Tree:
    """Paths from *root*, or from the keyframe that reaches the most others and has them closest."""
    from scipy.sparse import csr_matrix  # noqa: PLC0415 (lazy)
    from scipy.sparse.csgraph import dijkstra  # noqa: PLC0415 (lazy)

    pairs = np.array(list(motions), dtype=int).reshape(-1, 2)
    cost = [1 + cfg.map_hop_inliers / m.inliers for m in motions.values()]
    graph = csr_matrix((cost, (pairs[:, 0], pairs[:, 1])), shape=(count, count))
    distance, previous = dijkstra(graph, directed=False, return_predecessors=True)
    reached = np.isfinite(distance)
    if root is None:
        farthest = np.where(reached, distance, 0.0).max(axis=1)
        root = int(np.lexsort((farthest, -reached.sum(axis=1)))[0])
    order = np.argsort(distance[root], kind="stable")
    return _Tree([int(i) for i in order if reached[root, i]], previous[root])


def _agreeing_paths(motions: Motions, links: Links, views: CameraViews, cfg: CameraConfig, root: int | None = None) -> _Tree:
    """Paths through the links that agree with the views only."""
    return _best_paths(_agreeing(motions, links, views, cfg), len(views), cfg, root)


def _agreeing(motions: Motions, links: Links, views: CameraViews, cfg: CameraConfig) -> Motions:
    agree = link_errors(links, views) < cfg.agree_px
    return {pair: motion for (pair, motion), ok in zip(motions.items(), agree, strict=True) if ok}


def _along(motions: Motions, tree: _Tree, views: CameraViews, held: Sequence[int] = ()) -> CameraViews:
    """The *views* with every keyframe of *tree* put where its links lead from the root, but those *held*."""
    rotations, focals = views.rotations.copy(), views.focals.copy()
    to_centre = from_centre(views.size)
    for i in (i for i in tree.order[1:] if i not in held):
        before = int(tree.previous[i])
        matrix = motions[(before, i)].matrix if (before, i) in motions else np.linalg.inv(motions[(i, before)].matrix)
        centred = to_centre @ matrix @ np.linalg.inv(to_centre)
        rotations[i], focals[i] = turned_through(centred, rotations[before], focals[before])
    return replace(views, rotations=rotations, focals=focals)


def _first_guess(motions: Motions, tree: _Tree, links: Links, size: tuple[int, int], cfg: CameraConfig) -> CameraViews:
    """The links do not say how long the focal is: that of the start whose links disagree the least."""
    lengths = np.geomspace(*cfg.map_focals, cfg.map_starts) * size[0]
    starts = [_along(motions, tree, _still(len(tree.order), focal, size)) for focal in lengths]
    return min(starts, key=lambda views: float(link_errors(links, views).clip(max=cfg.map_scales_px[0]).mean()))


def _fitted(views: CameraViews, links: Links, scales_px: Sequence[float], tree: _Tree, cfg: CameraConfig) -> CameraViews:
    """Adjusted to all the links, first to the roughly right ones too, then only to those that are right."""
    free = free_unknowns(len(views), fixed_rotation=tree.order[0])
    for scale in scales_px:
        views = adjust(views, [LinkEvidence(links, scale)], free, cfg)
    return views
