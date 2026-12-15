"""SVG template of CVAT's `court` skeleton: the court lines drawn between its landmark nodes.

Without the lines the template is 25 loose dots and nobody can tell which node is which.
Every edge joins two landmarks along a straight line of the court (the arcs have no node).
"""

from __future__ import annotations

from playreveal.court.landmarks import COURT_LANDMARKS, LANDMARKS_BY_ID
from playreveal.court.models import COURT_LENGTH_M, COURT_WIDTH_M

_CHAINS: tuple[tuple[str, ...], ...] = (
    ("c_bl", "m_bl", "c_br"),  # touchline, y = 0
    ("c_tl", "m_br", "c_tr"),  # touchline, y = width
    ("c_bl", "3p_l_b", "ln_l_bb", "ln_l_bt", "3p_l_t", "c_tl"),  # baseline, x = 0
    ("c_br", "3p_r_b", "ln_r_bb", "ln_r_bt", "3p_r_t", "c_tr"),  # baseline, x = length
    ("m_bl", "cc_b", "m_c", "cc_t", "m_br"),  # halfway line
    ("ln_l_bb", "ft_l_b", "ft_l_c", "ft_l_t", "ln_l_bt"),  # left key
    ("ln_r_bb", "ft_r_b", "ft_r_c", "ft_r_t", "ln_r_bt"),  # right key
)
COURT_EDGES: tuple[tuple[str, str], ...] = tuple(
    (a, b) for chain in _CHAINS for a, b in zip(chain, chain[1:], strict=False)
)


def _xy(landmark_id: str) -> tuple[float, float]:
    lm = LANDMARKS_BY_ID[landmark_id]
    return lm.x_m / COURT_LENGTH_M * 100, (1 - lm.y_m / COURT_WIDTH_M) * 100


def court_svg() -> str:
    """Skeleton template: court lines first, nodes on top (bird's-eye view, origin bottom-left)."""
    node_id = {lm.id: i for i, lm in enumerate(COURT_LANDMARKS, start=1)}
    lines = "".join(
        f'<line x1="{_xy(a)[0]:.2f}" y1="{_xy(a)[1]:.2f}" x2="{_xy(b)[0]:.2f}" y2="{_xy(b)[1]:.2f}" '
        f'stroke="#b3b3b3" stroke-width="0.5" data-type="edge" '
        f'data-node-from="{node_id[a]}" data-node-to="{node_id[b]}"></line>'
        for a, b in COURT_EDGES
    )
    nodes = "".join(
        f'<circle r="0.75" cx="{_xy(lm.id)[0]:.2f}" cy="{_xy(lm.id)[1]:.2f}" data-type="element node" '
        f'data-element-id="{node_id[lm.id]}" data-node-id="{node_id[lm.id]}" data-label-name="{lm.id}"></circle>'
        for lm in COURT_LANDMARKS
    )
    return lines + nodes
