"""Hue-aware HSV maths (OpenCV hue is circular: 0-179, red sits on both sides of the wrap).

A linear mean or Euclidean distance on H turns a red jersey split across 0/179 into cyan and
tears a red team into two clusters (#107). Everything that averages or clusters hue goes here.
"""

from __future__ import annotations

import numpy as np

HUE_PERIOD = 180.0  # OpenCV hue range
CHANNEL_MAX = 255.0  # OpenCV saturation and value
_TWO_PI = 2.0 * np.pi


def _angles(hues: np.ndarray) -> np.ndarray:
    return np.asarray(hues, dtype=np.float64) * (_TWO_PI / HUE_PERIOD)


def circular_mean_hue(hues: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Mean hue on the circle, in [0, 180)."""
    angles = _angles(hues)
    w = np.ones_like(angles) if weights is None else np.asarray(weights, dtype=np.float64)
    mean_angle = np.arctan2((w * np.sin(angles)).sum(), (w * np.cos(angles)).sum())
    return float((mean_angle % _TWO_PI) * (HUE_PERIOD / _TWO_PI)) % HUE_PERIOD


def circular_std_hue(hues: np.ndarray) -> float:
    """Circular standard deviation of the hue, in hue units (0 when all hues coincide)."""
    angles = _angles(hues)
    resultant = float(np.hypot(np.cos(angles).mean(), np.sin(angles).mean()))
    return float(np.sqrt(-2.0 * np.log(max(resultant, 1e-12))) * (HUE_PERIOD / _TWO_PI)) if resultant < 1.0 else 0.0


def in_channel(means: np.ndarray) -> np.ndarray:
    """Mean saturations or values without what rounding adds past the ends of their range (255.00000000000009, #196)."""
    inside: np.ndarray = np.clip(means, 0.0, CHANNEL_MAX)
    return inside


def hsv_features(hsv: np.ndarray) -> np.ndarray:
    """(N, 3) HSV → (S·cos H, S·sin H, V): Euclidean distance on these respects the hue circle."""
    hsv = np.asarray(hsv, dtype=np.float64).reshape(-1, 3)
    angles = _angles(hsv[:, 0])
    return np.column_stack([hsv[:, 1] * np.cos(angles), hsv[:, 1] * np.sin(angles), hsv[:, 2]])


def cluster_hsv(
    hsv: np.ndarray, *, n_clusters: int, random_state: int = 42, n_init: int = 3
) -> tuple[np.ndarray, np.ndarray, float]:
    """K-means on hue-aware features. Returns (centres (k, 3) as H, S, V; labels; inertia).

    Centres are K-means' own centroids mapped back to (H, S, V): hue = angle, S = radius, V.
    Re-featurising a centre therefore gives the centroid the labels were computed against: the
    centre nearest to a sample is that of its label (with member means it would not be: they differ
    from the centroid wherever a cluster's hues spread).
    """
    from sklearn.cluster import KMeans  # noqa: PLC0415 (lazy)

    hsv = np.asarray(hsv, dtype=np.float64).reshape(-1, 3)
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=n_init)
    km.fit(hsv_features(hsv))
    x, y, v = km.cluster_centers_.T
    hue = (np.arctan2(y, x) % _TWO_PI) * (HUE_PERIOD / _TWO_PI) % HUE_PERIOD
    centres = np.column_stack([hue, in_channel(np.hypot(x, y)), in_channel(v)])
    return centres, km.labels_, float(km.inertia_)
