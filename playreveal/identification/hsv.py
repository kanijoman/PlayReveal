"""Hue-aware HSV maths (OpenCV hue is circular: 0-179, red sits on both sides of the wrap).

A linear mean or Euclidean distance on H turns a red jersey split across 0/179 into cyan and
tears a red team into two clusters (#107). Everything that averages or clusters hue goes here.
"""

from __future__ import annotations

import numpy as np

HUE_PERIOD = 180.0  # OpenCV hue range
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


def hsv_features(hsv: np.ndarray) -> np.ndarray:
    """(N, 3) HSV → (S·cos H, S·sin H, V): Euclidean distance on these respects the hue circle."""
    hsv = np.asarray(hsv, dtype=np.float64).reshape(-1, 3)
    angles = _angles(hsv[:, 0])
    return np.column_stack([hsv[:, 1] * np.cos(angles), hsv[:, 1] * np.sin(angles), hsv[:, 2]])


def cluster_hsv(
    hsv: np.ndarray, *, n_clusters: int, random_state: int = 42, n_init: int = 3
) -> tuple[np.ndarray, np.ndarray, float]:
    """K-means on hue-aware features. Returns (centres (k, 3) as H, S, V; labels; inertia).

    Centres are the circular-mean hue and the mean S and V of each cluster's members, so they
    mean the same as a sample (a mean of the feature vectors would shrink S where hues differ).
    """
    from sklearn.cluster import KMeans  # noqa: PLC0415 (lazy)

    hsv = np.asarray(hsv, dtype=np.float64).reshape(-1, 3)
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=n_init)
    km.fit(hsv_features(hsv))
    centres = np.zeros((n_clusters, 3), dtype=np.float64)
    for k in range(n_clusters):
        members = hsv[km.labels_ == k]
        if len(members):
            centres[k] = [circular_mean_hue(members[:, 0]), members[:, 1].mean(), members[:, 2].mean()]
        else:  # cannot happen with KMeans, but never leave a zero centre silently
            x, y, v = km.cluster_centers_[k]
            centres[k] = [float(np.arctan2(y, x) % _TWO_PI) * HUE_PERIOD / _TWO_PI, float(np.hypot(x, y)), v]
    return centres, km.labels_, float(km.inertia_)
