"""Hue is circular (OpenCV: 0-179): red straddles 0/179 and must not average to cyan (#107)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from playreveal.detection.models import BoundingBox
from playreveal.identification.color_extractor import JerseyColorExtractor
from playreveal.identification.hsv import circular_mean_hue, cluster_hsv
from playreveal.identification.models import JerseyColor, PlayerColorSample
from playreveal.identification.team_clusterer import TeamClusterer

pytestmark = pytest.mark.unit


def hue_distance(a: float, b: float) -> float:
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def _red_split_crop(h_low: int = 2, h_high: int = 177, size: int = 40) -> np.ndarray:
    """A saturated red jersey whose pixels are half H=2 and half H=177."""
    hsv = np.full((size, size, 3), [h_low, 200, 200], dtype=np.uint8)
    hsv[:, size // 2:, 0] = h_high
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


class TestCircularMeanHue:
    @pytest.mark.parametrize(
        ("hues", "expected"),
        [
            ([10.0, 20.0], 15.0),
            ([2.0, 177.0], 179.5),   # across the wrap: not 89.5
            ([178.0, 4.0], 1.0),
            ([0.0], 0.0),
            ([90.0, 90.0, 90.0], 90.0),
        ],
    )
    def test_mean(self, hues: list[float], expected: float) -> None:
        assert hue_distance(circular_mean_hue(np.array(hues)), expected) < 0.05

    def test_weights_pull_the_mean(self) -> None:
        mean = circular_mean_hue(np.array([10.0, 30.0]), np.array([3.0, 1.0]))
        assert 10.0 < mean < 20.0


class TestExtractorKeepsRedRed:
    def test_a_red_crop_split_across_the_wrap_is_not_cyan_regression(self) -> None:
        """Symptom: half the pixels at H=2 and half at H=177 gave h_mean = 89.5 (cyan, the court)."""
        color = JerseyColorExtractor()._dominant_hsv(_red_split_crop())
        assert hue_distance(color.h_mean, 0.0) < 4.0
        assert color.h_std < 5.0

    def test_white_and_dark_crops_still_work(self) -> None:
        white = cv2.cvtColor(np.full((30, 30, 3), [0, 10, 240], dtype=np.uint8), cv2.COLOR_HSV2BGR)
        assert JerseyColorExtractor()._dominant_hsv(white).s_mean < 50


def _sample(i: int, h: float, s: float = 200.0, v: float = 200.0) -> PlayerColorSample:
    return PlayerColorSample(
        track_id=i, frame_idx=i, bbox=BoundingBox(x_min=0, y_min=0, x_max=10, y_max=20),
        color=JerseyColor(h_mean=h, s_mean=s, v_mean=v, h_std=0.0),
    )


def _red_and_blue() -> list[PlayerColorSample]:
    red_low = [_sample(i, 2.0 + (i % 2)) for i in range(10)]
    red_high = [_sample(10 + i, 176.0 + (i % 2)) for i in range(10)]
    blue = [_sample(20 + i, 110.0 + (i % 2)) for i in range(10)]
    return red_low + red_high + blue


class TestClusteringKeepsATeamTogether:
    def test_red_on_both_sides_of_the_wrap_is_one_cluster_regression(self) -> None:
        """Symptom: a red team was split in two (H≈5 and ≈175) and the rival merged with one half."""
        result = TeamClusterer(n_clusters=2).fit(_red_and_blue())
        labels = result.assignments
        assert len(set(labels[:20])) == 1, "the red team must stay in one cluster"
        assert labels[0] != labels[20], "red and blue must be different clusters"

    def test_cluster_centres_are_circular_means(self) -> None:
        result = TeamClusterer(n_clusters=2).fit(_red_and_blue())
        red = result.cluster_centers[result.assignments[0]]
        assert hue_distance(red.h_mean, 0.0) < 4.0

    def test_predict_team_uses_circular_distance(self) -> None:
        clusterer = TeamClusterer(n_clusters=2)
        result = clusterer.fit(_red_and_blue())
        red_cluster = result.assignments[0]
        near_wrap = JerseyColor(h_mean=178.5, s_mean=200.0, v_mean=200.0, h_std=0.0)
        assert clusterer.predict_team(near_wrap, result) == red_cluster


class TestRoundingStaysInsideTheRange:
    """Symptom: one player with their most saturated pixels at 255 stopped the extraction of the whole game, because
    their mean came out as 255.00000000000009 and a JerseyColor ends at 255 (limahorta-domusa-1, #196)."""

    @pytest.mark.parametrize("size", [19, 40, 59])
    def test_a_fully_saturated_jersey_regression(self, size: int) -> None:
        color = JerseyColorExtractor()._dominant_hsv(np.full((size, size, 3), (0, 0, 200), dtype=np.uint8))
        assert (color.s_mean, color.v_mean) == pytest.approx((255.0, 200.0))

    @pytest.mark.parametrize("size", [5, 8, 11])
    def test_a_team_whose_colour_ends_the_range_regression(self, size: int) -> None:
        saturated = [_sample(i, 5.0, s=255.0) for i in range(size)]
        bright = [_sample(i, 60.0, s=120.0, v=255.0) for i in range(size)]
        dark = [_sample(i, 100.0, s=60.0, v=90.0) for i in range(20)]
        centers = TeamClusterer(n_clusters=3).fit(saturated + bright + dark).cluster_centers
        assert (max(c.s_mean for c in centers), max(c.v_mean for c in centers)) == pytest.approx((255.0, 255.0))


class TestClusterHsvHelper:
    def test_pixels_split_across_the_wrap_form_one_cluster(self) -> None:
        pixels = np.array([[h, 200.0, 200.0] for h in [1, 2, 3, 176, 177, 178]] +
                          [[110.0, 200.0, 200.0]] * 6, dtype=np.float32)
        centers, labels, _ = cluster_hsv(pixels, n_clusters=2, random_state=0, n_init=3)
        assert len(set(labels[:6])) == 1 and labels[0] != labels[6]
        assert hue_distance(float(centers[labels[0]][0]), 0.0) < 3.0


class TestPredictTeamAgreesWithFit:
    def test_every_fitted_sample_is_predicted_into_its_own_cluster_regression(self) -> None:
        """Symptom: centres are circular means of the members but K-means labelled in feature space,
        so predicting a fitted sample could return another cluster than its own assignment."""
        rng = np.random.default_rng(0)  # hues spread over the whole circle: centres are far from the data
        hues = rng.uniform(0, 180, 60)
        sats = rng.uniform(5, 255, 60)
        vals = rng.uniform(20, 255, 60)
        samples = [
            PlayerColorSample(
                track_id=i, frame_idx=i, bbox=BoundingBox(x_min=0, y_min=0, x_max=10, y_max=20),
                color=JerseyColor(h_mean=float(h), s_mean=float(s), v_mean=float(v), h_std=0.0),
            )
            for i, (h, s, v) in enumerate(zip(hues, sats, vals, strict=True))
        ]
        clusterer = TeamClusterer(n_clusters=3)
        result = clusterer.fit(samples)
        predicted = [clusterer.predict_team(s.color, result) for s in samples]
        assert predicted == result.assignments
