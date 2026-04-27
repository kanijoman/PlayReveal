"""Unit tests for TeamClusterer — K-means clustering and team prediction."""

from __future__ import annotations

import pytest

try:
    from playreveal.detection.models import BoundingBox
    from playreveal.identification.models import JerseyColor, PlayerColorSample
    from playreveal.identification.team_clusterer import InsufficientSamplesError, TeamClusterer
    _SKLEARN_OK = True
except (ImportError, ValueError):
    _SKLEARN_OK = False

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(not _SKLEARN_OK, reason="scikit-learn numpy ABI incompatible"),
]

_DUMMY_BBOX = None if not _SKLEARN_OK else BoundingBox(x_min=0.0, y_min=0.0, x_max=60.0, y_max=120.0)


def _make_samples(
    color_list: list[tuple[float, float, float]],
    track_id_offset: int = 0,
) -> list[PlayerColorSample]:
    """Build PlayerColorSample list from (h, s, v) tuples."""
    return [
        PlayerColorSample(
            track_id=track_id_offset + i % 10,
            frame_idx=i,
            bbox=_DUMMY_BBOX,
            color=JerseyColor(h_mean=h, s_mean=s, v_mean=v, h_std=5.0),
        )
        for i, (h, s, v) in enumerate(color_list)
    ]


class TestTeamClusterer:
    def test_fit_produces_three_clusters(self) -> None:
        """K-means with k=3 must always yield 3 clusters."""
        red = _make_samples([(0.0, 200.0, 200.0)] * 20)
        blue = _make_samples([(120.0, 200.0, 200.0)] * 20, track_id_offset=20)
        white = _make_samples([(60.0, 10.0, 240.0)] * 20, track_id_offset=40)

        clusterer = TeamClusterer(n_clusters=3)
        result = clusterer.fit(red + blue + white)

        assert result.n_clusters == 3
        assert len(result.cluster_centers) == 3

    def test_raises_when_too_few_samples(self) -> None:
        """< n_clusters * 5 samples should raise InsufficientSamplesError."""
        few = _make_samples([(0.0, 200.0, 200.0)] * 3)
        clusterer = TeamClusterer(n_clusters=3)
        with pytest.raises(InsufficientSamplesError):
            clusterer.fit(few)

    def test_predict_team_returns_valid_cluster_index(self) -> None:
        red = _make_samples([(0.0, 200.0, 200.0)] * 20)
        blue = _make_samples([(120.0, 200.0, 200.0)] * 20, track_id_offset=20)
        white = _make_samples([(60.0, 10.0, 240.0)] * 20, track_id_offset=40)

        clusterer = TeamClusterer(n_clusters=3)
        result = clusterer.fit(red + blue + white)

        red_color = JerseyColor(h_mean=0.0, s_mean=200.0, v_mean=200.0, h_std=3.0)
        cluster_idx = clusterer.predict_team(red_color, result)
        assert 0 <= cluster_idx < 3

    def test_similar_colors_map_to_same_cluster(self) -> None:
        """Two similar red samples should predict the same cluster."""
        red = _make_samples([(0.0, 200.0, 200.0)] * 25)
        blue = _make_samples([(120.0, 200.0, 200.0)] * 25, track_id_offset=25)
        white = _make_samples([(60.0, 10.0, 240.0)] * 25, track_id_offset=50)

        clusterer = TeamClusterer(n_clusters=3)
        result = clusterer.fit(red + blue + white)

        c1 = clusterer.predict_team(
            JerseyColor(h_mean=2.0, s_mean=195.0, v_mean=205.0, h_std=3.0), result
        )
        c2 = clusterer.predict_team(
            JerseyColor(h_mean=1.0, s_mean=200.0, v_mean=200.0, h_std=3.0), result
        )
        assert c1 == c2


class TestSuggestLabel:
    """TEAM-01: TeamClusterer.suggest_label() should return (TeamLabel, confidence).

    Bug: method did not exist.
    Fix: static method added to TeamClusterer using fashion-clip CLIP model with
    lazy transformers imports; mocked in tests to avoid loading 600 MB weights.
    """

    def test_returns_valid_label_and_confidence(self, mocker: pytest.MonkeyPatch) -> None:
        """suggest_label() must return a TeamLabel member and a float in [0, 1]."""
        import torch

        from playreveal.db.models import TeamLabel

        _n = 4
        mock_logits = mocker.MagicMock()
        mock_logits.softmax.return_value = torch.tensor([[0.1, 0.1, 0.7, 0.1]])

        mock_outputs = mocker.MagicMock()
        mock_outputs.logits_per_image = mock_logits

        mock_model_instance = mocker.MagicMock(return_value=mock_outputs)
        mocker.patch(
            "playreveal.identification.team_clusterer.CLIPModel.from_pretrained",
            return_value=mock_model_instance,
        )
        mocker.patch(
            "playreveal.identification.team_clusterer.CLIPProcessor.from_pretrained",
            return_value=mocker.MagicMock(),
        )

        color = JerseyColor(h_mean=0.0, s_mean=20.0, v_mean=40.0, h_std=5.0)
        label, confidence = TeamClusterer.suggest_label(color)

        assert isinstance(label, TeamLabel)
        assert 0.0 <= confidence <= 1.0

    def test_label_matches_highest_probability(self, mocker: pytest.MonkeyPatch) -> None:
        """The returned label must correspond to the class with the highest softmax score."""
        import torch

        from playreveal.db.models import TeamLabel

        # Index 1 (TEAM_B) is the highest
        mock_logits = mocker.MagicMock()
        mock_logits.softmax.return_value = torch.tensor([[0.05, 0.80, 0.10, 0.05]])

        mock_outputs = mocker.MagicMock()
        mock_outputs.logits_per_image = mock_logits

        mock_model_instance = mocker.MagicMock(return_value=mock_outputs)
        mocker.patch(
            "playreveal.identification.team_clusterer.CLIPModel.from_pretrained",
            return_value=mock_model_instance,
        )
        mocker.patch(
            "playreveal.identification.team_clusterer.CLIPProcessor.from_pretrained",
            return_value=mocker.MagicMock(),
        )

        color = JerseyColor(h_mean=120.0, s_mean=200.0, v_mean=200.0, h_std=5.0)
        label, confidence = TeamClusterer.suggest_label(color)

        assert label == TeamLabel.TEAM_B
        assert abs(confidence - 0.80) < 0.01
