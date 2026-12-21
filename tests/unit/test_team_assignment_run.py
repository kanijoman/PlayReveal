"""Assigning teams is bound to the extraction whose clusters the user saw (#151).

A re-extraction recreates the clusters with the same indices. A tab that still showed the old ones
could label a different colour: the label is now only accepted for the extraction run it was made on.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit


def _assign(api, game_id: str, run_id: str | None, labels: dict[int, str]):
    return api.request("POST", f"/games/{game_id}/teams/assign", json={
        "extraction_run_id": run_id,
        "assignments": [{"cluster_index": i, "label": lab} for i, lab in labels.items()],
    })


class TestTheClustersCarryTheirRun:
    def test_get_teams_returns_the_run_that_generated_the_clusters(self, api) -> None:
        game_id = api.make_game("TEAM_ASSIGNMENT", extraction_run_id="run-1")
        api.add_clusters(game_id, [None, None])
        body = api.request("GET", f"/games/{game_id}/teams").json()
        assert body["extraction_run_id"] == "run-1"
        assert [c["cluster_index"] for c in body["clusters"]] == [0, 1]


class TestAssignmentsAreBoundToTheRun:
    def test_the_labels_of_the_current_run_are_saved(self, api) -> None:
        game_id = api.make_game("TEAM_ASSIGNMENT", extraction_run_id="run-1")
        api.add_clusters(game_id, [None, None])
        resp = _assign(api, game_id, "run-1", {0: "TEAM_A", 1: "TEAM_B"})
        assert resp.status_code == 200
        assert [c.assigned_label for c in api.game(game_id).clusters] == ["TEAM_A", "TEAM_B"]

    def test_labels_made_on_a_replaced_extraction_are_refused_regression(self, api) -> None:
        """Symptom: a tab with the clusters of run 1 saved labels after run 2 recreated the clusters
        with the same indices, and the label landed on a different colour."""
        game_id = api.make_game("TEAM_ASSIGNMENT", extraction_run_id="run-2")
        api.add_clusters(game_id, [None, None])
        resp = _assign(api, game_id, "run-1", {0: "TEAM_A"})
        assert resp.status_code == 409
        assert "extracted again" in resp.json()["detail"]
        assert [c.assigned_label for c in api.game(game_id).clusters] == [None, None]

    def test_a_request_without_the_run_is_invalid_regression(self, api) -> None:
        """Symptom: a client that omits the run would bypass the check."""
        game_id = api.make_game("TEAM_ASSIGNMENT", extraction_run_id="run-1")
        api.add_clusters(game_id, [None])
        resp = api.request("POST", f"/games/{game_id}/teams/assign", json={
            "assignments": [{"cluster_index": 0, "label": "TEAM_A"}],
        })
        assert resp.status_code == 422

    def test_a_game_without_a_recorded_run_accepts_null(self, api) -> None:
        """Games extracted before the run id existed have none: null matches null, a value does not."""
        game_id = api.make_game("TEAM_ASSIGNMENT")
        api.add_clusters(game_id, [None])
        assert _assign(api, game_id, None, {0: "TEAM_A"}).status_code == 200
        assert _assign(api, game_id, "run-1", {0: "TEAM_B"}).status_code == 409


class TestARunInProgressDoesNotVouchForTheOldClusters:
    """Review of #156: while a new extraction runs the game already holds its id but still the
    clusters of the previous one. A GET then returned the new id with the old clusters, so labels
    chosen on those clusters were accepted once the new run published its own."""

    def test_get_teams_gives_no_run_while_one_is_running_regression(self, api) -> None:
        game_id = api.make_game("TEAM_ASSIGNMENT", extraction_run_id="run-2", extraction_status="RUNNING")
        api.add_clusters(game_id, [None, None])
        body = api.request("GET", f"/games/{game_id}/teams").json()
        assert body["extraction_run_id"] is None and len(body["clusters"]) == 2

    def test_labels_read_while_running_are_refused_once_the_run_publishes_regression(self, api) -> None:
        game_id = api.make_game("TEAM_ASSIGNMENT", extraction_run_id="run-2", extraction_status="RUNNING")
        api.add_clusters(game_id, [None, None])
        seen = api.request("GET", f"/games/{game_id}/teams").json()["extraction_run_id"]
        api.update(game_id, extraction_status="DONE")  # run-2 published its clusters
        assert _assign(api, game_id, seen, {0: "TEAM_A"}).status_code == 409
        assert [c.assigned_label for c in api.game(game_id).clusters] == [None, None]
