from __future__ import annotations

import numpy as np
import pandas as pd

from src.simulation import group_simulator
from src.simulation.group_simulator import run_group_stage_simulation
from src.simulation.tiebreakers import TeamStats, rank_group, rank_group_indices, rank_third_placed


def test_h2h_breaks_same_points_before_global_goal_difference() -> None:
    stats = {
        "A": TeamStats("A", points=6, goals_for=3, goals_against=3, fifa_rank=10),
        "B": TeamStats("B", points=6, goals_for=10, goals_against=2, fifa_rank=20),
        "C": TeamStats("C", points=3, goals_for=3, goals_against=4, fifa_rank=30),
        "D": TeamStats("D", points=3, goals_for=1, goals_against=8, fifa_rank=40),
    }
    scores = {
        ("A", "B"): (1, 0),
        ("A", "C"): (1, 2),
        ("A", "D"): (1, 0),
        ("B", "C"): (5, 0),
        ("B", "D"): (5, 1),
        ("C", "D"): (1, 0),
    }
    assert rank_group(stats, scores)[:2] == ["A", "B"]


def test_best_thirds_use_points_gd_gf_then_fifa_rank() -> None:
    teams = [
        TeamStats("A", points=4, goals_for=2, goals_against=2, fifa_rank=30),
        TeamStats("B", points=4, goals_for=3, goals_against=3, fifa_rank=20),
        TeamStats("C", points=3, goals_for=8, goals_against=2, fifa_rank=1),
    ]
    assert [team.team for team in rank_third_placed(teams)] == ["B", "A", "C"]


def test_productive_rank_indices_uses_global_goal_difference_after_h2h_tie() -> None:
    h2h = np.zeros((2, 2), dtype=np.int16)

    ranked = rank_group_indices(
        points=np.array([4, 4], dtype=np.int16),
        gf=np.array([3, 2], dtype=np.int16),
        ga=np.array([1, 1], dtype=np.int16),
        fifa_ranks=np.array([20, 10], dtype=np.int16),
        h2h=h2h,
    )

    assert ranked == [0, 1]


def test_productive_rank_indices_uses_h2h_before_global_goal_difference() -> None:
    h2h = np.zeros((2, 2), dtype=np.int16)
    h2h[0, 1] = 1
    h2h[1, 0] = 0

    ranked = rank_group_indices(
        points=np.array([6, 6], dtype=np.int16),
        gf=np.array([3, 10], dtype=np.int16),
        ga=np.array([3, 2], dtype=np.int16),
        fifa_ranks=np.array([20, 10], dtype=np.int16),
        h2h=h2h,
    )

    assert ranked == [0, 1]


def test_productive_rank_indices_resolves_triple_tie_with_h2h_mini_table() -> None:
    h2h = np.zeros((3, 3), dtype=np.int16)
    h2h[0, 1] = 1
    h2h[1, 0] = 0
    h2h[1, 2] = 2
    h2h[2, 1] = 0
    h2h[2, 0] = 1
    h2h[0, 2] = 0

    ranked = rank_group_indices(
        points=np.array([3, 3, 3], dtype=np.int16),
        gf=np.array([1, 2, 1], dtype=np.int16),
        ga=np.array([1, 1, 2], dtype=np.int16),
        fifa_ranks=np.array([30, 20, 10], dtype=np.int16),
        h2h=h2h,
    )

    assert ranked == [1, 0, 2]


def test_productive_rank_indices_uses_fifa_rank_for_total_tie() -> None:
    h2h = np.zeros((2, 2), dtype=np.int16)

    ranked = rank_group_indices(
        points=np.array([1, 1], dtype=np.int16),
        gf=np.array([1, 1], dtype=np.int16),
        ga=np.array([1, 1], dtype=np.int16),
        fifa_ranks=np.array([20, 10], dtype=np.int16),
        h2h=h2h,
    )

    assert ranked == [1, 0]


def test_run_group_stage_simulation_uses_productive_h2h_tiebreaker(monkeypatch) -> None:
    fixture = pd.DataFrame(
        [
            {"group": "X", "team_a": "A", "team_b": "B", "host_country": ""},
            {"group": "X", "team_a": "C", "team_b": "D", "host_country": ""},
            {"group": "X", "team_a": "D", "team_b": "B", "host_country": ""},
            {"group": "X", "team_a": "A", "team_b": "C", "host_country": ""},
            {"group": "X", "team_a": "D", "team_b": "A", "host_country": ""},
            {"group": "X", "team_a": "B", "team_b": "C", "host_country": ""},
        ]
    )
    team_features = pd.DataFrame(
        [
            {"team": "A", "fifa_rank": 20},
            {"team": "B", "fifa_rank": 10},
            {"team": "C", "fifa_rank": 30},
            {"team": "D", "fifa_rank": 40},
        ]
    )
    scores = iter([(1, 0), (0, 1), (1, 1), (0, 2), (0, 0), (5, 0)])

    class FakeModel:
        def expected_goals(self, *_args, **_kwargs):
            return 1.0, 1.0

    def fake_simulate_goals(_lambda_a, _lambda_b, n, _rng):
        goals_a, goals_b = next(scores)
        return np.array([goals_a] * n), np.array([goals_b] * n)

    monkeypatch.setattr(group_simulator, "simulate_goals", fake_simulate_goals)

    result = run_group_stage_simulation(
        fixture=fixture,
        model=FakeModel(),
        team_features=team_features,
        n_simulations=1,
        seed=2026,
    )

    positions = result.qualification.set_index("team")
    assert positions.loc["A", "prob_finish_2"] == 1.0
    assert positions.loc["B", "prob_finish_3"] == 1.0
