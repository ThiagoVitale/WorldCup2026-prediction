from __future__ import annotations

from src.simulation.tiebreakers import TeamStats, rank_group, rank_third_placed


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
