from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.poisson_model import PoissonGoalsModel, select_most_likely_score


def test_poisson_probabilities_sum_to_one() -> None:
    features = pd.DataFrame(
        [
            {
                "team": "A",
                "global_goals_per_team": 1.35,
                "attack_strength": 1.1,
                "defense_weakness": 0.9,
                "elo": 1600,
                "recent_form_score": 0.1,
            },
            {
                "team": "B",
                "global_goals_per_team": 1.35,
                "attack_strength": 0.95,
                "defense_weakness": 1.05,
                "elo": 1550,
                "recent_form_score": -0.1,
            },
        ]
    )
    config = {
        "model": {
            "venue": {"host_bonus_elo": 0},
            "poisson": {
                "max_goals": 10,
                "min_lambda": 0.15,
                "max_lambda": 4.5,
                "elo_goal_weight": 0.22,
                "form_goal_weight": 0.12,
            },
        }
    }
    pred = PoissonGoalsModel(features, config).predict_match("A", "B", "")
    total = pred.prob_a_win + pred.prob_draw + pred.prob_b_win
    assert abs(total - 1.0) < 1e-9
    assert pred.lambda_a > 0
    assert pred.lambda_b > 0


def test_expected_goals_apply_squad_quality_against_opponent_quality() -> None:
    features = pd.DataFrame(
        [
            {
                "team": "A",
                "global_goals_per_team": 1.35,
                "attack_strength": 1.0,
                "defense_weakness": 1.0,
                "elo": 1500,
                "recent_form_score": 0.0,
            },
            {
                "team": "B",
                "global_goals_per_team": 1.35,
                "attack_strength": 1.0,
                "defense_weakness": 1.0,
                "elo": 1500,
                "recent_form_score": 0.0,
            },
        ]
    )
    config = {
        "model": {
            "venue": {"host_bonus_elo": 0},
            "poisson": {
                "max_goals": 10,
                "min_lambda": 0.15,
                "max_lambda": 4.5,
                "elo_goal_weight": 0.0,
                "form_goal_weight": 0.0,
            },
        }
    }

    model = PoissonGoalsModel(features, config)
    base_a, base_b = model.expected_goals("A", "B", "")
    adjusted_a, adjusted_b = model.expected_goals(
        "A",
        "B",
        "",
        squad_adj_a=1.12,
        squad_adj_b=0.88,
    )

    assert adjusted_a == np.clip(base_a * 1.12 / np.sqrt(0.88), 0.15, 4.5)
    assert adjusted_b == np.clip(base_b * 0.88 / np.sqrt(1.12), 0.15, 4.5)


def test_scoreline_tiebreak_prefers_team_a_win_when_aggregate_team_a_is_likeliest() -> None:
    score = select_most_likely_score(
        [(1, 1, 0.11199673), (1, 0, 0.11193772), (2, 0, 0.11025358)],
        prob_a_win=0.5959,
        prob_draw=0.2348,
        prob_b_win=0.1693,
    )

    assert score == (1, 0)


def test_scoreline_tiebreak_keeps_top_scoreline_when_gap_is_not_technical_tie() -> None:
    score = select_most_likely_score(
        [(1, 1, 0.1130), (1, 0, 0.1110), (2, 0, 0.1000)],
        prob_a_win=0.60,
        prob_draw=0.23,
        prob_b_win=0.17,
    )

    assert score == (1, 1)


def test_scoreline_tiebreak_prefers_draw_when_aggregate_draw_is_likeliest() -> None:
    score = select_most_likely_score(
        [(1, 0, 0.1010), (1, 1, 0.1005), (0, 1, 0.1001)],
        prob_a_win=0.30,
        prob_draw=0.40,
        prob_b_win=0.30,
    )

    assert score == (1, 1)
