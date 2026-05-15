from __future__ import annotations

import pandas as pd

from src.models.poisson_model import PoissonGoalsModel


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
