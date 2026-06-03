from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd


def _load_script_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "heldout_calibration.py"
    spec = importlib.util.spec_from_file_location("heldout_calibration", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_brier_score_wdl() -> None:
    module = _load_script_module()

    score = module.brier_score_wdl(
        pd.DataFrame(
            [
                {"actual_outcome": "home_win", "prob_home_win": 0.7, "prob_draw": 0.2, "prob_away_win": 0.1},
                {"actual_outcome": "draw", "prob_home_win": 0.2, "prob_draw": 0.5, "prob_away_win": 0.3},
            ]
        )
    )

    assert round(score, 4) == 0.26


def test_log_loss_wdl_clips_probabilities() -> None:
    module = _load_script_module()

    score = module.log_loss_wdl(
        pd.DataFrame(
            [
                {"actual_outcome": "away_win", "prob_home_win": 0.0, "prob_draw": 0.0, "prob_away_win": 1.0},
                {"actual_outcome": "home_win", "prob_home_win": 0.0, "prob_draw": 0.5, "prob_away_win": 0.5},
            ]
        ),
        eps=0.01,
    )

    assert round(score, 4) == 2.3076


def test_classify_actual_result() -> None:
    module = _load_script_module()

    assert module.classify_actual_result(2, 1) == "home_win"
    assert module.classify_actual_result(1, 1) == "draw"
    assert module.classify_actual_result(0, 3) == "away_win"


def test_distribution_distance() -> None:
    module = _load_script_module()

    distance = module.distribution_distance(
        {
            "avg_goals_per_match": 2.0,
            "draw_pct": 20.0,
            "clean_sheet_pct": 60.0,
            "btts_pct": 40.0,
            "score_1_0_0_1_pct": 20.0,
        },
        {
            "avg_goals_per_match": 2.4,
            "draw_pct": 25.0,
            "clean_sheet_pct": 55.0,
            "btts_pct": 45.0,
            "score_1_0_0_1_pct": 22.0,
        },
        ["draw_pct", "clean_sheet_pct", "btts_pct", "score_1_0_0_1_pct"],
    )

    assert distance == 27.0


def test_apply_global_goal_factor_scales_in_memory_only() -> None:
    module = _load_script_module()
    features = pd.DataFrame(
        [
            {"team": "A", "global_goals_per_team": 1.4},
            {"team": "B", "global_goals_per_team": 1.4},
        ]
    )

    scaled = module.apply_global_goal_factor(features, 1.1)

    assert scaled["global_goals_per_team"].tolist() == [1.54, 1.54]
    assert features["global_goals_per_team"].tolist() == [1.4, 1.4]
