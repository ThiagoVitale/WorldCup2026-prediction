from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd


def _load_script_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "heldout_calibration_prematch.py"
    spec = importlib.util.spec_from_file_location("heldout_calibration_prematch", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_log_loss_wdl_clips_probabilities() -> None:
    module = _load_script_module()
    probs = pd.DataFrame(
        [
            {"team_a_win": 1.0, "draw": 0.0, "team_b_win": 0.0},
            {"team_a_win": 0.0, "draw": 0.0, "team_b_win": 1.0},
        ]
    )
    actual = pd.Series(["team_a_win", "draw"])

    assert round(module.log_loss_wdl(probs, actual, eps=0.01), 4) == 2.3076


def test_brier_score_wdl() -> None:
    module = _load_script_module()
    probs = pd.DataFrame(
        [
            {"team_a_win": 0.7, "draw": 0.2, "team_b_win": 0.1},
            {"team_a_win": 0.2, "draw": 0.5, "team_b_win": 0.3},
        ]
    )
    actual = pd.Series(["team_a_win", "draw"])

    assert round(module.brier_score_wdl(probs, actual), 4) == 0.26


def test_calibration_buckets_for_favorite_probability() -> None:
    module = _load_script_module()
    predictions = pd.DataFrame(
        [
            {"actual_result": "team_a_win", "team_a_win": 0.60, "draw": 0.25, "team_b_win": 0.15},
            {"actual_result": "team_b_win", "team_a_win": 0.20, "draw": 0.20, "team_b_win": 0.60},
            {"actual_result": "draw", "team_a_win": 0.55, "draw": 0.25, "team_b_win": 0.20},
        ]
    )

    buckets = module.calibration_buckets(predictions, "demo")

    mid = buckets[buckets["favorite_prob_bucket"] == "0.55-0.65"].iloc[0]
    assert mid["matches"] == 3
    assert round(mid["avg_favorite_prob"], 4) == 0.5833
    assert round(mid["favorite_win_rate"], 2) == 66.67


def test_softmax_probabilities_sum_to_one_and_follow_score_direction() -> None:
    module = _load_script_module()
    probs = module.softmax_probabilities(
        pd.Series([1.0, -1.0]),
        {"team_a_win": 0.45, "draw": 0.25, "team_b_win": 0.30},
        beta=0.8,
        draw_penalty=0.2,
    )

    assert probs.shape == (2, 3)
    assert probs.round(8).sum(axis=1).tolist() == [1.0, 1.0]
    assert probs.iloc[0]["team_a_win"] > probs.iloc[0]["team_b_win"]
    assert probs.iloc[1]["team_b_win"] > probs.iloc[1]["team_a_win"]


def test_confusion_matrix_wdl_contains_all_classes() -> None:
    module = _load_script_module()
    probs = pd.DataFrame(
        [
            {"team_a_win": 0.7, "draw": 0.2, "team_b_win": 0.1},
            {"team_a_win": 0.2, "draw": 0.6, "team_b_win": 0.2},
            {"team_a_win": 0.2, "draw": 0.2, "team_b_win": 0.6},
        ]
    )
    actual = pd.Series(["team_a_win", "team_b_win", "draw"])

    matrix = module.confusion_matrix_wdl(probs, actual)

    assert matrix.set_index("actual").loc["team_a_win", "team_a_win"] == 1
    assert matrix.set_index("actual").loc["team_b_win", "draw"] == 1
    assert set(matrix["actual"]) == {"team_a_win", "draw", "team_b_win"}


def test_scoreline_family_groups_mirrored_scores() -> None:
    module = _load_script_module()

    assert module.scoreline_family("2-1") == "2-1/1-2"
    assert module.scoreline_family("1-2") == "2-1/1-2"
    assert module.scoreline_family("0-0") == "0-0"
    assert module.scoreline_family("4-3") == "other"
