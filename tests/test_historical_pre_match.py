from __future__ import annotations

import pandas as pd

from src.features.historical_pre_match import (
    build_prematch_dataset,
    classify_actual_result,
    validate_no_leakage,
)


def _mini_results() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "date": "2020-01-01",
                "home_team": "A",
                "away_team": "B",
                "home_score": 2,
                "away_score": 0,
                "tournament": "Friendly",
                "city": "X",
                "country": "A",
                "neutral": False,
            },
            {
                "date": "2020-01-10",
                "home_team": "C",
                "away_team": "A",
                "home_score": 1,
                "away_score": 1,
                "tournament": "Friendly",
                "city": "Y",
                "country": "C",
                "neutral": False,
            },
            {
                "date": "2020-01-20",
                "home_team": "A",
                "away_team": "B",
                "home_score": 0,
                "away_score": 3,
                "tournament": "Friendly",
                "city": "Z",
                "country": "A",
                "neutral": False,
            },
            {
                "date": "2020-01-20",
                "home_team": "B",
                "away_team": "C",
                "home_score": 1,
                "away_score": 0,
                "tournament": "Friendly",
                "city": "Z",
                "country": "A",
                "neutral": True,
            },
        ]
    )


def test_classify_actual_result() -> None:
    assert classify_actual_result(2, 0) == "team_a_win"
    assert classify_actual_result(1, 1) == "draw"
    assert classify_actual_result(0, 3) == "team_b_win"


def test_rolling_features_use_only_previous_matches() -> None:
    dataset = build_prematch_dataset(_mini_results(), from_year=2020, min_history_matches=0)
    row = dataset[dataset["match_id"] == "20200120_00002"].iloc[0]

    assert row["team_a"] == "A"
    assert row["team_b"] == "B"
    assert row["team_a_matches_played_last_10"] == 2
    assert row["team_a_goals_for_last_10"] == 3
    assert row["team_a_goals_against_last_10"] == 1
    assert row["team_b_matches_played_last_10"] == 1
    assert row["team_b_goals_for_last_10"] == 0
    assert row["team_b_goals_against_last_10"] == 2
    assert row["team_a_history_max_date"] == "2020-01-10"
    assert row["team_b_history_max_date"] == "2020-01-01"
    assert validate_no_leakage(dataset)["leakage_found"] is False


def test_same_day_matches_do_not_enter_current_features() -> None:
    dataset = build_prematch_dataset(_mini_results(), from_year=2020, min_history_matches=0)
    row = dataset[dataset["match_id"] == "20200120_00003"].iloc[0]

    assert row["team_a"] == "B"
    assert row["team_b"] == "C"
    assert row["team_a_matches_played_last_10"] == 1
    assert row["team_b_matches_played_last_10"] == 1
    assert row["team_a_history_max_date"] == "2020-01-01"
    assert row["team_b_history_max_date"] == "2020-01-10"


def test_h2h_uses_only_previous_matches() -> None:
    dataset = build_prematch_dataset(_mini_results(), from_year=2020, min_history_matches=0)
    first = dataset[dataset["match_id"] == "20200101_00000"].iloc[0]
    second = dataset[dataset["match_id"] == "20200120_00002"].iloc[0]

    assert first["h2h_matches_before"] == 0
    assert second["h2h_matches_before"] == 1
    assert second["h2h_goal_diff_before"] == 2
    assert second["h2h_points_team_a_before"] == 3
    assert second["h2h_points_team_b_before"] == 0
    assert second["h2h_max_date_used"] == "2020-01-01"


def test_min_history_filter_drops_low_history_matches() -> None:
    dataset = build_prematch_dataset(
        _mini_results(),
        from_year=2020,
        min_history_matches=1,
        drop_low_history=True,
    )

    assert dataset["match_id"].tolist() == ["20200120_00002", "20200120_00003"]
    assert dataset["history_status"].tolist() == ["sufficient", "sufficient"]
