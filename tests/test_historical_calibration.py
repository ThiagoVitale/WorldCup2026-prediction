from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd


def _load_script_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "historical_calibration.py"
    spec = importlib.util.spec_from_file_location("historical_calibration", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_scoreline_helpers() -> None:
    module = _load_script_module()

    assert module.parse_scoreline("2-1") == (2, 1)
    assert module.score_has_clean_sheet("2-0")
    assert module.score_has_clean_sheet("0-0")
    assert not module.score_has_clean_sheet("2-1")
    assert module.score_is_btts("3-2")
    assert not module.score_is_btts("3-0")
    assert module.total_goals_bucket("2-2") == "4+"
    assert module.total_goals_bucket("1-1") == "2"
    assert module.scoreline_family("2-1") == "2-1/1-2"
    assert module.scoreline_family("1-2") == "2-1/1-2"
    assert module.scoreline_family("0-0") == "0-0"


def test_calculate_scoreline_metrics_on_mini_dataset() -> None:
    module = _load_script_module()
    matches = pd.DataFrame(
        [
            {"score": "0-0"},
            {"score": "1-0"},
            {"score": "2-1"},
            {"score": "3-0"},
        ]
    )

    metrics = module.calculate_scoreline_metrics(matches, score_column="score", label="mini")

    assert metrics["matches"] == 4
    assert metrics["avg_goals_per_match"] == 1.75
    assert metrics["draw_pct"] == 25.0
    assert metrics["clean_sheet_pct"] == 75.0
    assert metrics["btts_pct"] == 25.0
    assert metrics["total_0_goals_pct"] == 25.0
    assert metrics["total_1_goal_pct"] == 25.0
    assert metrics["total_3_goals_pct"] == 50.0
    assert metrics["win_margin_1_pct"] == 50.0
    assert metrics["win_margin_3plus_pct"] == 25.0
    assert metrics["score_2_1_1_2_pct"] == 25.0
