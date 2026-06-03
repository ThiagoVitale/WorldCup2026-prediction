from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from src.teams import tournament_teams


def _load_script_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_full_pipeline.py"
    spec = importlib.util.spec_from_file_location("run_full_pipeline", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_validate_team_csv_accepts_exact_tournament_team_coverage(tmp_path) -> None:
    module = _load_script_module()
    path = tmp_path / "teams.csv"
    pd.DataFrame({"team": tournament_teams()}).to_csv(path, index=False)

    assert module.validate_team_csv(path, label="teams") == 48


def test_validate_team_csv_rejects_missing_or_extra_teams(tmp_path) -> None:
    module = _load_script_module()
    path = tmp_path / "teams.csv"
    teams = tournament_teams()
    pd.DataFrame({"team": teams[:-1] + ["Extra FC"]}).to_csv(path, index=False)

    with pytest.raises(module.ValidationError, match="missing teams.*extra teams"):
        module.validate_team_csv(path, label="teams")


def test_validate_match_csv_accepts_expected_match_count(tmp_path) -> None:
    module = _load_script_module()
    path = tmp_path / "matches.csv"
    pd.DataFrame({"match_id": [f"M{i:02d}" for i in range(72)]}).to_csv(path, index=False)

    assert module.validate_match_csv(path, expected_rows=72, label="matches") == 72


def test_validate_match_csv_rejects_wrong_match_count(tmp_path) -> None:
    module = _load_script_module()
    path = tmp_path / "matches.csv"
    pd.DataFrame({"match_id": ["M01"]}).to_csv(path, index=False)

    with pytest.raises(module.ValidationError, match="expected 72 rows"):
        module.validate_match_csv(path, expected_rows=72, label="matches")
