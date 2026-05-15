from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import root_path
from src.teams import normalize_team


def load_results(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(root_path(path))
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["home_team"] = df["home_team"].map(normalize_team)
    df["away_team"] = df["away_team"].map(normalize_team)
    df["neutral"] = df["neutral"].astype(bool)
    return df


def load_fixture(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(root_path(path))
    df["team_a"] = df["team_a"].map(normalize_team)
    df["team_b"] = df["team_b"].map(normalize_team)
    df["is_neutral"] = df["is_neutral"].astype(bool)
    return df


def load_elo(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(root_path(path))
    df["team"] = df["team"].map(normalize_team)
    return df


def load_fifa_rankings(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(root_path(path))
    df["team"] = df["team"].map(normalize_team)
    return df
