from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import ensure_parent, root_path
from src.teams import GROUPS, HOST_COUNTRIES, normalize_team


GROUP_BY_TEAM = {team: group for group, teams in GROUPS.items() for team in teams}
POSITION_BY_TEAM = {team: i + 1 for group, teams in GROUPS.items() for i, team in enumerate(teams)}


def _fixture_from_results(results_path: str | Path) -> pd.DataFrame | None:
    path = root_path(results_path)
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if "home_score" not in df or "away_score" not in df:
        return None
    mask = (
        (df["tournament"] == "FIFA World Cup")
        & df["date"].between("2026-06-11", "2026-06-27")
        & df["home_score"].isna()
        & df["away_score"].isna()
    )
    fixture = df.loc[mask, ["date", "home_team", "away_team", "city", "country", "neutral"]].copy()
    if len(fixture) != 72:
        return None
    fixture["team_a"] = fixture["home_team"].map(normalize_team)
    fixture["team_b"] = fixture["away_team"].map(normalize_team)
    return fixture


def _fallback_fixture() -> pd.DataFrame:
    # Standard four-team World Cup group order, matching the official 2026 draw positions.
    pattern = [(1, 2), (3, 4), (4, 2), (1, 3), (4, 1), (2, 3)]
    rows: list[dict[str, object]] = []
    for group, teams in GROUPS.items():
        for round_index, (a_pos, b_pos) in enumerate(pattern, start=1):
            team_a = teams[a_pos - 1]
            team_b = teams[b_pos - 1]
            country = HOST_COUNTRIES.get(team_a, "Neutral")
            rows.append(
                {
                    "date": None,
                    "home_team": team_a,
                    "away_team": team_b,
                    "city": None,
                    "country": country,
                    "neutral": team_a not in HOST_COUNTRIES,
                    "team_a": team_a,
                    "team_b": team_b,
                }
            )
    return pd.DataFrame(rows)


def build_fixture(results_path: str | Path, output_path: str | Path) -> pd.DataFrame:
    fixture = _fixture_from_results(results_path)
    if fixture is None:
        fixture = _fallback_fixture()

    fixture["group"] = fixture["team_a"].map(GROUP_BY_TEAM)
    fixture["team_a_position"] = fixture["team_a"].map(POSITION_BY_TEAM)
    fixture["team_b_position"] = fixture["team_b"].map(POSITION_BY_TEAM)
    fixture["match_id"] = [f"{group}{i:02d}" for group in fixture["group"] for i in [0]]
    fixture["match_number"] = range(1, len(fixture) + 1)
    fixture["date"] = pd.to_datetime(fixture["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    fixture["venue"] = fixture["city"]
    fixture["host_country"] = fixture["country"].map(normalize_team)
    fixture["is_neutral"] = fixture["neutral"].astype(bool)
    fixture["source"] = "martj42/international_results future fixtures or static fallback"

    fixture = fixture[
        [
            "match_number",
            "match_id",
            "date",
            "group",
            "team_a",
            "team_b",
            "team_a_position",
            "team_b_position",
            "venue",
            "host_country",
            "is_neutral",
            "source",
        ]
    ].sort_values(["date", "match_number"], na_position="last")

    fixture["match_id"] = fixture.groupby("group").cumcount().add(1)
    fixture["match_id"] = fixture["group"] + fixture["match_id"].astype(str).str.zfill(2)

    destination = ensure_parent(output_path)
    fixture.to_csv(destination, index=False, encoding="utf-8")
    return fixture


def main() -> None:
    from src.config import load_config

    config = load_config()
    build_fixture(config["paths"]["historical_results"], config["paths"]["fixture"])


if __name__ == "__main__":
    main()
