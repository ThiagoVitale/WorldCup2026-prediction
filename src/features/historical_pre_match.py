from __future__ import annotations

import math
import unicodedata
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from src.config import root_path
from src.teams import normalize_team_name


ROLLING_WINDOWS = {
    "last_5": 5,
    "last_10": 10,
    "last_20": 20,
}
THREE_YEAR_WINDOW = "last_3_years"
REQUIRED_HISTORICAL_COLUMNS = [
    "date",
    "home_team",
    "away_team",
    "home_score",
    "away_score",
    "tournament",
    "neutral",
]


def classify_actual_result(goals_a: int | float, goals_b: int | float) -> str:
    if int(goals_a) > int(goals_b):
        return "team_a_win"
    if int(goals_b) > int(goals_a):
        return "team_b_win"
    return "draw"


def _fold_text(value: object) -> str:
    normalized = unicodedata.normalize("NFKD", str(value or ""))
    ascii_text = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    return " ".join(ascii_text.casefold().split())


def _to_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if pd.isna(value):
        return False
    text = str(value).strip().casefold()
    return text in {"true", "1", "yes", "y", "si", "s"}


def normalize_historical_results(matches: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in REQUIRED_HISTORICAL_COLUMNS if column not in matches.columns]
    if missing:
        raise ValueError(f"historical results missing required columns: {missing}")

    normalized = matches.copy()
    normalized["_source_index"] = range(len(normalized))
    normalized["date"] = pd.to_datetime(normalized["date"], errors="coerce")
    normalized = normalized.dropna(subset=["date", "home_team", "away_team", "home_score", "away_score"]).copy()
    normalized["home_team"] = normalized["home_team"].map(normalize_team_name)
    normalized["away_team"] = normalized["away_team"].map(normalize_team_name)
    normalized["home_score"] = pd.to_numeric(normalized["home_score"], errors="coerce").astype("Int64")
    normalized["away_score"] = pd.to_numeric(normalized["away_score"], errors="coerce").astype("Int64")
    normalized = normalized.dropna(subset=["home_score", "away_score"]).copy()
    normalized["home_score"] = normalized["home_score"].astype(int)
    normalized["away_score"] = normalized["away_score"].astype(int)
    normalized["neutral"] = normalized["neutral"].map(_to_bool)
    normalized["tournament"] = normalized["tournament"].fillna("").astype(str)
    return normalized.sort_values(["date", "_source_index"]).reset_index(drop=True)


def tournament_category(tournament: str) -> str:
    name = _fold_text(tournament)
    if name == "fifa world cup":
        return "world_cup"
    if "qualification" in name or "qualifier" in name:
        return "qualifier"
    if name in {
        "uefa euro",
        "copa america",
        "african cup of nations",
        "africa cup of nations",
        "afc asian cup",
        "gold cup",
    }:
        return "continental"
    if "friendly" in name:
        return "friendly"
    if "nations league" in name:
        return "nations_league"
    return "other"


def _empty_stat_block(suffix: str) -> dict[str, Any]:
    return {
        f"matches_played_{suffix}": 0,
        f"wins_{suffix}": 0,
        f"draws_{suffix}": 0,
        f"losses_{suffix}": 0,
        f"goals_for_{suffix}": 0,
        f"goals_against_{suffix}": 0,
        f"goal_diff_{suffix}": 0,
        f"avg_goals_for_{suffix}": pd.NA,
        f"avg_goals_against_{suffix}": pd.NA,
        f"clean_sheet_rate_{suffix}": pd.NA,
        f"btts_rate_{suffix}": pd.NA,
        f"form_points_{suffix}": 0,
    }


def _summarize_records(records: list[dict[str, Any]], suffix: str) -> dict[str, Any]:
    if not records:
        return _empty_stat_block(suffix)
    n_matches = len(records)
    wins = sum(1 for record in records if record["result"] == "win")
    draws = sum(1 for record in records if record["result"] == "draw")
    losses = sum(1 for record in records if record["result"] == "loss")
    goals_for = sum(int(record["goals_for"]) for record in records)
    goals_against = sum(int(record["goals_against"]) for record in records)
    clean_sheets = sum(1 for record in records if int(record["goals_against"]) == 0)
    btts = sum(1 for record in records if int(record["goals_for"]) > 0 and int(record["goals_against"]) > 0)
    points = wins * 3 + draws
    return {
        f"matches_played_{suffix}": n_matches,
        f"wins_{suffix}": wins,
        f"draws_{suffix}": draws,
        f"losses_{suffix}": losses,
        f"goals_for_{suffix}": goals_for,
        f"goals_against_{suffix}": goals_against,
        f"goal_diff_{suffix}": goals_for - goals_against,
        f"avg_goals_for_{suffix}": round(goals_for / n_matches, 4),
        f"avg_goals_against_{suffix}": round(goals_against / n_matches, 4),
        f"clean_sheet_rate_{suffix}": round(clean_sheets / n_matches, 4),
        f"btts_rate_{suffix}": round(btts / n_matches, 4),
        f"form_points_{suffix}": points,
    }


def _team_features(prefix: str, records: list[dict[str, Any]], match_date: pd.Timestamp) -> dict[str, Any]:
    features: dict[str, Any] = {
        f"{prefix}_prior_matches": len(records),
        f"{prefix}_history_max_date": records[-1]["date"].strftime("%Y-%m-%d") if records else "",
    }
    for suffix, size in ROLLING_WINDOWS.items():
        features.update({f"{prefix}_{key}": value for key, value in _summarize_records(records[-size:], suffix).items()})

    start_date = match_date - pd.DateOffset(years=3)
    recent_records = [record for record in records if record["date"] >= start_date]
    features.update(
        {f"{prefix}_{key}": value for key, value in _summarize_records(recent_records, THREE_YEAR_WINDOW).items()}
    )
    return features


def _points_for(goals_for: int, goals_against: int) -> int:
    if goals_for > goals_against:
        return 3
    if goals_for == goals_against:
        return 1
    return 0


def _h2h_key(team_a: str, team_b: str) -> tuple[str, str]:
    return tuple(sorted([team_a, team_b]))


def _h2h_features(team_a: str, team_b: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    goal_diff = 0
    points_a = 0
    points_b = 0
    for record in records:
        if record["home_team"] == team_a:
            goals_a = int(record["home_score"])
            goals_b = int(record["away_score"])
        else:
            goals_a = int(record["away_score"])
            goals_b = int(record["home_score"])
        goal_diff += goals_a - goals_b
        points_a += _points_for(goals_a, goals_b)
        points_b += _points_for(goals_b, goals_a)
    return {
        "h2h_matches_before": len(records),
        "h2h_goal_diff_before": goal_diff,
        "h2h_points_team_a_before": points_a,
        "h2h_points_team_b_before": points_b,
        "h2h_max_date_used": records[-1]["date"].strftime("%Y-%m-%d") if records else "",
    }


def _feature_max_date(row: dict[str, Any]) -> str:
    dates = [
        str(row.get("team_a_history_max_date", "")),
        str(row.get("team_b_history_max_date", "")),
        str(row.get("h2h_max_date_used", "")),
    ]
    dates = [date for date in dates if date]
    return max(dates) if dates else ""


def _numeric_delta(value_a: Any, value_b: Any) -> Any:
    if pd.isna(value_a) or pd.isna(value_b):
        return pd.NA
    return round(float(value_a) - float(value_b), 6)


def _add_delta_features(row: dict[str, Any]) -> None:
    for key, value_a in list(row.items()):
        if not key.startswith("team_a_"):
            continue
        suffix = key.removeprefix("team_a_")
        if suffix in {"history_max_date"}:
            continue
        team_b_key = f"team_b_{suffix}"
        if team_b_key not in row:
            continue
        if isinstance(value_a, (int, float)) or not pd.isna(value_a):
            value_b = row[team_b_key]
            try:
                row[f"delta_{suffix}"] = _numeric_delta(value_a, value_b)
            except (TypeError, ValueError):
                continue


def _team_records_from_match(match: pd.Series) -> tuple[dict[str, Any], dict[str, Any]]:
    home_score = int(match["home_score"])
    away_score = int(match["away_score"])
    date = match["date"]
    home = {
        "date": date,
        "goals_for": home_score,
        "goals_against": away_score,
        "result": "win" if home_score > away_score else "draw" if home_score == away_score else "loss",
    }
    away = {
        "date": date,
        "goals_for": away_score,
        "goals_against": home_score,
        "result": "win" if away_score > home_score else "draw" if away_score == home_score else "loss",
    }
    return home, away


def _match_is_selected(match: pd.Series, from_year: int | None, tournament_filter: set[str] | None) -> bool:
    if from_year is not None and int(match["date"].year) < int(from_year):
        return False
    if tournament_filter is not None and _fold_text(match["tournament"]) not in tournament_filter:
        return False
    return True


def build_prematch_dataset(
    matches: pd.DataFrame,
    from_year: int | None = None,
    tournaments: Iterable[str] | None = None,
    min_history_matches: int = 0,
    drop_low_history: bool = False,
) -> pd.DataFrame:
    normalized = normalize_historical_results(matches)
    tournament_filter = {_fold_text(tournament) for tournament in tournaments} if tournaments else None
    histories: dict[str, list[dict[str, Any]]] = {}
    h2h_histories: dict[tuple[str, str], list[dict[str, Any]]] = {}
    rows: list[dict[str, Any]] = []

    for match_date, group in normalized.groupby("date", sort=True):
        pending_rows: list[dict[str, Any]] = []
        for _, match in group.iterrows():
            team_a = str(match["home_team"])
            team_b = str(match["away_team"])
            history_a = histories.get(team_a, [])
            history_b = histories.get(team_b, [])
            h2h_records = h2h_histories.get(_h2h_key(team_a, team_b), [])
            history_sufficient = len(history_a) >= min_history_matches and len(history_b) >= min_history_matches
            if _match_is_selected(match, from_year, tournament_filter):
                row: dict[str, Any] = {
                    "match_id": f"{match_date:%Y%m%d}_{int(match['_source_index']):05d}",
                    "date": match_date.strftime("%Y-%m-%d"),
                    "tournament": match["tournament"],
                    "tournament_category": tournament_category(str(match["tournament"])),
                    "team_a": team_a,
                    "team_b": team_b,
                    "neutral": bool(match["neutral"]),
                    "home_advantage": not bool(match["neutral"]),
                    "actual_score": f"{int(match['home_score'])}-{int(match['away_score'])}",
                    "actual_result": classify_actual_result(match["home_score"], match["away_score"]),
                    "history_status": "sufficient" if history_sufficient else "history_low",
                    "history_sufficient": bool(history_sufficient),
                    "min_history_matches": int(min_history_matches),
                }
                for optional in ["city", "country"]:
                    if optional in match:
                        row[optional] = match[optional]
                row.update(_team_features("team_a", history_a, match_date))
                row.update(_team_features("team_b", history_b, match_date))
                row.update(_h2h_features(team_a, team_b, h2h_records))
                row["feature_max_date_used"] = _feature_max_date(row)
                _add_delta_features(row)
                if history_sufficient or not drop_low_history:
                    pending_rows.append(row)

        rows.extend(pending_rows)

        for _, match in group.iterrows():
            team_a = str(match["home_team"])
            team_b = str(match["away_team"])
            home_record, away_record = _team_records_from_match(match)
            histories.setdefault(team_a, []).append(home_record)
            histories.setdefault(team_b, []).append(away_record)
            h2h_histories.setdefault(_h2h_key(team_a, team_b), []).append(
                {
                    "date": match["date"],
                    "home_team": team_a,
                    "away_team": team_b,
                    "home_score": int(match["home_score"]),
                    "away_score": int(match["away_score"]),
                }
            )

    return pd.DataFrame(rows)


def validate_no_leakage(dataset: pd.DataFrame) -> dict[str, Any]:
    if dataset.empty:
        return {"leakage_found": False, "checked_rows": 0, "violations": []}
    violations: list[dict[str, Any]] = []
    frame = dataset.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    for _, row in frame.iterrows():
        match_date = row["date"]
        for column in ["team_a_history_max_date", "team_b_history_max_date", "h2h_max_date_used", "feature_max_date_used"]:
            value = row.get(column, "")
            if value == "" or pd.isna(value):
                continue
            used_date = pd.to_datetime(value, errors="coerce")
            if pd.notna(used_date) and used_date >= match_date:
                violations.append(
                    {
                        "match_id": row.get("match_id", ""),
                        "date": match_date.strftime("%Y-%m-%d"),
                        "column": column,
                        "used_date": used_date.strftime("%Y-%m-%d"),
                    }
                )
    return {
        "leakage_found": bool(violations),
        "checked_rows": int(len(frame)),
        "violations": violations,
    }


def _audit_snapshot(path: str | Path, date_column: str, value_columns: list[str]) -> dict[str, Any]:
    resolved = root_path(path)
    if not resolved.exists():
        return {
            "path": str(resolved),
            "exists": False,
            "status": "missing",
            "usable_for_prematch": False,
        }
    frame = pd.read_csv(resolved)
    dates = pd.to_datetime(frame[date_column], errors="coerce") if date_column in frame.columns else pd.Series(dtype="datetime64[ns]")
    unique_dates = int(dates.dropna().dt.strftime("%Y-%m-%d").nunique()) if not dates.empty else 0
    historical_available = unique_dates > 12 and dates.min().year < dates.max().year
    if date_column not in frame.columns:
        status = "no_date_column"
    elif historical_available:
        status = "historical_snapshots_available"
    else:
        status = "snapshot_current_only"
    return {
        "path": str(resolved),
        "exists": True,
        "rows": int(len(frame)),
        "columns": list(frame.columns),
        "date_column": date_column if date_column in frame.columns else "",
        "unique_dates": unique_dates,
        "min_date": dates.min().strftime("%Y-%m-%d") if not dates.dropna().empty else "",
        "max_date": dates.max().strftime("%Y-%m-%d") if not dates.dropna().empty else "",
        "value_columns_present": [column for column in value_columns if column in frame.columns],
        "status": status,
        "usable_for_prematch": bool(historical_available),
    }


def audit_temporal_data_sources(
    historical_path: str | Path,
    elo_path: str | Path | None = None,
    fifa_path: str | Path | None = None,
) -> dict[str, Any]:
    historical = pd.read_csv(root_path(historical_path), nrows=5)
    historical_columns = list(historical.columns)
    missing = [column for column in REQUIRED_HISTORICAL_COLUMNS if column not in historical_columns]
    audit: dict[str, Any] = {
        "historical_results": {
            "path": str(root_path(historical_path)),
            "columns": historical_columns,
            "required_columns_missing": missing,
            "usable_for_prematch": not missing,
        },
        "elo_ratings": None,
        "fifa_rankings": None,
    }
    if elo_path is not None:
        audit["elo_ratings"] = _audit_snapshot(elo_path, "date", ["elo", "elo_rank"])
    if fifa_path is not None:
        audit["fifa_rankings"] = _audit_snapshot(fifa_path, "ranking_date", ["fifa_rank"])
    return audit
