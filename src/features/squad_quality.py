from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.config import ensure_parent, root_path
from src.teams import tournament_teams


SQUAD_QUALITY_COLUMNS = [
    "team",
    "avg_age",
    "squad_value_eur",
    "squad_value_score",
    "age_score",
    "injury_penalty",
    "squad_quality_adjustment",
    "key_absences",
    "adjustment_mode",
]

INJURY_IMPACT_COLUMNS = [
    "team",
    "n_confirmed_out",
    "n_doubtful",
    "injury_impact_score",
    "key_absences",
]

DEFAULT_LOG_PATH = "outputs/scraping_log.txt"
POSITION_IMPACT = {
    "goalkeeper": 0.08,
    "defender": 0.05,
    "midfielder": 0.04,
    "forward": 0.06,
    "substitute/unknown": 0.01,
}


def _configured_teams(config: dict | None) -> list[str]:
    teams = []
    if config:
        teams = list(config.get("teams") or [])
    return sorted(dict.fromkeys([str(team) for team in teams] or tournament_teams()))


def _log(config: dict | None, message: str) -> None:
    paths = (config or {}).get("paths", {})
    log_path = root_path(paths.get("scraping_log", DEFAULT_LOG_PATH))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(f"{message}\n")


def normalize_to_range(series: pd.Series, min_adj: float, max_adj: float) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    min_value = float(values.min()) if not values.empty else 0.0
    max_value = float(values.max()) if not values.empty else 0.0
    if not np.isfinite(min_value) or not np.isfinite(max_value) or max_value <= min_value:
        return pd.Series([1.0] * len(values), index=values.index, dtype=float)
    normalized = (values - min_value) / (max_value - min_value)
    return min_adj + normalized * (max_adj - min_adj)


def _read_csv_or_empty(path: str | Path, columns: list[str], config: dict | None, label: str) -> pd.DataFrame:
    resolved = root_path(path)
    if not resolved.exists():
        _log(config, f"{label}: missing file at {resolved}; using fallbacks.")
        return pd.DataFrame(columns=columns)
    try:
        df = pd.read_csv(resolved)
    except Exception as exc:  # pragma: no cover - defensive fallback
        _log(config, f"{label}: failed to read {resolved}: {exc}; using fallbacks.")
        return pd.DataFrame(columns=columns)
    missing = [column for column in columns if column not in df.columns]
    if missing:
        _log(config, f"{label}: missing columns {missing} in {resolved}; using fallbacks.")
        return pd.DataFrame(columns=columns)
    return df


def _injury_report_path(config: dict | None) -> Path:
    paths = (config or {}).get("paths", {})
    return root_path(paths.get("injury_report", "data/raw/injury_report.csv"))


def has_real_injury_report(config: dict | None) -> bool:
    expected_columns = [
        "team",
        "player_name",
        "position",
        "injury_type",
        "status",
        "source_url",
        "scrape_date",
    ]
    path = _injury_report_path(config)
    if not path.exists():
        return False
    try:
        report = pd.read_csv(path)
    except Exception as exc:  # pragma: no cover - defensive fallback
        _log(config, f"injury_report: failed to inspect {path}: {exc}; treating as no real injuries.")
        return False
    if report.empty:
        return False
    if any(column not in report.columns for column in expected_columns):
        return False
    status_has_data = report["status"].fillna("").astype(str).str.strip().ne("").any()
    player_has_data = report["player_name"].fillna("").astype(str).str.strip().ne("").any()
    return bool(status_has_data or player_has_data)


def _position_key(position: object) -> str:
    value = str(position or "").strip().lower()
    if value in {"goalkeeper", "gk", "keeper", "portero", "arquero"}:
        return "goalkeeper"
    if value in {"defender", "df", "def", "defensa"}:
        return "defender"
    if value in {"midfielder", "mf", "mid", "mediocampista", "centrocampista"}:
        return "midfielder"
    if value in {"forward", "fw", "delantero", "striker", "attacker", "atacante"}:
        return "forward"
    return "substitute/unknown"


def _status_key(status: object) -> str | None:
    value = str(status or "").strip().lower()
    if any(token in value for token in ["doubtful", "doubt", "questionable", "duda"]):
        return "doubtful"
    if any(token in value for token in ["confirmed_out", "out", "ruled out", "unavailable", "baja"]):
        return "out"
    return None


def build_injury_impact(
    injury_report_path: str | Path,
    output_path: str | Path,
    teams: Iterable[str] | None = None,
    config: dict | None = None,
) -> pd.DataFrame:
    report_columns = [
        "team",
        "player_name",
        "position",
        "injury_type",
        "status",
        "source_url",
        "scrape_date",
    ]
    report = _read_csv_or_empty(injury_report_path, report_columns, config, "injury_report")
    team_names = sorted(dict.fromkeys([str(team) for team in (teams or [])] + report.get("team", pd.Series(dtype=str)).dropna().astype(str).tolist()))
    if not team_names:
        team_names = _configured_teams(config)

    rows: list[dict[str, object]] = []
    for team in team_names:
        team_report = report[report["team"].astype(str) == team] if not report.empty else report
        confirmed_out = 0
        doubtful = 0
        impact = 0.0
        absences: list[str] = []

        for _, row in team_report.iterrows():
            status = _status_key(row.get("status"))
            if status is None:
                continue
            position = _position_key(row.get("position"))
            player_impact = POSITION_IMPACT[position]
            if status == "doubtful":
                doubtful += 1
                player_impact *= 0.5
            else:
                confirmed_out += 1
            impact += player_impact
            player_name = str(row.get("player_name") or "").strip()
            if player_name:
                absences.append(player_name)

        rows.append(
            {
                "team": team,
                "n_confirmed_out": confirmed_out,
                "n_doubtful": doubtful,
                "injury_impact_score": float(min(impact, 0.25)),
                "key_absences": "; ".join(absences),
            }
        )

    result = pd.DataFrame(rows, columns=INJURY_IMPACT_COLUMNS)
    result.to_csv(ensure_parent(output_path), index=False, encoding="utf-8")
    return result


def _load_squad_features(path: str | Path, config: dict | None) -> pd.DataFrame:
    columns = [
        "team",
        "avg_age",
        "avg_height_cm",
        "squad_size",
        "n_goalkeepers",
        "n_defenders",
        "n_midfielders",
        "n_forwards",
        "coach_name",
    ]
    df = _read_csv_or_empty(path, columns, config, "squad_features")
    teams = _configured_teams(config)

    if df.empty:
        return pd.DataFrame({"team": teams, "avg_age": 27.0})

    df = df.copy()
    df["team"] = df["team"].astype(str)
    df["avg_age"] = pd.to_numeric(df["avg_age"], errors="coerce").fillna(27.0)
    present = set(df["team"])
    missing = [team for team in teams if team not in present]
    if missing:
        _log(config, f"squad_features: missing teams {missing}; using neutral age fallback.")
        df = pd.concat([df, pd.DataFrame({"team": missing, "avg_age": 27.0})], ignore_index=True)
    return df[["team", "avg_age"]].drop_duplicates("team", keep="first")


def _load_transfermarkt_scores(
    path: str | Path,
    teams: list[str],
    config: dict | None,
) -> tuple[pd.DataFrame, bool]:
    columns = [
        "team",
        "total_squad_value_eur",
        "top_player_value_eur",
        "top_player_name",
        "scrape_date",
    ]
    values = _read_csv_or_empty(path, columns, config, "transfermarkt_values")
    output = pd.DataFrame({"team": teams})
    if values.empty:
        output["squad_value_eur"] = np.nan
        output["squad_value_score"] = 0.5
        return output, False

    values = values.copy()
    values["team"] = values["team"].astype(str)
    values["squad_value_eur"] = pd.to_numeric(values["total_squad_value_eur"], errors="coerce")
    merged = output.merge(values[["team", "squad_value_eur"]], on="team", how="left")

    valid = merged["squad_value_eur"].gt(0)
    missing = merged.loc[~valid, "team"].tolist()
    if missing:
        _log(config, f"transfermarkt_values: missing or invalid teams {missing}; using squad_value_score=0.5.")

    merged["squad_value_score"] = 0.5
    if valid.any():
        log_values = np.log1p(merged.loc[valid, "squad_value_eur"].astype(float))
        min_log = float(log_values.min())
        max_log = float(log_values.max())
        if max_log > min_log:
            merged.loc[valid, "squad_value_score"] = (log_values - min_log) / (max_log - min_log)
        else:
            merged.loc[valid, "squad_value_score"] = 0.5
    return merged, bool(valid.any())


def _load_injury_impact(path: str | Path, teams: list[str], config: dict | None) -> pd.DataFrame:
    injuries = _read_csv_or_empty(path, INJURY_IMPACT_COLUMNS, config, "injury_impact")
    output = pd.DataFrame({"team": teams})
    if injuries.empty:
        output["injury_impact_score"] = 0.0
        output["key_absences"] = ""
        return output

    injuries = injuries.copy()
    injuries["team"] = injuries["team"].astype(str)
    injuries["injury_impact_score"] = pd.to_numeric(injuries["injury_impact_score"], errors="coerce").fillna(0.0)
    injuries["key_absences"] = injuries["key_absences"].fillna("").astype(str)
    merged = output.merge(injuries[["team", "injury_impact_score", "key_absences"]], on="team", how="left")
    missing = merged["injury_impact_score"].isna()
    if missing.any():
        _log(config, f"injury_impact: missing teams {merged.loc[missing, 'team'].tolist()}; using injury_impact_score=0.0.")
    merged["injury_impact_score"] = merged["injury_impact_score"].fillna(0.0)
    merged["key_absences"] = merged["key_absences"].fillna("")
    return merged


def build_squad_quality_adjustments(
    squad_features_path,
    transfermarkt_path,
    injury_impact_path,
    output_path,
    config,
) -> pd.DataFrame:
    squad_features = _load_squad_features(squad_features_path, config)
    teams = sorted(squad_features["team"].astype(str).unique().tolist())
    values, has_market_values = _load_transfermarkt_scores(transfermarkt_path, teams, config)
    has_real_injuries = has_real_injury_report(config)
    if has_real_injuries:
        injuries = _load_injury_impact(injury_impact_path, teams, config)
    else:
        injuries = pd.DataFrame(
            {
                "team": teams,
                "injury_impact_score": 0.0,
                "key_absences": "",
            }
        )

    result = squad_features.merge(values, on="team", how="left").merge(injuries, on="team", how="left")
    result["avg_age"] = pd.to_numeric(result["avg_age"], errors="coerce").fillna(27.0)
    result["squad_value_score"] = pd.to_numeric(result["squad_value_score"], errors="coerce").fillna(0.5)
    result["injury_impact_score"] = pd.to_numeric(result["injury_impact_score"], errors="coerce").fillna(0.0)
    result["key_absences"] = result["key_absences"].fillna("")

    result["age_score"] = 1.0 - (result["avg_age"] - 27.0).abs() / 12.0
    result["age_score"] = result["age_score"].clip(lower=0.85, upper=1.0)
    result["injury_penalty"] = (1.0 - result["injury_impact_score"]).clip(lower=0.75)

    if not has_real_injuries:
        result["injury_impact_score"] = 0.0
        result["injury_penalty"] = 1.0
        result["key_absences"] = ""

    if not has_market_values and not has_real_injuries:
        mode = "no_external_data_adjustment_1_0"
        result["raw_score"] = 1.0
        result["squad_quality_adjustment"] = 1.0
    elif has_market_values and not has_real_injuries:
        mode = "market_only_adjustment_0_94_1_06"
        result["raw_score"] = 0.85 * result["squad_value_score"] + 0.15 * result["age_score"]
        result["squad_quality_adjustment"] = normalize_to_range(result["raw_score"], 0.94, 1.06)
    elif has_market_values and has_real_injuries:
        mode = "market_and_injuries_adjustment_0_88_1_12"
        result["raw_score"] = (
            0.60 * result["squad_value_score"]
            + 0.15 * result["age_score"]
            + 0.25 * result["injury_penalty"]
        )
        result["squad_quality_adjustment"] = normalize_to_range(result["raw_score"], 0.88, 1.12)
    else:
        mode = "injuries_only_adjustment_0_94_1_00"
        result["raw_score"] = result["injury_penalty"]
        result["squad_quality_adjustment"] = normalize_to_range(result["raw_score"], 0.94, 1.00)

    result["adjustment_mode"] = mode
    result["squad_quality_adjustment"] = result["squad_quality_adjustment"].clip(lower=0.88, upper=1.12)
    _log(config, f"squad_quality: mode={mode}.")
    result = result[SQUAD_QUALITY_COLUMNS].sort_values("team").reset_index(drop=True)
    result.to_csv(ensure_parent(output_path), index=False, encoding="utf-8")
    return result


def adjustment_map(squad_quality: pd.DataFrame) -> dict[str, float]:
    if squad_quality.empty or "team" not in squad_quality or "squad_quality_adjustment" not in squad_quality:
        return {}
    return (
        squad_quality.set_index("team")["squad_quality_adjustment"]
        .astype(float)
        .clip(lower=0.88, upper=1.12)
        .to_dict()
    )
