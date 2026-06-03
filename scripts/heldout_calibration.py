from __future__ import annotations

import argparse
import copy
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, root_path
from src.data.load_datasets import load_fixture
from src.models.poisson_model import PoissonGoalsModel
from src.teams import normalize_team_name


REPORT_OUTPUT = "outputs/heldout_calibration_report.md"
SUMMARY_OUTPUT = "outputs/heldout_calibration_summary.csv"
IMPACT_OUTPUT = "outputs/heldout_calibration_2026_impact.csv"
SCORELINES_OUTPUT = "outputs/heldout_calibration_scoreline_distribution.csv"

LEAKAGE_STATUS = "diagnostic_not_strictly_out_of_sample"
LEAKAGE_NOTE = (
    "The current pipeline stores static 2026 team features and does not expose a pre-match historical "
    "feature builder. Held-out predictions therefore use current feature rows for covered teams only. "
    "This avoids changing production code, but it is not a strict no-leakage backtest."
)

MAJOR_TOURNAMENTS = [
    "FIFA World Cup",
    "UEFA Euro",
    "Copa América",
    "African Cup of Nations",
    "AFC Asian Cup",
    "Gold Cup",
]
QUALIFIERS = [
    "FIFA World Cup qualification",
    "UEFA Euro qualification",
    "Copa América qualification",
    "African Cup of Nations qualification",
    "AFC Asian Cup qualification",
    "Gold Cup qualification",
]
WINDOWS = {
    "2010+": 2010,
    "2014+": 2014,
    "2018+": 2018,
    "2021+": 2021,
}
SCORELINE_FAMILIES = [
    "0-0",
    "1-0/0-1",
    "1-1",
    "2-0/0-2",
    "2-1/1-2",
    "3-0/0-3",
    "3-1/1-3",
    "3-2/2-3",
    "other",
]
DISTANCE_COLUMNS = [
    "draw_pct",
    "clean_sheet_pct",
    "btts_pct",
    "score_0_0_pct",
    "score_1_0_0_1_pct",
    "score_2_0_0_2_pct",
    "score_2_1_1_2_pct",
    "score_3_1_1_3_pct",
    "score_3_2_2_3_pct",
]
SCENARIOS = [
    {"scenario": "production", "rho": None, "goal_factor": 1.0, "squad_mode": "production"},
    {"scenario": "rho_0", "rho": 0.0, "goal_factor": 1.0, "squad_mode": "production"},
    {"scenario": "rho_minus_003", "rho": -0.03, "goal_factor": 1.0, "squad_mode": "production"},
    {"scenario": "rho_minus_006_actual", "rho": -0.06, "goal_factor": 1.0, "squad_mode": "production"},
    {"scenario": "rho_minus_010", "rho": -0.10, "goal_factor": 1.0, "squad_mode": "production"},
    {"scenario": "goal_prior_x1_05", "rho": None, "goal_factor": 1.05, "squad_mode": "production"},
    {"scenario": "goal_prior_x1_10", "rho": None, "goal_factor": 1.10, "squad_mode": "production"},
    {"scenario": "goal_prior_x1_15", "rho": None, "goal_factor": 1.15, "squad_mode": "production"},
    {"scenario": "goal_prior_x1_10_and_rho_minus_003", "rho": -0.03, "goal_factor": 1.10, "squad_mode": "production"},
    {"scenario": "goal_prior_x1_10_and_rho_minus_010", "rho": -0.10, "goal_factor": 1.10, "squad_mode": "production"},
    {"scenario": "compressed_squad_quality_50pct", "rho": None, "goal_factor": 1.0, "squad_mode": "compressed_50pct"},
    {"scenario": "no_squad_quality", "rho": None, "goal_factor": 1.0, "squad_mode": "none"},
]


def classify_actual_result(home_score: int | float, away_score: int | float) -> str:
    if int(home_score) > int(away_score):
        return "home_win"
    if int(away_score) > int(home_score):
        return "away_win"
    return "draw"


def parse_scoreline(score: str) -> tuple[int, int]:
    goals_a_text, goals_b_text = str(score).split("-", maxsplit=1)
    return int(goals_a_text), int(goals_b_text)


def score_has_clean_sheet(score: str) -> bool:
    goals_a, goals_b = parse_scoreline(score)
    return goals_a == 0 or goals_b == 0


def score_is_btts(score: str) -> bool:
    goals_a, goals_b = parse_scoreline(score)
    return goals_a > 0 and goals_b > 0


def scoreline_family(score: str) -> str:
    goals_a, goals_b = parse_scoreline(score)
    low = min(goals_a, goals_b)
    high = max(goals_a, goals_b)
    if goals_a == goals_b:
        family = f"{goals_a}-{goals_b}"
    else:
        family = f"{high}-{low}/{low}-{high}"
    return family if family in SCORELINE_FAMILIES else "other"


def _modal_outcome(score: str) -> str:
    goals_a, goals_b = parse_scoreline(score)
    if goals_a > goals_b:
        return "home_win"
    if goals_b > goals_a:
        return "away_win"
    return "draw"


def _actual_probability(row: pd.Series) -> float:
    if row["actual_outcome"] == "home_win":
        return float(row["prob_home_win"])
    if row["actual_outcome"] == "away_win":
        return float(row["prob_away_win"])
    return float(row["prob_draw"])


def log_loss_wdl(predictions: pd.DataFrame, eps: float = 1e-12) -> float:
    if predictions.empty:
        return float("nan")
    probs = predictions.apply(_actual_probability, axis=1).clip(lower=eps, upper=1.0 - eps)
    return float((-probs.map(math.log)).mean())


def brier_score_wdl(predictions: pd.DataFrame) -> float:
    if predictions.empty:
        return float("nan")
    total = 0.0
    for _, row in predictions.iterrows():
        targets = {
            "home_win": 1.0 if row["actual_outcome"] == "home_win" else 0.0,
            "draw": 1.0 if row["actual_outcome"] == "draw" else 0.0,
            "away_win": 1.0 if row["actual_outcome"] == "away_win" else 0.0,
        }
        total += (float(row["prob_home_win"]) - targets["home_win"]) ** 2
        total += (float(row["prob_draw"]) - targets["draw"]) ** 2
        total += (float(row["prob_away_win"]) - targets["away_win"]) ** 2
    return float(total / len(predictions))


def distribution_distance(
    scenario_metrics: dict[str, float] | pd.Series,
    reference_metrics: dict[str, float] | pd.Series,
    pct_columns: list[str] = DISTANCE_COLUMNS,
) -> float:
    pct_distance = sum(
        abs(float(scenario_metrics.get(column, 0.0)) - float(reference_metrics.get(column, 0.0)))
        for column in pct_columns
    )
    goal_distance = abs(
        float(scenario_metrics.get("avg_goals_per_match", 0.0))
        - float(reference_metrics.get("avg_goals_per_match", 0.0))
    ) * 25.0
    return round(float(pct_distance + goal_distance), 4)


def apply_global_goal_factor(team_features: pd.DataFrame, factor: float) -> pd.DataFrame:
    scaled = team_features.copy()
    scaled["global_goals_per_team"] = (
        pd.to_numeric(scaled["global_goals_per_team"], errors="coerce") * float(factor)
    ).round(10)
    return scaled


def _compress_adjustment(value: float) -> float:
    return 1.0 + 0.5 * (float(value) - 1.0)


def _adjustment_map(squad_quality: pd.DataFrame, mode: str) -> dict[str, float]:
    values = squad_quality.set_index("team")["squad_quality_adjustment"].astype(float).to_dict()
    if mode == "production":
        return values
    if mode == "none":
        return {team: 1.0 for team in values}
    if mode == "compressed_50pct":
        return {team: _compress_adjustment(value) for team, value in values.items()}
    raise ValueError(f"Unknown squad quality mode: {mode}")


def _scenario_config(config: dict, rho: float | None) -> dict:
    scenario_config = copy.deepcopy(config)
    if rho is not None:
        scenario_config["model"]["poisson"]["rho"] = float(rho)
    return scenario_config


def _score_text(score: tuple[int, int]) -> str:
    return f"{score[0]}-{score[1]}"


def _load_historical(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(root_path(path))
    df = df.dropna(subset=["date", "home_team", "away_team", "home_score", "away_score", "tournament"]).copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df["home_team"] = df["home_team"].map(normalize_team_name)
    df["away_team"] = df["away_team"].map(normalize_team_name)
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    df["actual_scoreline"] = df.apply(lambda row: _score_text((row["home_score"], row["away_score"])), axis=1)
    df["actual_outcome"] = df.apply(lambda row: classify_actual_result(row["home_score"], row["away_score"]), axis=1)
    return df


def _heldout_sets(
    historical: pd.DataFrame,
    covered_teams: set[str],
) -> tuple[dict[tuple[str, str], pd.DataFrame], pd.DataFrame]:
    sets: dict[tuple[str, str], pd.DataFrame] = {}
    coverage_rows: list[dict[str, Any]] = []
    for window_label, start_year in WINDOWS.items():
        by_window = historical[historical["date"].dt.year >= start_year].copy()
        tournament_only = by_window[by_window["tournament"].isin(MAJOR_TOURNAMENTS)].copy()
        tournament_plus_qualifiers = by_window[by_window["tournament"].isin(MAJOR_TOURNAMENTS + QUALIFIERS)].copy()
        for dataset_type, frame in [
            ("tournament_only", tournament_only),
            ("tournament_plus_qualifiers", tournament_plus_qualifiers),
        ]:
            covered = frame[
                frame["home_team"].isin(covered_teams)
                & frame["away_team"].isin(covered_teams)
            ].copy()
            sets[(dataset_type, window_label)] = covered.reset_index(drop=True)
            coverage_rows.append(
                {
                    "dataset_type": dataset_type,
                    "window": window_label,
                    "total_matches": int(len(frame)),
                    "covered_matches": int(len(covered)),
                    "coverage_pct": round((len(covered) / len(frame) * 100.0) if len(frame) else 0.0, 2),
                }
            )
    return sets, pd.DataFrame(coverage_rows)


def _reference_metrics(matches: pd.DataFrame, dataset_type: str, window: str) -> dict[str, Any]:
    return _scoreline_metrics_from_scores(
        matches["actual_scoreline"].astype(str),
        label=f"{dataset_type}_{window}_actual",
        extra={
            "dataset_type": dataset_type,
            "window": window,
            "scenario": "actual_reference",
            "source_type": "historical_actual",
            "log_loss": float("nan"),
            "brier": float("nan"),
            "accuracy": float("nan"),
            "expected_total_goal_error": float("nan"),
            "modal_total_goals_mae": float("nan"),
        },
    )


def _scoreline_metrics_from_scores(scores: pd.Series, label: str, extra: dict[str, Any]) -> dict[str, Any]:
    scores = scores.dropna().astype(str)
    matches = int(len(scores))
    parsed = scores.map(parse_scoreline)
    goals_a = parsed.map(lambda score: score[0])
    goals_b = parsed.map(lambda score: score[1])
    total_goals = goals_a + goals_b
    score_counts = scores.map(scoreline_family).value_counts(normalize=True).to_dict()
    metrics: dict[str, Any] = {
        "label": label,
        "matches": matches,
        "avg_goals_per_match": round(float(total_goals.mean()), 4) if matches else 0.0,
        "draw_pct": round(float((goals_a == goals_b).mean() * 100.0), 2) if matches else 0.0,
        "clean_sheet_pct": round(float(scores.map(score_has_clean_sheet).mean() * 100.0), 2) if matches else 0.0,
        "btts_pct": round(float(scores.map(score_is_btts).mean() * 100.0), 2) if matches else 0.0,
    }
    for family in SCORELINE_FAMILIES:
        column = "score_" + family.replace("-", "_").replace("/", "_").replace("+", "plus") + "_pct"
        metrics[column] = round(float(score_counts.get(family, 0.0) * 100.0), 2)
    metrics.update(extra)
    return metrics


def _scoreline_distribution(
    scores: pd.Series,
    source_type: str,
    dataset_type: str,
    window: str,
    scenario: str,
) -> list[dict[str, Any]]:
    scores = scores.dropna().astype(str)
    matches = int(len(scores))
    counts = scores.map(scoreline_family).value_counts().to_dict()
    rows = []
    for family in SCORELINE_FAMILIES:
        count = int(counts.get(family, 0))
        rows.append(
            {
                "source_type": source_type,
                "dataset_type": dataset_type,
                "window": window,
                "scenario": scenario,
                "scoreline_family": family,
                "matches": matches,
                "count": count,
                "pct": round((count / matches * 100.0) if matches else 0.0, 2),
            }
        )
    return rows


def _predict_historical(
    matches: pd.DataFrame,
    model: PoissonGoalsModel,
    adjustments: dict[str, float],
    scenario: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, match in matches.iterrows():
        home = str(match["home_team"])
        away = str(match["away_team"])
        pred = model.predict_match(
            home,
            away,
            host_country=None,
            squad_adj_a=float(adjustments.get(home, 1.0)),
            squad_adj_b=float(adjustments.get(away, 1.0)),
        )
        modal = pred.most_likely_score_text
        rows.append(
            {
                "scenario": scenario,
                "date": match["date"],
                "tournament": match["tournament"],
                "home_team": home,
                "away_team": away,
                "home_score": int(match["home_score"]),
                "away_score": int(match["away_score"]),
                "actual_scoreline": match["actual_scoreline"],
                "actual_outcome": match["actual_outcome"],
                "prob_home_win": pred.prob_a_win,
                "prob_draw": pred.prob_draw,
                "prob_away_win": pred.prob_b_win,
                "expected_goals_home": pred.lambda_a,
                "expected_goals_away": pred.lambda_b,
                "expected_total_goals": pred.lambda_a + pred.lambda_b,
                "modal_scoreline": modal,
                "modal_outcome": _modal_outcome(modal),
                "modal_total_goals": sum(parse_scoreline(modal)),
                "actual_total_goals": int(match["home_score"]) + int(match["away_score"]),
            }
        )
    return pd.DataFrame(rows)


def _summarize_predictions(
    predictions: pd.DataFrame,
    reference: dict[str, Any],
    dataset_type: str,
    window: str,
    scenario: str,
) -> dict[str, Any]:
    metrics = _scoreline_metrics_from_scores(
        predictions["modal_scoreline"].astype(str),
        label=f"{dataset_type}_{window}_{scenario}",
        extra={
            "dataset_type": dataset_type,
            "window": window,
            "scenario": scenario,
            "source_type": "diagnostic_prediction",
        },
    )
    metrics["log_loss"] = round(log_loss_wdl(predictions), 6)
    metrics["brier"] = round(brier_score_wdl(predictions), 6)
    metrics["accuracy"] = round(float((predictions["modal_outcome"] == predictions["actual_outcome"]).mean() * 100.0), 2)
    metrics["expected_total_goal_error"] = round(
        float((predictions["expected_total_goals"] - predictions["actual_total_goals"]).mean()),
        4,
    )
    metrics["modal_total_goals_mae"] = round(
        float((predictions["modal_total_goals"] - predictions["actual_total_goals"]).abs().mean()),
        4,
    )
    metrics["distribution_distance"] = distribution_distance(metrics, reference)
    return metrics


def _favorite_bucket_rows(predictions: pd.DataFrame, dataset_type: str, window: str, scenario: str) -> list[dict[str, Any]]:
    if predictions.empty:
        return []
    frame = predictions.copy()
    frame["favorite_side"] = frame.apply(
        lambda row: "home" if float(row["prob_home_win"]) >= float(row["prob_away_win"]) else "away",
        axis=1,
    )
    frame["favorite_prob"] = frame.apply(
        lambda row: float(row["prob_home_win"]) if row["favorite_side"] == "home" else float(row["prob_away_win"]),
        axis=1,
    )
    frame["favorite_won"] = frame.apply(
        lambda row: row["actual_outcome"] == ("home_win" if row["favorite_side"] == "home" else "away_win"),
        axis=1,
    )
    bins = [0.0, 0.45, 0.55, 0.65, 0.75, 0.85, 1.01]
    labels = ["<=0.45", "0.45-0.55", "0.55-0.65", "0.65-0.75", "0.75-0.85", "0.85+"]
    frame["favorite_prob_bucket"] = pd.cut(frame["favorite_prob"], bins=bins, labels=labels, include_lowest=True, right=False)
    rows = []
    for bucket, group in frame.groupby("favorite_prob_bucket", observed=True):
        rows.append(
            {
                "dataset_type": dataset_type,
                "window": window,
                "scenario": scenario,
                "favorite_prob_bucket": str(bucket),
                "matches": int(len(group)),
                "avg_favorite_prob": round(float(group["favorite_prob"].mean()), 4),
                "favorite_win_rate": round(float(group["favorite_won"].mean() * 100.0), 2),
            }
        )
    return rows


def _scenario_model(config: dict, team_features: pd.DataFrame, scenario: dict[str, Any]) -> PoissonGoalsModel:
    scenario_config = _scenario_config(config, scenario["rho"])
    features = apply_global_goal_factor(team_features, float(scenario["goal_factor"]))
    return PoissonGoalsModel(features, scenario_config)


def _historical_calibration(
    config: dict,
    team_features: pd.DataFrame,
    squad_quality: pd.DataFrame,
    heldout_sets: dict[tuple[str, str], pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary_rows: list[dict[str, Any]] = []
    scoreline_rows: list[dict[str, Any]] = []
    bucket_rows: list[dict[str, Any]] = []

    for (dataset_type, window), matches in heldout_sets.items():
        if matches.empty:
            continue
        reference = _reference_metrics(matches, dataset_type, window)
        summary_rows.append(reference)
        scoreline_rows.extend(_scoreline_distribution(matches["actual_scoreline"], "historical_actual", dataset_type, window, "actual_reference"))
        for scenario in SCENARIOS:
            name = str(scenario["scenario"])
            model = _scenario_model(config, team_features, scenario)
            adjustments = _adjustment_map(squad_quality, str(scenario["squad_mode"]))
            predictions = _predict_historical(matches, model, adjustments, name)
            summary_rows.append(_summarize_predictions(predictions, reference, dataset_type, window, name))
            scoreline_rows.extend(
                _scoreline_distribution(predictions["modal_scoreline"], "diagnostic_prediction", dataset_type, window, name)
            )
            if dataset_type == "tournament_only" and window == "2018+":
                bucket_rows.extend(_favorite_bucket_rows(predictions, dataset_type, window, name))

    return pd.DataFrame(summary_rows), pd.DataFrame(scoreline_rows), pd.DataFrame(bucket_rows)


def _expected_winner(score: str, team_a: str, team_b: str) -> str:
    outcome = _modal_outcome(score)
    if outcome == "home_win":
        return team_a
    if outcome == "away_win":
        return team_b
    return "draw"


def _predict_2026(
    fixture: pd.DataFrame,
    model: PoissonGoalsModel,
    adjustments: dict[str, float],
    scenario: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, match in fixture.iterrows():
        team_a = str(match["team_a"])
        team_b = str(match["team_b"])
        pred = model.predict_match(
            team_a,
            team_b,
            match.get("host_country"),
            squad_adj_a=float(adjustments.get(team_a, 1.0)),
            squad_adj_b=float(adjustments.get(team_b, 1.0)),
        )
        modal = pred.most_likely_score_text
        rows.append(
            {
                "scenario": scenario,
                "match_id": match["match_id"],
                "group": match["group"],
                "team_a": team_a,
                "team_b": team_b,
                "score": modal,
                "expected_winner": _expected_winner(modal, team_a, team_b),
                "prob_team_a_win": pred.prob_a_win,
                "prob_draw": pred.prob_draw,
                "prob_team_b_win": pred.prob_b_win,
                "expected_goals_total": pred.lambda_a + pred.lambda_b,
            }
        )
    return pd.DataFrame(rows)


def _impact_2026(config: dict, team_features: pd.DataFrame, squad_quality: pd.DataFrame, fixture: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for scenario in SCENARIOS:
        name = str(scenario["scenario"])
        model = _scenario_model(config, team_features, scenario)
        adjustments = _adjustment_map(squad_quality, str(scenario["squad_mode"]))
        frames.append(_predict_2026(fixture, model, adjustments, name))
    all_predictions = pd.concat(frames, ignore_index=True)
    production = all_predictions[all_predictions["scenario"] == "production"].set_index("match_id")
    rows = []
    for _, row in all_predictions.iterrows():
        prod = production.loc[row["match_id"]]
        score_changed = str(row["score"]) != str(prod["score"])
        winner_changed = str(row["expected_winner"]) != str(prod["expected_winner"])
        prob_shift = abs(float(row["prob_team_a_win"]) - float(prod["prob_team_a_win"]))
        prob_shift += abs(float(row["prob_draw"]) - float(prod["prob_draw"]))
        prob_shift += abs(float(row["prob_team_b_win"]) - float(prod["prob_team_b_win"]))
        rows.append(
            {
                "scenario": row["scenario"],
                "match_id": row["match_id"],
                "group": row["group"],
                "team_a": row["team_a"],
                "team_b": row["team_b"],
                "production_score": prod["score"],
                "scenario_score": row["score"],
                "production_expected_winner": prod["expected_winner"],
                "scenario_expected_winner": row["expected_winner"],
                "score_changed": bool(score_changed),
                "winner_changed": bool(winner_changed),
                "prob_vector_l1_shift": round(float(prob_shift), 6),
                "is_argentina_match": "Argentina" in {row["team_a"], row["team_b"]},
                "scenario_clean_sheet": score_has_clean_sheet(str(row["score"])),
                "scenario_btts": score_is_btts(str(row["score"])),
                "scenario_total_goals": sum(parse_scoreline(str(row["score"]))),
            }
        )
    return pd.DataFrame(rows)


def _impact_summary(impact: pd.DataFrame) -> pd.DataFrame:
    return (
        impact.groupby("scenario", as_index=False)
        .agg(
            score_changes_2026=("score_changed", "sum"),
            winner_changes_2026=("winner_changed", "sum"),
            avg_prob_vector_l1_shift=("prob_vector_l1_shift", "mean"),
            clean_sheet_pct_2026=("scenario_clean_sheet", lambda x: round(float(x.mean() * 100.0), 2)),
            btts_pct_2026=("scenario_btts", lambda x: round(float(x.mean() * 100.0), 2)),
            avg_modal_goals_2026=("scenario_total_goals", "mean"),
        )
        .assign(avg_modal_goals_2026=lambda df: df["avg_modal_goals_2026"].round(4))
        .sort_values(["winner_changes_2026", "score_changes_2026", "avg_prob_vector_l1_shift"])
    )


def _select_candidates(summary: pd.DataFrame, impact: pd.DataFrame) -> dict[str, str]:
    primary = summary[
        (summary["source_type"] == "diagnostic_prediction")
        & (summary["dataset_type"] == "tournament_only")
        & (summary["window"] == "2018+")
    ].copy()
    if primary.empty:
        return {
            "best_predictive_candidate": "n/a",
            "best_distribution_candidate": "n/a",
            "safest_candidate": "n/a",
        }
    primary["predictive_rank"] = primary["log_loss"].rank(method="min") + primary["brier"].rank(method="min")
    best_predictive = str(primary.sort_values(["predictive_rank", "log_loss", "brier"]).iloc[0]["scenario"])
    best_distribution = str(primary.sort_values(["distribution_distance", "log_loss", "brier"]).iloc[0]["scenario"])

    impact_summary = _impact_summary(impact)
    production_distance = float(primary[primary["scenario"] == "production"]["distribution_distance"].iloc[0])
    candidates = primary[primary["distribution_distance"] < production_distance][["scenario", "distribution_distance"]].merge(
        impact_summary,
        on="scenario",
        how="left",
    )
    if candidates.empty:
        safest = "n/a"
    else:
        safest = str(
            candidates.sort_values(
                ["winner_changes_2026", "score_changes_2026", "distribution_distance", "avg_prob_vector_l1_shift"]
            ).iloc[0]["scenario"]
        )
    return {
        "best_predictive_candidate": best_predictive,
        "best_distribution_candidate": best_distribution,
        "safest_candidate": safest,
    }


def _markdown_table(df: pd.DataFrame, columns: list[str] | None = None, limit: int | None = None) -> str:
    if df.empty:
        return "_No data._"
    view = df[columns].copy() if columns else df.copy()
    if limit is not None:
        view = view.head(limit)
    header = "| " + " | ".join(view.columns) + " |"
    divider = "| " + " | ".join(["---"] * len(view.columns)) + " |"
    rows = ["| " + " | ".join(str(row[column]) for column in view.columns) + " |" for _, row in view.iterrows()]
    return "\n".join([header, divider, *rows])


def _write_report(
    summary: pd.DataFrame,
    scorelines: pd.DataFrame,
    impact: pd.DataFrame,
    buckets: pd.DataFrame,
    candidates: dict[str, str],
    output_path: str,
) -> None:
    primary = summary[
        (summary["source_type"] == "diagnostic_prediction")
        & (summary["dataset_type"] == "tournament_only")
        & (summary["window"] == "2018+")
    ].copy()
    actual = summary[
        (summary["source_type"] == "historical_actual")
        & (summary["dataset_type"] == "tournament_only")
        & (summary["window"] == "2018+")
    ].iloc[0]
    production = primary[primary["scenario"] == "production"].iloc[0]
    impact_summary = _impact_summary(impact)
    coverage = summary[
        ["dataset_type", "window", "total_matches", "covered_matches", "coverage_pct"]
    ].drop_duplicates().sort_values(["dataset_type", "window"])
    argentina = impact[impact["is_argentina_match"].astype(bool)].sort_values(["scenario", "match_id"])
    top_affected = impact[impact["scenario"] != "production"].nlargest(10, "prob_vector_l1_shift")
    best_predictive = candidates["best_predictive_candidate"]
    best_distribution = candidates["best_distribution_candidate"]
    safest = candidates["safest_candidate"]
    safest_impact = impact_summary[impact_summary["scenario"] == safest] if safest != "n/a" else pd.DataFrame()

    final_recommendation = (
        "No se recomienda cambiar producción todavía. The available held-out run is diagnostic, not strictly out-of-sample, "
        "because current feature tables include future information relative to historical matches."
    )

    scenario_columns = [
        "scenario",
        "matches",
        "log_loss",
        "brier",
        "accuracy",
        "avg_goals_per_match",
        "draw_pct",
        "clean_sheet_pct",
        "btts_pct",
        "expected_total_goal_error",
        "modal_total_goals_mae",
        "distribution_distance",
    ]
    impact_columns = [
        "scenario",
        "score_changes_2026",
        "winner_changes_2026",
        "avg_prob_vector_l1_shift",
        "clean_sheet_pct_2026",
        "btts_pct_2026",
        "avg_modal_goals_2026",
    ]

    report = "\n\n".join(
        [
            "# Held-out Calibration Report",
            "## Executive Summary\n"
            + "\n".join(
                [
                    f"- Leakage status: `{LEAKAGE_STATUS}`.",
                    "- Primary held-out set: tournament_only / 2018+ with "
                    f"{int(actual['covered_matches'])}/{int(actual['total_matches'])} covered matches "
                    f"({actual['coverage_pct']}%).",
                    f"- Historical actual clean sheet rate: {actual['clean_sheet_pct']}%; production modal: {production['clean_sheet_pct']}%.",
                    f"- Historical actual BTTS rate: {actual['btts_pct']}%; production modal: {production['btts_pct']}%.",
                    f"- Best predictive candidate: `{best_predictive}`.",
                    f"- Best distribution candidate: `{best_distribution}`.",
                    f"- Safest candidate by distribution gain and 2026 impact: `{safest}`.",
                    f"- Final recommendation: {final_recommendation}",
                ]
            ),
            f"## Leakage / Out-of-sample Status\n{LEAKAGE_NOTE}",
            "## Dataset Coverage\n"
            + _markdown_table(
                coverage,
                ["dataset_type", "window", "total_matches", "covered_matches", "coverage_pct"],
            ),
            "## Primary Window Metrics: tournament_only / 2018+\n"
            + _markdown_table(primary.sort_values(["log_loss", "brier"]), scenario_columns),
            "## Metrics by Window and Dataset\n"
            + _markdown_table(
                summary[summary["source_type"] == "diagnostic_prediction"].sort_values(
                    ["dataset_type", "window", "log_loss", "brier"]
                ),
                ["dataset_type", "window", *scenario_columns],
            ),
            "## Favorite Probability Calibration Buckets\n"
            + _markdown_table(
                buckets[
                    (buckets["dataset_type"] == "tournament_only")
                    & (buckets["window"] == "2018+")
                    & (buckets["scenario"].isin(["production", best_predictive, best_distribution, safest]))
                ].drop_duplicates(),
                [
                    "scenario",
                    "favorite_prob_bucket",
                    "matches",
                    "avg_favorite_prob",
                    "favorite_win_rate",
                ],
            ),
            "## 2026 Impact Summary\n" + _markdown_table(impact_summary, impact_columns),
            "## Top 10 Most Affected 2026 Matches\n"
            + _markdown_table(
                top_affected,
                [
                    "scenario",
                    "match_id",
                    "team_a",
                    "team_b",
                    "production_score",
                    "scenario_score",
                    "production_expected_winner",
                    "scenario_expected_winner",
                    "prob_vector_l1_shift",
                ],
            ),
            "## Argentina Matches by Scenario\n"
            + _markdown_table(
                argentina,
                [
                    "scenario",
                    "match_id",
                    "team_a",
                    "team_b",
                    "production_score",
                    "scenario_score",
                    "production_expected_winner",
                    "scenario_expected_winner",
                ],
            ),
            "## Scoreline Distribution\n"
            + _markdown_table(
                scorelines[
                    (
                        (scorelines["source_type"] == "historical_actual")
                        & (scorelines["dataset_type"] == "tournament_only")
                        & (scorelines["window"] == "2018+")
                    )
                    | (
                        (scorelines["source_type"] == "diagnostic_prediction")
                        & (scorelines["dataset_type"] == "tournament_only")
                        & (scorelines["window"] == "2018+")
                        & (scorelines["scenario"].isin(["production", best_predictive, best_distribution, safest]))
                    )
                ].drop_duplicates(),
                ["source_type", "scenario", "scoreline_family", "matches", "count", "pct"],
            ),
            "## Candidate Selection\n"
            + "\n".join(
                [
                    f"- best_predictive_candidate: `{best_predictive}`.",
                    f"- best_distribution_candidate: `{best_distribution}`.",
                    f"- safest_candidate: `{safest}`.",
                    "- The final recommendation remains to avoid production changes until feature generation can be rebuilt as a strict historical backtest.",
                ]
            ),
            "## Safest Candidate 2026 Impact\n" + (_markdown_table(safest_impact, impact_columns) if not safest_impact.empty else "_No candidate._"),
            "## Next Steps\n"
            + "\n".join(
                [
                    "- Build a true pre-match feature generator keyed by prediction date.",
                    "- Re-run this held-out calibration with no future results in team-strength features.",
                    "- Compare parameter candidates on World Cup-only and major-tournament references separately.",
                    "- Only then decide whether to adjust rho, goal scale, or score recommendation policy.",
                ]
            ),
        ]
    )
    destination = root_path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(report + "\n", encoding="utf-8")


def run_calibration(config_path: str = "config.yaml") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    config = load_config(config_path)
    paths = config["paths"]
    team_features = pd.read_csv(root_path(paths["team_features"]))
    squad_quality = pd.read_csv(root_path(paths.get("squad_quality", "data/processed/squad_quality.csv")))
    historical = _load_historical(paths["historical_results"])
    fixture = load_fixture(paths["fixture"])
    covered_teams = set(team_features["team"].astype(str))
    heldout_sets, coverage = _heldout_sets(historical, covered_teams)
    summary, scorelines, buckets = _historical_calibration(config, team_features, squad_quality, heldout_sets)
    summary = summary.merge(coverage, on=["dataset_type", "window"], how="left")
    impact = _impact_2026(config, team_features, squad_quality, fixture)
    candidates = _select_candidates(summary, impact)

    summary["leakage_status"] = LEAKAGE_STATUS
    summary.to_csv(root_path(SUMMARY_OUTPUT), index=False, encoding="utf-8")
    impact.to_csv(root_path(IMPACT_OUTPUT), index=False, encoding="utf-8")
    scorelines.to_csv(root_path(SCORELINES_OUTPUT), index=False, encoding="utf-8")
    _write_report(summary, scorelines, impact, buckets, candidates, REPORT_OUTPUT)
    return summary, impact, scorelines


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run diagnostic held-out calibration without modifying production config.")
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary, impact, scorelines = run_calibration(args.config)
    primary = summary[
        (summary["source_type"] == "diagnostic_prediction")
        & (summary["dataset_type"] == "tournament_only")
        & (summary["window"] == "2018+")
    ].copy()
    candidates = _select_candidates(summary, impact)
    print("Held-out calibration generated.")
    print(f"Leakage status: {LEAKAGE_STATUS}")
    print(f"Primary covered matches: {int(primary['matches'].max()) if not primary.empty else 0}")
    print(f"Best predictive candidate: {candidates['best_predictive_candidate']}")
    print(f"Best distribution candidate: {candidates['best_distribution_candidate']}")
    print(f"Safest candidate: {candidates['safest_candidate']}")
    print(f"Summary rows: {len(summary)}")
    print(f"2026 impact rows: {len(impact)}")
    print(f"Scoreline distribution rows: {len(scorelines)}")
    print(f"CSV: {root_path(SUMMARY_OUTPUT)}")
    print(f"CSV: {root_path(IMPACT_OUTPUT)}")
    print(f"CSV: {root_path(SCORELINES_OUTPUT)}")
    print(f"Markdown: {root_path(REPORT_OUTPUT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
