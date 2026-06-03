from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.export_adjusted_group_results import choose_recommended_score
from src.config import load_config, root_path
from src.data.load_datasets import load_fixture
from src.models.poisson_model import PoissonGoalsModel


REPORT_OUTPUT = "outputs/historical_calibration_report.md"
SUMMARY_OUTPUT = "outputs/historical_calibration_summary.csv"
SCORELINES_OUTPUT = "outputs/historical_calibration_scorelines.csv"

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

TOURNAMENT_GROUPS = {
    "FIFA World Cup": ["FIFA World Cup"],
    "UEFA Euro": ["UEFA Euro"],
    "Copa America": ["Copa América", "Copa America"],
    "Africa Cup of Nations": ["African Cup of Nations", "Africa Cup of Nations"],
    "AFC Asian Cup": ["AFC Asian Cup"],
    "Gold Cup": ["Gold Cup"],
    "Major tournaments": [
        "FIFA World Cup",
        "UEFA Euro",
        "Copa América",
        "Copa America",
        "African Cup of Nations",
        "Africa Cup of Nations",
        "AFC Asian Cup",
        "Gold Cup",
    ],
    "FIFA World Cup qualification": ["FIFA World Cup qualification"],
}


def parse_scoreline(score: str) -> tuple[int, int]:
    goals_a_text, goals_b_text = str(score).split("-", maxsplit=1)
    return int(goals_a_text), int(goals_b_text)


def scoreline_text(goals_a: int, goals_b: int) -> str:
    return f"{int(goals_a)}-{int(goals_b)}"


def score_has_clean_sheet(score: str) -> bool:
    goals_a, goals_b = parse_scoreline(score)
    return goals_a == 0 or goals_b == 0


def score_is_btts(score: str) -> bool:
    goals_a, goals_b = parse_scoreline(score)
    return goals_a > 0 and goals_b > 0


def total_goals_bucket(score: str) -> str:
    goals_a, goals_b = parse_scoreline(score)
    total = goals_a + goals_b
    if total >= 4:
        return "4+"
    return str(total)


def scoreline_family(score: str) -> str:
    goals_a, goals_b = parse_scoreline(score)
    low = min(goals_a, goals_b)
    high = max(goals_a, goals_b)
    if goals_a == goals_b:
        family = f"{goals_a}-{goals_b}"
    else:
        family = f"{high}-{low}/{low}-{high}"
    return family if family in SCORELINE_FAMILIES else "other"


def classify_score(score: str) -> str:
    goals_a, goals_b = parse_scoreline(score)
    if goals_a > goals_b:
        return "team_a_win"
    if goals_b > goals_a:
        return "team_b_win"
    return "draw"


def _round_pct(value: float) -> float:
    return round(float(value) * 100.0, 2)


def calculate_scoreline_metrics(matches: pd.DataFrame, score_column: str, label: str) -> dict[str, Any]:
    scores = matches[score_column].dropna().astype(str)
    n_matches = int(len(scores))
    base: dict[str, Any] = {"label": label, "matches": n_matches}
    if n_matches == 0:
        base.update(
            {
                "avg_goals_per_match": 0.0,
                "draw_pct": 0.0,
                "clean_sheet_pct": 0.0,
                "btts_pct": 0.0,
            }
        )
        return base

    parsed = scores.map(parse_scoreline)
    goals_a = parsed.map(lambda score: score[0])
    goals_b = parsed.map(lambda score: score[1])
    total_goals = goals_a + goals_b
    draws = goals_a == goals_b
    margins = (goals_a - goals_b).abs()
    buckets = scores.map(total_goals_bucket).value_counts(normalize=True).to_dict()
    families = scores.map(scoreline_family).value_counts(normalize=True).to_dict()

    metrics = {
        **base,
        "avg_goals_per_match": round(float(total_goals.mean()), 4),
        "draw_pct": _round_pct(draws.mean()),
        "clean_sheet_pct": _round_pct(scores.map(score_has_clean_sheet).mean()),
        "btts_pct": _round_pct(scores.map(score_is_btts).mean()),
        "total_0_goals_pct": _round_pct(buckets.get("0", 0.0)),
        "total_1_goal_pct": _round_pct(buckets.get("1", 0.0)),
        "total_2_goals_pct": _round_pct(buckets.get("2", 0.0)),
        "total_3_goals_pct": _round_pct(buckets.get("3", 0.0)),
        "total_4plus_goals_pct": _round_pct(buckets.get("4+", 0.0)),
        "win_margin_1_pct": _round_pct((margins == 1).mean()),
        "win_margin_2_pct": _round_pct((margins == 2).mean()),
        "win_margin_3plus_pct": _round_pct((margins >= 3).mean()),
    }
    for family in SCORELINE_FAMILIES:
        column = "score_" + family.replace("-", "_").replace("/", "_").replace("+", "plus") + "_pct"
        metrics[column] = _round_pct(families.get(family, 0.0))
    return metrics


def _scoreline_distribution(
    matches: pd.DataFrame,
    score_column: str,
    source_type: str,
    tournament_group: str,
    window: str,
    scenario: str,
) -> list[dict[str, Any]]:
    scores = matches[score_column].dropna().astype(str)
    n_matches = int(len(scores))
    counts = scores.map(scoreline_family).value_counts().to_dict()
    rows = []
    for family in SCORELINE_FAMILIES:
        count = int(counts.get(family, 0))
        rows.append(
            {
                "source_type": source_type,
                "tournament_group": tournament_group,
                "window": window,
                "scenario": scenario,
                "scoreline_family": family,
                "matches": n_matches,
                "count": count,
                "pct": round((count / n_matches * 100.0) if n_matches else 0.0, 2),
            }
        )
    return rows


def _window_start_dates(max_completed_date: pd.Timestamp) -> dict[str, pd.Timestamp]:
    return {
        "since_2002": pd.Timestamp("2002-01-01"),
        "since_2010": pd.Timestamp("2010-01-01"),
        "since_2018": pd.Timestamp("2018-01-01"),
        "last_5_years": max_completed_date - pd.DateOffset(years=5),
    }


def _load_historical_matches(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(root_path(path))
    df = df.dropna(subset=["date", "home_score", "away_score", "tournament"]).copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    df["score"] = df.apply(lambda row: scoreline_text(row["home_score"], row["away_score"]), axis=1)
    return df


def _historical_summary(historical: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    max_completed_date = historical["date"].max()
    windows = _window_start_dates(max_completed_date)
    summary_rows: list[dict[str, Any]] = []
    scoreline_rows: list[dict[str, Any]] = []

    for group_name, tournaments in TOURNAMENT_GROUPS.items():
        group_matches = historical[historical["tournament"].isin(tournaments)].copy()
        for window_name, start_date in windows.items():
            window_matches = group_matches[group_matches["date"] >= start_date].copy()
            if window_matches.empty:
                continue
            metrics = calculate_scoreline_metrics(window_matches, "score", f"{group_name}_{window_name}")
            metrics.update(
                {
                    "source_type": "historical",
                    "tournament_group": group_name,
                    "window": window_name,
                    "scenario": "",
                    "avg_model_prob_draw": float("nan"),
                    "reference_distance": float("nan"),
                }
            )
            summary_rows.append(metrics)
            scoreline_rows.extend(
                _scoreline_distribution(window_matches, "score", "historical", group_name, window_name, "")
            )

    return pd.DataFrame(summary_rows), pd.DataFrame(scoreline_rows)


def _expected_winner(score: str, team_a: str, team_b: str) -> str:
    outcome = classify_score(score)
    if outcome == "team_a_win":
        return team_a
    if outcome == "team_b_win":
        return team_b
    return "draw"


def _prediction_scores(
    scenario: str,
    fixture: pd.DataFrame,
    team_features: pd.DataFrame,
    config: dict,
    adjustments: dict[str, float],
    score_choice: str = "modal",
    recommendation_threshold: float = 0.015,
    global_goal_factor: float = 1.0,
) -> pd.DataFrame:
    features = team_features.copy()
    features["global_goals_per_team"] = pd.to_numeric(features["global_goals_per_team"], errors="coerce") * float(
        global_goal_factor
    )
    model = PoissonGoalsModel(features, config)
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
        winner = _expected_winner(modal, team_a, team_b)
        recommended, recommended_reason = choose_recommended_score(
            pred.scoreline_probs,
            modal,
            winner,
            team_a,
            team_b,
            pred.lambda_a,
            pred.lambda_b,
            threshold=recommendation_threshold,
        )
        selected = recommended if score_choice == "recommended" else modal
        rows.append(
            {
                "scenario": scenario,
                "match_id": match["match_id"],
                "group": match["group"],
                "team_a": team_a,
                "team_b": team_b,
                "score": selected,
                "most_likely_score": modal,
                "recommended_score": recommended,
                "recommended_score_reason": recommended_reason,
                "prob_draw": pred.prob_draw,
                "lambda_total": pred.lambda_a + pred.lambda_b,
            }
        )
    return pd.DataFrame(rows)


def _model_scenarios(config_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    config = load_config(config_path)
    paths = config["paths"]
    fixture = load_fixture(paths["fixture"])
    team_features = pd.read_csv(root_path(paths["team_features"]))
    squad_quality = pd.read_csv(root_path(paths.get("squad_quality", "data/processed/squad_quality.csv")))
    adjustments = squad_quality.set_index("team")["squad_quality_adjustment"].astype(float).to_dict()

    configs = {
        "production_most_likely": copy.deepcopy(config),
        "rho_0": copy.deepcopy(config),
        "rho_-0_10": copy.deepcopy(config),
        "rho_-0_03": copy.deepcopy(config),
        "global_goal_prior_x1_05": copy.deepcopy(config),
        "global_goal_prior_x1_10": copy.deepcopy(config),
        "recommended_current": copy.deepcopy(config),
        "recommended_aggressive_threshold_0_025": copy.deepcopy(config),
        "recommended_conservative_threshold_0_005": copy.deepcopy(config),
    }
    configs["rho_0"]["model"]["poisson"]["rho"] = 0.0
    configs["rho_-0_10"]["model"]["poisson"]["rho"] = -0.10
    configs["rho_-0_03"]["model"]["poisson"]["rho"] = -0.03

    scenario_specs = [
        ("production_most_likely", configs["production_most_likely"], "modal", 0.015, 1.0),
        ("rho_0", configs["rho_0"], "modal", 0.015, 1.0),
        ("rho_-0_10", configs["rho_-0_10"], "modal", 0.015, 1.0),
        ("rho_-0_03", configs["rho_-0_03"], "modal", 0.015, 1.0),
        ("global_goal_prior_x1_05", configs["global_goal_prior_x1_05"], "modal", 0.015, 1.05),
        ("global_goal_prior_x1_10", configs["global_goal_prior_x1_10"], "modal", 0.015, 1.10),
        ("recommended_current", configs["recommended_current"], "recommended", 0.015, 1.0),
        ("recommended_aggressive_threshold_0_025", configs["recommended_aggressive_threshold_0_025"], "recommended", 0.025, 1.0),
        ("recommended_conservative_threshold_0_005", configs["recommended_conservative_threshold_0_005"], "recommended", 0.005, 1.0),
    ]

    frames = [
        _prediction_scores(
            scenario=name,
            fixture=fixture,
            team_features=team_features,
            config=scenario_config,
            adjustments=adjustments,
            score_choice=score_choice,
            recommendation_threshold=threshold,
            global_goal_factor=global_factor,
        )
        for name, scenario_config, score_choice, threshold, global_factor in scenario_specs
    ]
    predictions = pd.concat(frames, ignore_index=True)

    summary_rows = []
    scoreline_rows = []
    for scenario, frame in predictions.groupby("scenario", sort=False):
        metrics = calculate_scoreline_metrics(frame, "score", scenario)
        metrics.update(
            {
                "source_type": "model",
                "tournament_group": "current_2026_fixture",
                "window": "current",
                "scenario": scenario,
                "avg_model_prob_draw": round(float(frame["prob_draw"].mean()), 4),
                "reference_distance": float("nan"),
            }
        )
        summary_rows.append(metrics)
        scoreline_rows.extend(_scoreline_distribution(frame, "score", "model", "current_2026_fixture", "current", scenario))

    return pd.DataFrame(summary_rows), pd.DataFrame(scoreline_rows)


def _reference_row(summary: pd.DataFrame) -> pd.Series:
    preferred = summary[
        (summary["source_type"] == "historical")
        & (summary["tournament_group"] == "Major tournaments")
        & (summary["window"] == "since_2018")
    ]
    if not preferred.empty:
        return preferred.iloc[0]
    historical = summary[summary["source_type"] == "historical"]
    return historical.iloc[0]


def _distance_to_reference(row: pd.Series, reference: pd.Series) -> float:
    pct_columns = [
        "draw_pct",
        "clean_sheet_pct",
        "btts_pct",
        "total_0_goals_pct",
        "total_1_goal_pct",
        "total_2_goals_pct",
        "total_3_goals_pct",
        "total_4plus_goals_pct",
        "score_0_0_pct",
        "score_1_0_0_1_pct",
        "score_1_1_pct",
        "score_2_0_0_2_pct",
        "score_2_1_1_2_pct",
        "score_3_0_0_3_pct",
        "score_3_1_1_3_pct",
        "score_3_2_2_3_pct",
    ]
    pct_distance = sum(abs(float(row[column]) - float(reference[column])) for column in pct_columns)
    goal_distance = abs(float(row["avg_goals_per_match"]) - float(reference["avg_goals_per_match"])) * 25.0
    return round(float(goal_distance + pct_distance), 4)


def _add_reference_distances(summary: pd.DataFrame) -> pd.DataFrame:
    result = summary.copy()
    reference = _reference_row(result)
    model_mask = result["source_type"] == "model"
    result.loc[model_mask, "reference_distance"] = result.loc[model_mask].apply(
        lambda row: _distance_to_reference(row, reference),
        axis=1,
    )
    return result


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


def _write_report(summary: pd.DataFrame, scorelines: pd.DataFrame, output_path: str) -> None:
    reference = _reference_row(summary)
    model_rows = summary[summary["source_type"] == "model"].copy().sort_values("reference_distance")
    production = summary[(summary["source_type"] == "model") & (summary["scenario"] == "production_most_likely")].iloc[0]
    recommended = summary[(summary["source_type"] == "model") & (summary["scenario"] == "recommended_current")].iloc[0]

    best = model_rows.iloc[0]
    warnings = [
        "The model rows are 72 selected 2026 group-stage fixtures; historical rows mix teams and tournament formats.",
        "Modal scorelines are point predictions, not simulated full score distributions.",
        "global_goal_prior scenarios are implemented in memory by scaling team_features.global_goals_per_team, because PoissonGoalsModel reads that column after training.",
        "The current Monte Carlo pipeline outputs group tables/qualification probabilities, not aggregate simulated scoreline distributions; this report compares selected scorelines only.",
        "No production parameter or official output is modified by this report.",
    ]
    recommendations = [
        f"Use {best['scenario']} as the first candidate to review in the next block, based on the distance metric to Major tournaments since 2018.",
        "Calibrate against World Cup-only and major-tournament references separately before changing rho or global goal settings.",
        "Evaluate recommended_score as a reporting layer, because it moves clean-sheet and BTTS rates independently of model lambdas.",
        "If clean sheets remain high versus history, test changes on held-out historical tournaments before touching config.yaml.",
    ]

    historical_focus = summary[
        (summary["source_type"] == "historical")
        & (summary["tournament_group"].isin(["FIFA World Cup", "Major tournaments", "FIFA World Cup qualification"]))
    ].copy()
    scenario_columns = [
        "scenario",
        "matches",
        "avg_goals_per_match",
        "draw_pct",
        "clean_sheet_pct",
        "btts_pct",
        "score_1_0_0_1_pct",
        "score_2_0_0_2_pct",
        "score_2_1_1_2_pct",
        "score_3_1_1_3_pct",
        "score_3_2_2_3_pct",
        "reference_distance",
    ]
    historical_columns = [
        "tournament_group",
        "window",
        "matches",
        "avg_goals_per_match",
        "draw_pct",
        "clean_sheet_pct",
        "btts_pct",
        "total_0_goals_pct",
        "total_1_goal_pct",
        "total_2_goals_pct",
        "total_3_goals_pct",
        "total_4plus_goals_pct",
    ]

    report = "\n\n".join(
        [
            "# Historical Calibration Report",
            "## Executive Summary\n"
            + "\n".join(
                [
                    f"- Historical reference: {reference['tournament_group']} / {reference['window']} ({int(reference['matches'])} matches).",
                    f"- Reference clean sheet rate: {reference['clean_sheet_pct']}%; production modal clean sheet rate: {production['clean_sheet_pct']}%.",
                    f"- Reference BTTS rate: {reference['btts_pct']}%; production modal BTTS rate: {production['btts_pct']}%.",
                    f"- Reference draw rate: {reference['draw_pct']}%; production modal draw rate: {production['draw_pct']}%.",
                    f"- recommended_score current clean sheet rate: {recommended['clean_sheet_pct']}%; BTTS rate: {recommended['btts_pct']}%.",
                    f"- Closest diagnostic scenario by the simple distance metric: {best['scenario']} (distance {best['reference_distance']}).",
                ]
            ),
            "## Historical Statistics by Tournament and Window\n" + _markdown_table(historical_focus, historical_columns),
            "## Model Scenario Comparison\n" + _markdown_table(model_rows, scenario_columns),
            "## Production Most Likely vs recommended_score\n"
            + _markdown_table(
                summary[
                    (summary["source_type"] == "model")
                    & (summary["scenario"].isin(["production_most_likely", "recommended_current"]))
                ],
                scenario_columns,
            ),
            "## Scoreline Family Distribution\n"
            + _markdown_table(
                scorelines[
                    (
                        (scorelines["source_type"] == "historical")
                        & (scorelines["tournament_group"] == reference["tournament_group"])
                        & (scorelines["window"] == reference["window"])
                    )
                    | (
                        (scorelines["source_type"] == "model")
                        & (scorelines["scenario"].isin(["production_most_likely", "recommended_current"]))
                    )
                ],
                [
                    "source_type",
                    "tournament_group",
                    "window",
                    "scenario",
                    "scoreline_family",
                    "count",
                    "pct",
                ],
            ),
            "## Candidate Parameter Scenarios Tested\n"
            + "\n".join(
                [
                    "- production_most_likely: current model and current squad_quality, modal score.",
                    "- rho_0: current model with rho set to 0 in memory.",
                    "- rho_-0_10: current model with rho set to -0.10 in memory.",
                    "- rho_-0_03: current model with rho set to -0.03 in memory.",
                    "- global_goal_prior_x1_05: global_goals_per_team scaled by 1.05 in memory.",
                    "- global_goal_prior_x1_10: global_goals_per_team scaled by 1.10 in memory.",
                    "- recommended_current: current recommended_score threshold 0.015.",
                    "- recommended_aggressive_threshold_0_025: recommended_score threshold 0.025.",
                    "- recommended_conservative_threshold_0_005: recommended_score threshold 0.005.",
                ]
            ),
            "## Caveats\n" + "\n".join(f"- {item}" for item in warnings),
            "## Recommendations\n" + "\n".join(f"- {item}" for item in recommendations),
        ]
    )
    destination = root_path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(report + "\n", encoding="utf-8")


def run_calibration(config_path: str = "config.yaml") -> tuple[pd.DataFrame, pd.DataFrame]:
    config = load_config(config_path)
    historical = _load_historical_matches(config["paths"]["historical_results"])
    historical_summary, historical_scorelines = _historical_summary(historical)
    model_summary, model_scorelines = _model_scenarios(config_path)

    summary = pd.concat([historical_summary, model_summary], ignore_index=True, sort=False)
    summary = _add_reference_distances(summary)
    scorelines = pd.concat([historical_scorelines, model_scorelines], ignore_index=True, sort=False)

    summary.to_csv(root_path(SUMMARY_OUTPUT), index=False, encoding="utf-8")
    scorelines.to_csv(root_path(SCORELINES_OUTPUT), index=False, encoding="utf-8")
    _write_report(summary, scorelines, REPORT_OUTPUT)
    return summary, scorelines


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate historical scoreline calibration diagnostics.")
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary, scorelines = run_calibration(args.config)
    print("Historical calibration generated.")
    print(f"Summary rows: {len(summary)}")
    print(f"Scoreline rows: {len(scorelines)}")
    print(f"CSV: {root_path(SUMMARY_OUTPUT)}")
    print(f"CSV: {root_path(SCORELINES_OUTPUT)}")
    print(f"Markdown: {root_path(REPORT_OUTPUT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
