from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, root_path
from src.data.load_datasets import load_fixture
from src.models.poisson_model import MatchPrediction, PoissonGoalsModel


OUTPUT_COLUMNS = [
    "match_id",
    "date",
    "group",
    "team_a",
    "team_b",
    "lambda_a_base",
    "lambda_b_base",
    "lambda_a_adjusted",
    "lambda_b_adjusted",
    "delta_lambda_a",
    "delta_lambda_b",
    "prob_team_a_win_base",
    "prob_draw_base",
    "prob_team_b_win_base",
    "prob_team_a_win_adjusted",
    "prob_draw_adjusted",
    "prob_team_b_win_adjusted",
    "delta_prob_team_a_win",
    "delta_prob_draw",
    "delta_prob_team_b_win",
    "most_likely_score_base",
    "most_likely_score_adjusted",
    "score_changed",
]


def _winner_from_score(score: str, team_a: str, team_b: str) -> str:
    goals_a_text, goals_b_text = str(score).split("-", maxsplit=1)
    goals_a = int(goals_a_text)
    goals_b = int(goals_b_text)
    if goals_a > goals_b:
        return team_a
    if goals_b > goals_a:
        return team_b
    return "draw"


def _prediction_row(
    match: pd.Series,
    base: MatchPrediction,
    adjusted: MatchPrediction,
) -> dict[str, Any]:
    base_score = base.most_likely_score_text
    adjusted_score = adjusted.most_likely_score_text
    return {
        "match_id": match["match_id"],
        "date": match["date"],
        "group": match["group"],
        "team_a": match["team_a"],
        "team_b": match["team_b"],
        "lambda_a_base": base.lambda_a,
        "lambda_b_base": base.lambda_b,
        "lambda_a_adjusted": adjusted.lambda_a,
        "lambda_b_adjusted": adjusted.lambda_b,
        "delta_lambda_a": adjusted.lambda_a - base.lambda_a,
        "delta_lambda_b": adjusted.lambda_b - base.lambda_b,
        "prob_team_a_win_base": base.prob_a_win,
        "prob_draw_base": base.prob_draw,
        "prob_team_b_win_base": base.prob_b_win,
        "prob_team_a_win_adjusted": adjusted.prob_a_win,
        "prob_draw_adjusted": adjusted.prob_draw,
        "prob_team_b_win_adjusted": adjusted.prob_b_win,
        "delta_prob_team_a_win": adjusted.prob_a_win - base.prob_a_win,
        "delta_prob_draw": adjusted.prob_draw - base.prob_draw,
        "delta_prob_team_b_win": adjusted.prob_b_win - base.prob_b_win,
        "most_likely_score_base": base_score,
        "most_likely_score_adjusted": adjusted_score,
        "score_changed": base_score != adjusted_score,
    }


def _markdown_table(df: pd.DataFrame, columns: list[str], float_digits: int = 4) -> str:
    if df.empty:
        return "_No data._"
    view = df[columns].copy()
    for column in view.columns:
        if pd.api.types.is_float_dtype(view[column]):
            view[column] = view[column].map(lambda value: f"{value:.{float_digits}f}")
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = [
        "| " + " | ".join(str(row[column]) for column in columns) + " |"
        for _, row in view.iterrows()
    ]
    return "\n".join([header, divider, *rows])


def _build_report(impact: pd.DataFrame) -> str:
    report_df = impact.copy()
    report_df["lambda_total_base"] = report_df["lambda_a_base"] + report_df["lambda_b_base"]
    report_df["lambda_total_adjusted"] = report_df["lambda_a_adjusted"] + report_df["lambda_b_adjusted"]
    report_df["max_abs_delta_prob"] = report_df[
        ["delta_prob_team_a_win", "delta_prob_draw", "delta_prob_team_b_win"]
    ].abs().max(axis=1)
    report_df["winner_expected_base"] = report_df.apply(
        lambda row: _winner_from_score(row["most_likely_score_base"], row["team_a"], row["team_b"]),
        axis=1,
    )
    report_df["winner_expected_adjusted"] = report_df.apply(
        lambda row: _winner_from_score(row["most_likely_score_adjusted"], row["team_a"], row["team_b"]),
        axis=1,
    )
    report_df["winner_changed"] = report_df["winner_expected_base"] != report_df["winner_expected_adjusted"]

    total_matches = len(report_df)
    score_changed_count = int(report_df["score_changed"].sum())
    score_changed_pct = score_changed_count / total_matches * 100 if total_matches else 0.0
    winner_changed = report_df[report_df["winner_changed"]].copy()
    argentina = report_df[(report_df["team_a"] == "Argentina") | (report_df["team_b"] == "Argentina")].copy()
    top_prob_change = report_df.nlargest(10, "max_abs_delta_prob")
    top_team_a = report_df.nlargest(10, "delta_prob_team_a_win")
    top_team_b = report_df.nlargest(10, "delta_prob_team_b_win")

    summary = pd.DataFrame(
        [
            {"metric": "total_matches", "value": total_matches},
            {"metric": "score_changed_count", "value": score_changed_count},
            {"metric": "score_changed_pct", "value": round(score_changed_pct, 2)},
            {"metric": "avg_lambda_total_base", "value": round(float(report_df["lambda_total_base"].mean()), 4)},
            {
                "metric": "avg_lambda_total_adjusted",
                "value": round(float(report_df["lambda_total_adjusted"].mean()), 4),
            },
            {"metric": "avg_prob_draw_base", "value": round(float(report_df["prob_draw_base"].mean()), 4)},
            {"metric": "avg_prob_draw_adjusted", "value": round(float(report_df["prob_draw_adjusted"].mean()), 4)},
        ]
    )

    common_match_columns = [
        "match_id",
        "group",
        "team_a",
        "team_b",
        "most_likely_score_base",
        "most_likely_score_adjusted",
    ]
    return "\n\n".join(
        [
            "# Squad Adjustment Impact Report",
            "## Summary\n" + _markdown_table(summary, ["metric", "value"]),
            "## Top 10 Absolute Probability Changes\n"
            + _markdown_table(
                top_prob_change,
                [
                    "match_id",
                    "group",
                    "team_a",
                    "team_b",
                    "max_abs_delta_prob",
                    "delta_prob_team_a_win",
                    "delta_prob_draw",
                    "delta_prob_team_b_win",
                ],
            ),
            "## Expected Winner Changes\n"
            + _markdown_table(
                winner_changed,
                common_match_columns + ["winner_expected_base", "winner_expected_adjusted"],
            ),
            "## Argentina Matches\n"
            + _markdown_table(
                argentina,
                common_match_columns
                + [
                    "prob_team_a_win_base",
                    "prob_team_a_win_adjusted",
                    "prob_team_b_win_base",
                    "prob_team_b_win_adjusted",
                ],
            ),
            "## Top 10 Team A Probability Increases\n"
            + _markdown_table(
                top_team_a,
                ["match_id", "group", "team_a", "team_b", "delta_prob_team_a_win"],
            ),
            "## Top 10 Team B Probability Increases\n"
            + _markdown_table(
                top_team_b,
                ["match_id", "group", "team_a", "team_b", "delta_prob_team_b_win"],
            ),
        ]
    )


def compare_squad_adjustment_impact(config_path: str = "config.yaml") -> pd.DataFrame:
    config = load_config(config_path)
    paths = config["paths"]
    fixture = load_fixture(paths["fixture"])
    team_features = pd.read_csv(root_path(paths["team_features"]))
    squad_quality = pd.read_csv(root_path(paths.get("squad_quality", "data/processed/squad_quality.csv")))
    adjustments = (
        squad_quality.set_index("team")["squad_quality_adjustment"]
        .astype(float)
        .to_dict()
    )

    model = PoissonGoalsModel(team_features, config)
    rows: list[dict[str, Any]] = []
    for _, match in fixture.iterrows():
        team_a = match["team_a"]
        team_b = match["team_b"]
        host_country = match.get("host_country")
        base = model.predict_match(team_a, team_b, host_country, squad_adj_a=1.0, squad_adj_b=1.0)
        adjusted = model.predict_match(
            team_a,
            team_b,
            host_country,
            squad_adj_a=float(adjustments.get(team_a, 1.0)),
            squad_adj_b=float(adjustments.get(team_b, 1.0)),
        )
        rows.append(_prediction_row(match, base, adjusted))

    impact = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    output_csv = root_path("outputs/squad_adjustment_impact.csv")
    output_report = root_path("outputs/squad_adjustment_impact_report.md")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    impact.to_csv(output_csv, index=False, encoding="utf-8")
    output_report.write_text(_build_report(impact) + "\n", encoding="utf-8")
    return impact


def main() -> None:
    impact = compare_squad_adjustment_impact()
    report_df = impact.copy()
    report_df["winner_expected_base"] = report_df.apply(
        lambda row: _winner_from_score(row["most_likely_score_base"], row["team_a"], row["team_b"]),
        axis=1,
    )
    report_df["winner_expected_adjusted"] = report_df.apply(
        lambda row: _winner_from_score(row["most_likely_score_adjusted"], row["team_a"], row["team_b"]),
        axis=1,
    )
    winner_changed_count = int(
        (report_df["winner_expected_base"] != report_df["winner_expected_adjusted"]).sum()
    )
    argentina = report_df[(report_df["team_a"] == "Argentina") | (report_df["team_b"] == "Argentina")]

    print(f"score_changed matches: {int(report_df['score_changed'].sum())}")
    print(f"winner_expected changed matches: {winner_changed_count}")
    print("\nArgentina matches before/after:")
    print(
        argentina[
            [
                "match_id",
                "team_a",
                "team_b",
                "most_likely_score_base",
                "most_likely_score_adjusted",
                "prob_team_a_win_base",
                "prob_team_a_win_adjusted",
                "prob_team_b_win_base",
                "prob_team_b_win_adjusted",
            ]
        ].to_string(index=False)
    )
    print(f"\nCSV: {root_path('outputs/squad_adjustment_impact.csv')}")
    print(f"Report: {root_path('outputs/squad_adjustment_impact_report.md')}")


if __name__ == "__main__":
    main()
