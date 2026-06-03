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
from src.teams import CONFEDERATION_BY_TEAM


MATCHES_OUTPUT = "outputs/model_diagnostics_matches.csv"
CONFEDERATIONS_OUTPUT = "outputs/model_diagnostics_confederations.csv"
REPORT_OUTPUT = "outputs/model_diagnostics_report.md"


def parse_score(score: str) -> tuple[int, int]:
    goals_a_text, goals_b_text = str(score).split("-", maxsplit=1)
    return int(goals_a_text), int(goals_b_text)


def score_text(score: tuple[int, int]) -> str:
    return f"{score[0]}-{score[1]}"


def compress_adjustment(adjustment: float, factor: float = 0.5) -> float:
    return round(1.0 + factor * (float(adjustment) - 1.0), 10)


def score_has_clean_sheet(score: str) -> bool:
    goals_a, goals_b = parse_score(score)
    return goals_a == 0 or goals_b == 0


def score_is_btts(score: str) -> bool:
    goals_a, goals_b = parse_score(score)
    return goals_a > 0 and goals_b > 0


def classify_score(score: str) -> str:
    goals_a, goals_b = parse_score(score)
    if goals_a > goals_b:
        return "team_a_win"
    if goals_b > goals_a:
        return "team_b_win"
    return "draw"


def expected_winner(score: str, team_a: str, team_b: str) -> str:
    outcome = classify_score(score)
    if outcome == "team_a_win":
        return team_a
    if outcome == "team_b_win":
        return team_b
    return "draw"


def _score_total_bucket(score: str) -> str:
    goals_a, goals_b = parse_score(score)
    total = goals_a + goals_b
    if total >= 4:
        return "4+"
    return str(total)


def _favorite_side(row: pd.Series) -> str:
    return "team_a" if float(row["prob_team_a_win"]) >= float(row["prob_team_b_win"]) else "team_b"


def _favorite_prob(row: pd.Series, side: str | None = None) -> float:
    favorite = side or _favorite_side(row)
    if favorite == "team_a":
        return float(row["prob_team_a_win"])
    return float(row["prob_team_b_win"])


def _candidate_btts_close_to_modal(
    scoreline_probs: list[tuple[int, int, float]],
    most_likely_score: str,
    threshold: float = 0.015,
) -> bool:
    if not scoreline_probs:
        return False
    most_likely = parse_score(most_likely_score)
    top_prob = next(
        (prob for goals_a, goals_b, prob in scoreline_probs if (goals_a, goals_b) == most_likely),
        scoreline_probs[0][2],
    )
    for goals_a, goals_b, prob in scoreline_probs[:5]:
        if top_prob - prob <= threshold and goals_a > 0 and goals_b > 0:
            return True
    return False


def _serialize_top_scores(scoreline_probs: list[tuple[int, int, float]], limit: int = 5) -> str:
    return "; ".join(f"{goals_a}-{goals_b}:{prob:.4f}" for goals_a, goals_b, prob in scoreline_probs[:limit])


def _adjustment_map(squad_quality: pd.DataFrame, mode: str) -> dict[str, float]:
    values = squad_quality.set_index("team")["squad_quality_adjustment"].astype(float).to_dict()
    if mode == "production":
        return values
    if mode == "none":
        return {team: 1.0 for team in values}
    if mode == "weaker":
        return {team: compress_adjustment(value) for team, value in values.items()}
    raise ValueError(f"Unknown adjustment mode: {mode}")


def _predict_scenario(
    scenario: str,
    fixture: pd.DataFrame,
    team_features: pd.DataFrame,
    config: dict,
    adjustments: dict[str, float],
) -> pd.DataFrame:
    model = PoissonGoalsModel(team_features, config)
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
        modal_score = pred.most_likely_score_text
        winner = expected_winner(modal_score, team_a, team_b)
        recommended_score, recommended_reason = choose_recommended_score(
            pred.scoreline_probs,
            modal_score,
            winner,
            team_a,
            team_b,
            pred.lambda_a,
            pred.lambda_b,
        )
        favorite = "team_a" if pred.prob_a_win >= pred.prob_b_win else "team_b"
        favorite_team = team_a if favorite == "team_a" else team_b
        outcome = classify_score(modal_score)
        rows.append(
            {
                "scenario": scenario,
                "match_id": match["match_id"],
                "date": match.get("date", ""),
                "group": match["group"],
                "team_a": team_a,
                "team_b": team_b,
                "expected_goals_team_a": pred.lambda_a,
                "expected_goals_team_b": pred.lambda_b,
                "lambda_total": pred.lambda_a + pred.lambda_b,
                "prob_team_a_win": pred.prob_a_win,
                "prob_draw": pred.prob_draw,
                "prob_team_b_win": pred.prob_b_win,
                "most_likely_score": modal_score,
                "recommended_score": recommended_score,
                "recommended_score_reason": recommended_reason,
                "expected_winner": winner,
                "modal_outcome": outcome,
                "favorite_side": favorite,
                "favorite_team": favorite_team,
                "favorite_prob": pred.prob_a_win if favorite == "team_a" else pred.prob_b_win,
                "favorite_modal_result": "draw"
                if outcome == "draw"
                else "favorite_win"
                if outcome == f"{favorite}_win"
                else "underdog_win",
                "modal_clean_sheet": score_has_clean_sheet(modal_score),
                "recommended_clean_sheet": score_has_clean_sheet(recommended_score),
                "modal_btts": score_is_btts(modal_score),
                "recommended_btts": score_is_btts(recommended_score),
                "modal_total_goals_bucket": _score_total_bucket(modal_score),
                "recommended_reduces_clean_sheet": score_has_clean_sheet(modal_score)
                and not score_has_clean_sheet(recommended_score),
                "recommended_still_clean_sheet_with_close_btts": score_has_clean_sheet(recommended_score)
                and _candidate_btts_close_to_modal(pred.scoreline_probs, modal_score),
                "top_5_scorelines": _serialize_top_scores(pred.scoreline_probs),
                "team_a_adjustment": float(adjustments.get(team_a, 1.0)),
                "team_b_adjustment": float(adjustments.get(team_b, 1.0)),
            }
        )
    return pd.DataFrame(rows)


def _scenario_metrics(name: str, frame: pd.DataFrame, score_column: str = "most_likely_score") -> dict[str, Any]:
    score_counts = frame[score_column].astype(str)
    total = len(frame)
    bucket_counts = score_counts.map(_score_total_bucket).value_counts().to_dict()
    interesting_scores = score_counts.value_counts().to_dict()
    outcome_counts = frame["favorite_modal_result"].value_counts().to_dict()
    return {
        "scenario": name,
        "avg_lambda_total": round(float(frame["lambda_total"].mean()), 4),
        "avg_prob_draw": round(float(frame["prob_draw"].mean()), 4),
        "clean_sheet_matches": int(score_counts.map(score_has_clean_sheet).sum()),
        "clean_sheet_pct": round(float(score_counts.map(score_has_clean_sheet).mean() * 100.0), 2),
        "modal_total_0_goals": int(bucket_counts.get("0", 0)),
        "modal_total_1_goal": int(bucket_counts.get("1", 0)),
        "modal_total_2_goals": int(bucket_counts.get("2", 0)),
        "modal_total_3_goals": int(bucket_counts.get("3", 0)),
        "modal_total_4plus_goals": int(bucket_counts.get("4+", 0)),
        "favorite_wins": int(outcome_counts.get("favorite_win", 0)),
        "draws": int(outcome_counts.get("draw", 0)),
        "underdog_wins": int(outcome_counts.get("underdog_win", 0)),
        "score_2_1_or_1_2": int(interesting_scores.get("2-1", 0) + interesting_scores.get("1-2", 0)),
        "score_3_1_or_1_3": int(interesting_scores.get("3-1", 0) + interesting_scores.get("1-3", 0)),
        "score_3_2_or_2_3": int(interesting_scores.get("3-2", 0) + interesting_scores.get("2-3", 0)),
    }


def _build_metrics(scenarios: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = [_scenario_metrics(name, frame) for name, frame in scenarios.items()]
    rows.append(_scenario_metrics("no_recommended_score", scenarios["production"], score_column="most_likely_score"))
    return pd.DataFrame(rows)


def _merge_for_comparison(scenarios: dict[str, pd.DataFrame]) -> pd.DataFrame:
    prod = scenarios["production"].copy()
    no_squad = scenarios["no_squad_quality"].copy()
    weaker = scenarios["weaker_squad_quality"].copy()
    no_dixon = scenarios["no_dixon_coles"].copy()

    rows: list[dict[str, Any]] = []
    for _, prod_row in prod.iterrows():
        match_id = prod_row["match_id"]
        no_row = no_squad[no_squad["match_id"] == match_id].iloc[0]
        weak_row = weaker[weaker["match_id"] == match_id].iloc[0]
        no_dixon_row = no_dixon[no_dixon["match_id"] == match_id].iloc[0]
        favorite_side = _favorite_side(prod_row)
        prod_favorite_prob = _favorite_prob(prod_row, favorite_side)
        rows.append(
            {
                "match_id": match_id,
                "group": prod_row["group"],
                "team_a": prod_row["team_a"],
                "team_b": prod_row["team_b"],
                "production_score": prod_row["most_likely_score"],
                "no_squad_quality_score": no_row["most_likely_score"],
                "weaker_squad_quality_score": weak_row["most_likely_score"],
                "no_dixon_coles_score": no_dixon_row["most_likely_score"],
                "production_recommended_score": prod_row["recommended_score"],
                "production_expected_winner": prod_row["expected_winner"],
                "no_squad_quality_expected_winner": no_row["expected_winner"],
                "weaker_expected_winner": weak_row["expected_winner"],
                "no_dixon_coles_expected_winner": no_dixon_row["expected_winner"],
                "production_favorite_team": prod_row["favorite_team"],
                "delta_prob_favorite_no_squad": round(_favorite_prob(no_row, favorite_side) - prod_favorite_prob, 6),
                "delta_prob_favorite_weaker": round(_favorite_prob(weak_row, favorite_side) - prod_favorite_prob, 6),
                "delta_prob_favorite_no_dixon": round(
                    _favorite_prob(no_dixon_row, favorite_side) - prod_favorite_prob,
                    6,
                ),
                "winner_changes_no_squad": prod_row["expected_winner"] != no_row["expected_winner"],
                "winner_changes_weaker": prod_row["expected_winner"] != weak_row["expected_winner"],
                "winner_changes_no_dixon": prod_row["expected_winner"] != no_dixon_row["expected_winner"],
                "score_changes_no_squad": prod_row["most_likely_score"] != no_row["most_likely_score"],
                "score_changes_weaker": prod_row["most_likely_score"] != weak_row["most_likely_score"],
                "score_changes_no_dixon": prod_row["most_likely_score"] != no_dixon_row["most_likely_score"],
                "favorite_delta_gt_003_no_squad": abs(_favorite_prob(no_row, favorite_side) - prod_favorite_prob) > 0.03,
                "favorite_delta_gt_003_weaker": abs(_favorite_prob(weak_row, favorite_side) - prod_favorite_prob) > 0.03,
                "favorite_delta_gt_003_no_dixon": abs(_favorite_prob(no_dixon_row, favorite_side) - prod_favorite_prob) > 0.03,
                "recommended_differs_from_modal": prod_row["recommended_score"] != prod_row["most_likely_score"],
                "recommended_reduces_clean_sheet": prod_row["recommended_reduces_clean_sheet"],
                "recommended_still_clean_sheet_with_close_btts": prod_row["recommended_still_clean_sheet_with_close_btts"],
            }
        )
    return pd.DataFrame(rows)


def _team_squad_quality_impact(scenarios: dict[str, pd.DataFrame]) -> pd.DataFrame:
    prod = scenarios["production"]
    no_squad = scenarios["no_squad_quality"]
    rows: list[dict[str, Any]] = []
    for _, prod_row in prod.iterrows():
        no_row = no_squad[no_squad["match_id"] == prod_row["match_id"]].iloc[0]
        rows.append(
            {
                "team": prod_row["team_a"],
                "delta_win_prob": float(prod_row["prob_team_a_win"]) - float(no_row["prob_team_a_win"]),
            }
        )
        rows.append(
            {
                "team": prod_row["team_b"],
                "delta_win_prob": float(prod_row["prob_team_b_win"]) - float(no_row["prob_team_b_win"]),
            }
        )
    return (
        pd.DataFrame(rows)
        .groupby("team", as_index=False)
        .agg(avg_delta_win_prob=("delta_win_prob", "mean"), sum_delta_win_prob=("delta_win_prob", "sum"))
        .sort_values("avg_delta_win_prob", ascending=False)
    )


def _confederation_report(squad_quality: pd.DataFrame, transfermarkt: pd.DataFrame) -> pd.DataFrame:
    values = transfermarkt.copy()
    if values.empty:
        values = pd.DataFrame(columns=["team", "total_squad_value_eur"])
    values["team"] = values["team"].astype(str)
    merged = squad_quality[["team", "squad_quality_adjustment"]].copy()
    merged["team"] = merged["team"].astype(str)
    merged = merged.merge(values[["team", "total_squad_value_eur"]], on="team", how="left")
    merged["confederation"] = merged["team"].map(CONFEDERATION_BY_TEAM).fillna("unknown")
    grouped = (
        merged.groupby("confederation", as_index=False)
        .agg(
            n_teams=("team", "count"),
            avg_squad_value_eur=("total_squad_value_eur", "mean"),
            median_squad_value_eur=("total_squad_value_eur", "median"),
            avg_squad_quality_adjustment=("squad_quality_adjustment", "mean"),
            min_adjustment=("squad_quality_adjustment", "min"),
            max_adjustment=("squad_quality_adjustment", "max"),
        )
        .sort_values("avg_squad_quality_adjustment", ascending=False)
    )
    numeric_columns = [
        "avg_squad_value_eur",
        "median_squad_value_eur",
        "avg_squad_quality_adjustment",
        "min_adjustment",
        "max_adjustment",
    ]
    for column in numeric_columns:
        grouped[column] = grouped[column].round(4)
    return grouped


def _markdown_table(df: pd.DataFrame, columns: list[str] | None = None) -> str:
    if df.empty:
        return "_No data._"
    view = df[columns].copy() if columns else df.copy()
    header = "| " + " | ".join(view.columns) + " |"
    divider = "| " + " | ".join(["---"] * len(view.columns)) + " |"
    rows = ["| " + " | ".join(str(row[column]) for column in view.columns) + " |" for _, row in view.iterrows()]
    return "\n".join([header, divider, *rows])


def _load_transfermarkt(paths: dict) -> pd.DataFrame:
    enriched = root_path("data/raw/transfermarkt_values_enriched.csv")
    compact = root_path(paths.get("transfermarkt_values", "data/raw/transfermarkt_values.csv"))
    if enriched.exists():
        return pd.read_csv(enriched)
    if compact.exists():
        return pd.read_csv(compact)
    return pd.DataFrame(columns=["team", "total_squad_value_eur"])


def _write_report(
    metrics: pd.DataFrame,
    comparison: pd.DataFrame,
    confederations: pd.DataFrame,
    team_impact: pd.DataFrame,
    scenarios: dict[str, pd.DataFrame],
    output_path: str,
) -> None:
    production = scenarios["production"]
    no_dixon = scenarios["no_dixon_coles"]
    clean_sheet_modal = int(production["modal_clean_sheet"].sum())
    clean_sheet_recommended = int(production["recommended_clean_sheet"].sum())
    recommended_changes = int((production["recommended_score"] != production["most_likely_score"]).sum())
    recommended_reduces = int(production["recommended_reduces_clean_sheet"].sum())
    close_btts = int(production["recommended_still_clean_sheet_with_close_btts"].sum())
    winner_changes_no_squad = int(comparison["winner_changes_no_squad"].sum())
    score_changes_no_squad = int(comparison["score_changes_no_squad"].sum())
    score_changes_weaker = int(comparison["score_changes_weaker"].sum())
    big_delta_no_squad = int(comparison["favorite_delta_gt_003_no_squad"].sum())
    big_delta_weaker = int(comparison["favorite_delta_gt_003_weaker"].sum())
    big_delta_no_dixon = int(comparison["favorite_delta_gt_003_no_dixon"].sum())
    no_dixon_score_changes = int(comparison["score_changes_no_dixon"].sum())

    # Bias signal uses the actual squad_quality table via team_impact order and confederation aggregate.
    top_team_impact = team_impact.head(10).round(6)
    bottom_team_impact = team_impact.tail(10).sort_values("avg_delta_win_prob").round(6)
    top_prob_changes_no_squad = comparison.assign(
        abs_delta_no_squad=comparison["delta_prob_favorite_no_squad"].abs()
    ).nlargest(10, "abs_delta_no_squad")
    top_prob_changes_weaker = comparison.assign(
        abs_delta_weaker=comparison["delta_prob_favorite_weaker"].abs()
    ).nlargest(10, "abs_delta_weaker")
    top_prob_changes_no_dixon = comparison.assign(
        abs_delta_no_dixon=comparison["delta_prob_favorite_no_dixon"].abs()
    ).nlargest(10, "abs_delta_no_dixon")

    recommendations = [
        "Run historical calibration before changing production parameters.",
        "Evaluate whether squad_quality should be capped or compressed if large favorite-probability deltas are considered too high.",
        "Separate recommended_score reporting from modal-score model evaluation in future validation.",
        "Investigate clean-sheet frequency against prior World Cups before changing Dixon-Coles or score recommendation rules.",
        "Review Transfermarkt/confederation concentration before using market value as a stronger signal.",
    ]

    report = "\n\n".join(
        [
            "# Model Diagnostics Report",
            "## Executive Summary\n"
            + "\n".join(
                [
                    f"- Production modal clean sheets: {clean_sheet_modal}/72.",
                    f"- Production recommended clean sheets: {clean_sheet_recommended}/72.",
                    f"- recommended_score differs from modal score in {recommended_changes} matches.",
                    f"- recommended_score reduces a modal clean sheet in {recommended_reduces} matches.",
                    f"- Recommended score remains a clean sheet while a close top-5 BTTS scoreline exists in {close_btts} matches.",
                    f"- no_squad_quality changes expected winner in {winner_changes_no_squad} matches and modal score in {score_changes_no_squad} matches.",
                    f"- weaker_squad_quality changes modal score in {score_changes_weaker} matches.",
                    f"- Favorite win probability moves by more than 0.03 in {big_delta_no_squad} no_squad_quality matches, {big_delta_weaker} weaker_squad_quality matches, and {big_delta_no_dixon} no_dixon_coles matches.",
                    f"- no_dixon_coles changes modal score in {no_dixon_score_changes} matches.",
                ]
            ),
            "## Scenario Metrics\n" + _markdown_table(metrics),
            "## Production vs Squad Quality Ablations\n"
            + _markdown_table(
                comparison,
                [
                    "match_id",
                    "group",
                    "team_a",
                    "team_b",
                    "production_score",
                    "no_squad_quality_score",
                    "weaker_squad_quality_score",
                    "production_expected_winner",
                    "no_squad_quality_expected_winner",
                    "weaker_expected_winner",
                    "delta_prob_favorite_no_squad",
                    "delta_prob_favorite_weaker",
                ],
            ),
            "## Top Favorite Probability Changes vs no_squad_quality\n"
            + _markdown_table(
                top_prob_changes_no_squad[
                    [
                        "match_id",
                        "team_a",
                        "team_b",
                        "production_favorite_team",
                        "delta_prob_favorite_no_squad",
                        "production_score",
                        "no_squad_quality_score",
                    ]
                ]
            ),
            "## Top Favorite Probability Changes vs weaker_squad_quality\n"
            + _markdown_table(
                top_prob_changes_weaker[
                    [
                        "match_id",
                        "team_a",
                        "team_b",
                        "production_favorite_team",
                        "delta_prob_favorite_weaker",
                        "production_score",
                        "weaker_squad_quality_score",
                    ]
                ]
            ),
            "## Top Favorite Probability Changes vs no_dixon_coles\n"
            + _markdown_table(
                top_prob_changes_no_dixon[
                    [
                        "match_id",
                        "team_a",
                        "team_b",
                        "production_favorite_team",
                        "delta_prob_favorite_no_dixon",
                        "production_score",
                        "no_dixon_coles_score",
                    ]
                ]
            ),
            "## Teams Most Benefited by squad_quality\n" + _markdown_table(top_team_impact),
            "## Teams Most Penalized by squad_quality\n" + _markdown_table(bottom_team_impact),
            "## Confederation / Market Value Bias Check\n" + _markdown_table(confederations),
            "## Clean Sheets and recommended_score\n"
            + "\n".join(
                [
                    f"- Modal clean sheets: {clean_sheet_modal}.",
                    f"- Recommended clean sheets: {clean_sheet_recommended}.",
                    f"- Matches where recommended_score reduces clean sheet: {recommended_reduces}.",
                    f"- Matches where recommended_score stays clean sheet but close top-5 BTTS exists: {close_btts}.",
                ]
            ),
            "## Recommendations\n" + "\n".join(f"- {item}" for item in recommendations),
        ]
    )

    destination = root_path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(report + "\n", encoding="utf-8")


def run_diagnostics(config_path: str = "config.yaml") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    config = load_config(config_path)
    paths = config["paths"]
    fixture = load_fixture(paths["fixture"])
    team_features = pd.read_csv(root_path(paths["team_features"]))
    squad_quality = pd.read_csv(root_path(paths.get("squad_quality", "data/processed/squad_quality.csv")))
    transfermarkt = _load_transfermarkt(paths)

    production_adjustments = _adjustment_map(squad_quality, "production")
    no_adjustments = _adjustment_map(squad_quality, "none")
    weaker_adjustments = _adjustment_map(squad_quality, "weaker")
    no_dixon_config = copy.deepcopy(config)
    no_dixon_config["model"]["poisson"]["rho"] = 0.0

    scenarios = {
        "production": _predict_scenario("production", fixture, team_features, config, production_adjustments),
        "no_squad_quality": _predict_scenario("no_squad_quality", fixture, team_features, config, no_adjustments),
        "weaker_squad_quality": _predict_scenario("weaker_squad_quality", fixture, team_features, config, weaker_adjustments),
        "no_dixon_coles": _predict_scenario("no_dixon_coles", fixture, team_features, no_dixon_config, production_adjustments),
    }
    metrics = _build_metrics(scenarios)
    comparison = _merge_for_comparison(scenarios)
    confederations = _confederation_report(squad_quality, transfermarkt)
    team_impact = _team_squad_quality_impact(scenarios)

    comparison.to_csv(root_path(MATCHES_OUTPUT), index=False, encoding="utf-8")
    confederations.to_csv(root_path(CONFEDERATIONS_OUTPUT), index=False, encoding="utf-8")
    _write_report(metrics, comparison, confederations, team_impact, scenarios, REPORT_OUTPUT)
    return metrics, comparison, confederations


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate model diagnostics and ablation reports.")
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    metrics, comparison, confederations = run_diagnostics(args.config)
    print("Model diagnostics generated.")
    print(f"Scenarios: {', '.join(metrics['scenario'].astype(str).tolist())}")
    print(f"Matches compared: {len(comparison)}")
    print(f"Confederations reported: {len(confederations)}")
    print(f"CSV: {root_path(MATCHES_OUTPUT)}")
    print(f"CSV: {root_path(CONFEDERATIONS_OUTPUT)}")
    print(f"Markdown: {root_path(REPORT_OUTPUT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
