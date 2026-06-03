from __future__ import annotations

import argparse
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
from src.teams import to_spanish_team_name


CSV_COLUMNS = [
    "match_id",
    "date",
    "group",
    "team_a",
    "team_b",
    "expected_goals_team_a",
    "expected_goals_team_b",
    "prob_team_a_win",
    "prob_draw",
    "prob_team_b_win",
    "most_likely_score",
    "recommended_score",
    "recommended_score_reason",
    "expected_winner",
    "team_a_adjustment",
    "team_b_adjustment",
]

def _expected_winner(score: str, team_a: str, team_b: str) -> str:
    goals_a_text, goals_b_text = str(score).split("-", maxsplit=1)
    goals_a = int(goals_a_text)
    goals_b = int(goals_b_text)
    if goals_a > goals_b:
        return team_a
    if goals_b > goals_a:
        return team_b
    return "draw"


def _parse_score(score: str) -> tuple[int, int]:
    goals_a_text, goals_b_text = str(score).split("-", maxsplit=1)
    return int(goals_a_text), int(goals_b_text)


def _score_text(score: tuple[int, int]) -> str:
    return f"{score[0]}-{score[1]}"


def _same_expected_winner(score: tuple[int, int], expected_winner: str, team_a: str, team_b: str) -> bool:
    return _expected_winner(_score_text(score), team_a, team_b) == expected_winner


def _recommendation_rank(score: tuple[int, int], lambda_a: float, lambda_b: float, expected_winner: str, team_a: str, team_b: str) -> tuple[int, int, int]:
    goals_a, goals_b = score
    total_goals = goals_a + goals_b
    both_score = goals_a > 0 and goals_b > 0
    if total_goals > 5:
        return (99, total_goals, abs(goals_a - goals_b))

    if expected_winner == team_a:
        favorite_lambda = lambda_a
        rival_lambda = lambda_b
    elif expected_winner == team_b:
        favorite_lambda = lambda_b
        rival_lambda = lambda_a
    else:
        favorite_lambda = max(lambda_a, lambda_b)
        rival_lambda = min(lambda_a, lambda_b)

    if rival_lambda < 0.65 and not both_score:
        return (0, total_goals, abs(goals_a - goals_b))
    if favorite_lambda >= 2.0 and rival_lambda >= 0.75 and both_score and score in {(2, 1), (3, 1), (1, 2), (1, 3)}:
        return (0, abs(total_goals - 3), abs(goals_a - goals_b))
    if lambda_a >= 0.75 and lambda_b >= 0.75 and both_score:
        return (1, abs(total_goals - 3), abs(goals_a - goals_b))
    return (2, total_goals, abs(goals_a - goals_b))


def choose_recommended_score(
    scoreline_probs: list[tuple[int, int, float]],
    most_likely_score: str,
    expected_winner: str,
    team_a: str,
    team_b: str,
    lambda_a: float,
    lambda_b: float,
    threshold: float = 0.015,
) -> tuple[str, str]:
    if not scoreline_probs:
        return most_likely_score, "kept most_likely_score: no scorelines available"

    most_likely_tuple = _parse_score(most_likely_score)
    top_prob = next(
        (prob for goals_a, goals_b, prob in scoreline_probs if (goals_a, goals_b) == most_likely_tuple),
        scoreline_probs[0][2],
    )
    candidates = []
    for goals_a, goals_b, prob in scoreline_probs[:5]:
        score = (goals_a, goals_b)
        if score != most_likely_tuple and goals_a + goals_b > 5:
            continue
        if (top_prob - prob) > threshold:
            continue
        if not _same_expected_winner(score, expected_winner, team_a, team_b):
            continue
        candidates.append((score, prob))

    if not candidates:
        return most_likely_score, "kept most_likely_score: no same-winner top5 candidate within 0.015"

    best_score, best_prob = min(
        candidates,
        key=lambda item: (
            _recommendation_rank(item[0], lambda_a, lambda_b, expected_winner, team_a, team_b),
            -item[1],
        ),
    )
    recommended = _score_text(best_score)
    if recommended == most_likely_score:
        return recommended, "kept most_likely_score"
    return recommended, f"selected same-winner top5 score within 0.015; modal={most_likely_score}; prob_gap={top_prob - best_prob:.4f}"


def _display_team(team: str) -> str:
    return to_spanish_team_name(team)


def _markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    if df.empty:
        return "_No data._"
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = [
        "| " + " | ".join(str(row[column]) for column in columns) + " |"
        for _, row in df[columns].iterrows()
    ]
    return "\n".join([header, divider, *rows])


def _warn_or_raise(message: str, strict: bool) -> None:
    if strict:
        raise RuntimeError(message)
    print(f"WARNING: {message}", file=sys.stderr)


def _validate_impact_freshness(impact_path: Path, paths: dict, strict: bool) -> None:
    if not impact_path.exists():
        print(
            "WARNING: outputs/squad_adjustment_impact.csv does not exist; "
            "the adjusted report will omit base-vs-adjusted score changes. "
            "Run python scripts/compare_squad_adjustment_impact.py for the full section.",
            file=sys.stderr,
        )
        return

    sources = [
        root_path(paths.get("squad_quality", "data/processed/squad_quality.csv")),
        root_path(paths.get("predictions", "outputs/predictions.csv")),
    ]
    stale_sources = [str(source) for source in sources if source.exists() and source.stat().st_mtime > impact_path.stat().st_mtime]
    if stale_sources:
        _warn_or_raise(
            f"{impact_path} is older than source files {stale_sources}. "
            "Run python scripts/compare_squad_adjustment_impact.py before exporting adjusted results.",
            strict,
        )


def _winner_change_frame(impact: pd.DataFrame) -> pd.DataFrame:
    if impact.empty:
        return pd.DataFrame()
    view = impact.copy()
    view["expected_winner_base"] = view.apply(
        lambda row: _expected_winner(row["most_likely_score_base"], row["team_a"], row["team_b"]),
        axis=1,
    )
    view["expected_winner_adjusted"] = view.apply(
        lambda row: _expected_winner(row["most_likely_score_adjusted"], row["team_a"], row["team_b"]),
        axis=1,
    )
    changed = view[view["score_changed"].astype(bool)].copy()
    return changed[
        [
            "match_id",
            "team_a",
            "team_b",
            "most_likely_score_base",
            "most_likely_score_adjusted",
            "expected_winner_base",
            "expected_winner_adjusted",
        ]
    ]


def _build_markdown(predictions: pd.DataFrame, impact: pd.DataFrame) -> str:
    sections: list[str] = ["# Group Stage Predictions Adjusted"]
    for group, group_df in predictions.groupby("group", sort=True):
        sections.append(f"## Grupo {group}")
        lines = []
        for _, row in group_df.sort_values("match_id").iterrows():
            suffix = ""
            if row["recommended_score"] != row["most_likely_score"]:
                suffix = f" (modal {row['most_likely_score']})"
            lines.append(
                f"- {_display_team(row['team_a'])} vs {_display_team(row['team_b'])}: {row['recommended_score']}{suffix}"
            )
        sections.append("\n".join(lines))

    recommendation_changes = predictions[predictions["recommended_score"] != predictions["most_likely_score"]].copy()
    sections.append("## Partidos donde recommended_score difiere del most_likely_score")
    sections.append(
        _markdown_table(
            recommendation_changes,
            [
                "match_id",
                "team_a",
                "team_b",
                "most_likely_score",
                "recommended_score",
                "recommended_score_reason",
            ],
        )
    )

    score_changes = _winner_change_frame(impact)
    sections.append("## Partidos cuyo marcador cambio respecto del modelo base")
    sections.append(
        _markdown_table(
            score_changes,
            [
                "match_id",
                "team_a",
                "team_b",
                "most_likely_score_base",
                "most_likely_score_adjusted",
                "expected_winner_base",
                "expected_winner_adjusted",
            ],
        )
    )
    return "\n\n".join(sections)


def export_adjusted_group_results(config_path: str = "config.yaml", strict: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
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
        pred = model.predict_match(
            team_a,
            team_b,
            match.get("host_country"),
            squad_adj_a=float(adjustments.get(team_a, 1.0)),
            squad_adj_b=float(adjustments.get(team_b, 1.0)),
        )
        most_likely_score = pred.most_likely_score_text
        expected_winner = _expected_winner(most_likely_score, team_a, team_b)
        recommended_score, recommended_reason = choose_recommended_score(
            pred.scoreline_probs,
            most_likely_score,
            expected_winner,
            team_a,
            team_b,
            pred.lambda_a,
            pred.lambda_b,
        )
        rows.append(
            {
                "match_id": match["match_id"],
                "date": match["date"],
                "group": match["group"],
                "team_a": team_a,
                "team_b": team_b,
                "expected_goals_team_a": pred.lambda_a,
                "expected_goals_team_b": pred.lambda_b,
                "prob_team_a_win": pred.prob_a_win,
                "prob_draw": pred.prob_draw,
                "prob_team_b_win": pred.prob_b_win,
                "most_likely_score": most_likely_score,
                "recommended_score": recommended_score,
                "recommended_score_reason": recommended_reason,
                "expected_winner": expected_winner,
                "team_a_adjustment": float(adjustments.get(team_a, 1.0)),
                "team_b_adjustment": float(adjustments.get(team_b, 1.0)),
            }
        )

    predictions = pd.DataFrame(rows, columns=CSV_COLUMNS)
    impact_path = root_path("outputs/squad_adjustment_impact.csv")
    _validate_impact_freshness(impact_path, paths, strict)
    impact = pd.read_csv(impact_path) if impact_path.exists() else pd.DataFrame()

    output_csv = root_path("outputs/group_stage_predictions_adjusted.csv")
    output_md = root_path("outputs/group_stage_predictions_adjusted.md")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_csv, index=False, encoding="utf-8")
    output_md.write_text(_build_markdown(predictions, impact) + "\n", encoding="utf-8")
    return predictions, impact


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export adjusted group-stage predictions.")
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML.")
    parser.add_argument("--strict", action="store_true", help="Treat stale impact warnings as errors.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        predictions, impact = export_adjusted_group_results(config_path=args.config, strict=args.strict)
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    score_changes = _winner_change_frame(impact)
    winner_changed = 0
    if not score_changes.empty:
        winner_changed = int(
            (score_changes["expected_winner_base"] != score_changes["expected_winner_adjusted"]).sum()
        )

    print(f"partidos exportados: {len(predictions)}")
    print(f"recommended_score difiere del modal: {int((predictions['recommended_score'] != predictions['most_likely_score']).sum())}")
    print(f"cambios de marcador: {len(score_changes)}")
    print(f"cambios de ganador esperado: {winner_changed}")
    print(f"CSV: {root_path('outputs/group_stage_predictions_adjusted.csv')}")
    print(f"Markdown: {root_path('outputs/group_stage_predictions_adjusted.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
