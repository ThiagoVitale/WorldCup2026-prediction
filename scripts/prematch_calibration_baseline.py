from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import root_path
from src.features.historical_pre_match import validate_no_leakage


INPUT_CSV = "data/processed/historical_prematch_features.csv"
REPORT_OUTPUT = "outputs/prematch_calibration_baseline_report.md"
METRICS_OUTPUT = "outputs/prematch_calibration_metrics.csv"
OUTCOMES = ["team_a_win", "draw", "team_b_win"]


def _clip_probabilities(probs: pd.DataFrame, eps: float = 1e-6) -> pd.DataFrame:
    clipped = probs[OUTCOMES].clip(lower=eps, upper=1.0)
    return clipped.div(clipped.sum(axis=1), axis=0)


def log_loss_wdl(probs: pd.DataFrame, actual: pd.Series, eps: float = 1e-6) -> float:
    clipped = _clip_probabilities(probs, eps=eps)
    actual_probs = [float(clipped.iloc[i][actual.iloc[i]]) for i in range(len(actual))]
    return float(-np.mean(np.log(actual_probs)))


def brier_score_wdl(probs: pd.DataFrame, actual: pd.Series) -> float:
    clipped = _clip_probabilities(probs)
    total = 0.0
    for i, outcome in enumerate(actual):
        for column in OUTCOMES:
            target = 1.0 if outcome == column else 0.0
            total += (float(clipped.iloc[i][column]) - target) ** 2
    return float(total / len(actual))


def _safe_numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame:
        return pd.Series(0.0, index=frame.index)
    return pd.to_numeric(frame[column], errors="coerce").fillna(0.0)


def _raw_strength_score(frame: pd.DataFrame) -> pd.Series:
    h2h_points_delta = _safe_numeric(frame, "h2h_points_team_a_before") - _safe_numeric(frame, "h2h_points_team_b_before")
    home_bonus = frame["home_advantage"].astype(bool).astype(float) if "home_advantage" in frame else 0.0
    return (
        0.10 * _safe_numeric(frame, "delta_form_points_last_10")
        + 0.08 * _safe_numeric(frame, "delta_goal_diff_last_10")
        + 0.35 * _safe_numeric(frame, "delta_avg_goals_for_last_10")
        - 0.35 * _safe_numeric(frame, "delta_avg_goals_against_last_10")
        + 0.45 * _safe_numeric(frame, "delta_clean_sheet_rate_last_10")
        + 0.04 * _safe_numeric(frame, "h2h_goal_diff_before")
        + 0.03 * h2h_points_delta
        + 0.25 * home_bonus
    )


def _standardize(train_scores: pd.Series, target_scores: pd.Series) -> pd.Series:
    mean = float(train_scores.mean())
    std = float(train_scores.std(ddof=0))
    if not math.isfinite(std) or std == 0.0:
        std = 1.0
    return (target_scores - mean) / std


def _class_priors(train: pd.DataFrame) -> dict[str, float]:
    counts = train["actual_result"].value_counts(normalize=True).to_dict()
    priors = {outcome: max(float(counts.get(outcome, 0.0)), 0.01) for outcome in OUTCOMES}
    total = sum(priors.values())
    return {outcome: priors[outcome] / total for outcome in OUTCOMES}


def _softmax_rows(logits: np.ndarray) -> pd.DataFrame:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    probs = exp_values / exp_values.sum(axis=1, keepdims=True)
    return pd.DataFrame(probs, columns=OUTCOMES)


def _predict_tuned_rule(z_scores: pd.Series, priors: dict[str, float], beta: float, draw_penalty: float) -> pd.DataFrame:
    z = z_scores.to_numpy(dtype=float)
    logits = np.column_stack(
        [
            np.log(priors["team_a_win"]) + beta * z,
            np.log(priors["draw"]) - draw_penalty * np.abs(z),
            np.log(priors["team_b_win"]) - beta * z,
        ]
    )
    return _softmax_rows(logits)


def _predict_global_prior(frame: pd.DataFrame, priors: dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame([{outcome: priors[outcome] for outcome in OUTCOMES} for _ in range(len(frame))])


def _predict_form_favorite(z_scores: pd.Series) -> pd.DataFrame:
    rows = []
    for value in z_scores:
        if value > 0.1:
            rows.append({"team_a_win": 0.50, "draw": 0.25, "team_b_win": 0.25})
        elif value < -0.1:
            rows.append({"team_a_win": 0.25, "draw": 0.25, "team_b_win": 0.50})
        else:
            rows.append({"team_a_win": 0.35, "draw": 0.30, "team_b_win": 0.35})
    return pd.DataFrame(rows)


def _predict_home_flag(frame: pd.DataFrame, priors: dict[str, float]) -> pd.DataFrame:
    rows = []
    for _, row in frame.iterrows():
        if bool(row.get("home_advantage", False)):
            rows.append({"team_a_win": 0.48, "draw": 0.27, "team_b_win": 0.25})
        else:
            rows.append({outcome: priors[outcome] for outcome in OUTCOMES})
    return pd.DataFrame(rows)


def _evaluate(
    model_name: str,
    probs: pd.DataFrame,
    actual: pd.Series,
    train: pd.DataFrame,
    test: pd.DataFrame,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    clipped = _clip_probabilities(probs)
    predicted = clipped.idxmax(axis=1)
    row: dict[str, Any] = {
        "model": model_name,
        "train_matches": int(len(train)),
        "test_matches": int(len(test)),
        "train_start": train["date"].min(),
        "train_end": train["date"].max(),
        "test_start": test["date"].min(),
        "test_end": test["date"].max(),
        "log_loss": round(log_loss_wdl(clipped, actual), 6),
        "brier": round(brier_score_wdl(clipped, actual), 6),
        "accuracy": round(float((predicted.reset_index(drop=True) == actual.reset_index(drop=True)).mean() * 100.0), 2),
        "pred_team_a_win_pct": round(float((predicted == "team_a_win").mean() * 100.0), 2),
        "pred_draw_pct": round(float((predicted == "draw").mean() * 100.0), 2),
        "pred_team_b_win_pct": round(float((predicted == "team_b_win").mean() * 100.0), 2),
    }
    if extra:
        row.update(extra)
    return row


def _confusion_matrix(probs: pd.DataFrame, actual: pd.Series) -> pd.DataFrame:
    predicted = _clip_probabilities(probs).idxmax(axis=1)
    matrix = pd.crosstab(actual.reset_index(drop=True), predicted.reset_index(drop=True), rownames=["actual"], colnames=["predicted"])
    return matrix.reindex(index=OUTCOMES, columns=OUTCOMES, fill_value=0).reset_index()


def _markdown_table(df: pd.DataFrame, columns: list[str] | None = None) -> str:
    if df.empty:
        return "_No data._"
    view = df[columns].copy() if columns else df.copy()
    header = "| " + " | ".join(view.columns) + " |"
    divider = "| " + " | ".join(["---"] * len(view.columns)) + " |"
    rows = ["| " + " | ".join(str(row[column]) for column in view.columns) + " |" for _, row in view.iterrows()]
    return "\n".join([header, divider, *rows])


def _fit_tuned_rule(train: pd.DataFrame) -> dict[str, float]:
    priors = _class_priors(train)
    train_raw = _raw_strength_score(train)
    train_z = _standardize(train_raw, train_raw)
    best = {"beta": 0.0, "draw_penalty": 0.0, "train_log_loss": float("inf")}
    for beta in np.linspace(0.0, 1.5, 16):
        for draw_penalty in [0.0, 0.1, 0.25, 0.4, 0.6]:
            probs = _predict_tuned_rule(train_z, priors, float(beta), float(draw_penalty))
            score = log_loss_wdl(probs, train["actual_result"].reset_index(drop=True))
            if score < best["train_log_loss"]:
                best = {
                    "beta": round(float(beta), 4),
                    "draw_penalty": round(float(draw_penalty), 4),
                    "train_log_loss": round(float(score), 6),
                }
    return best


def run_baseline(input_csv: str = INPUT_CSV) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    data = pd.read_csv(root_path(input_csv))
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data = data.dropna(subset=["date", "actual_result"]).copy()
    if "history_sufficient" in data:
        data = data[data["history_sufficient"].astype(bool)].copy()
    train = data[data["date"].dt.year <= 2017].copy()
    test = data[data["date"].dt.year >= 2018].copy()
    if train.empty or test.empty:
        raise ValueError("Not enough pre-match data for train <= 2017 and test >= 2018 split.")

    priors = _class_priors(train)
    train_raw = _raw_strength_score(train)
    test_raw = _raw_strength_score(test)
    train_z = _standardize(train_raw, train_raw)
    test_z = _standardize(train_raw, test_raw)
    tuned = _fit_tuned_rule(train)

    model_probs = {
        "tuned_form_softmax": _predict_tuned_rule(test_z, priors, tuned["beta"], tuned["draw_penalty"]),
        "global_class_prior": _predict_global_prior(test, priors),
        "form_favorite_rule": _predict_form_favorite(test_z),
        "home_flag_rule": _predict_home_flag(test, priors),
    }

    metrics = []
    confusion: dict[str, pd.DataFrame] = {}
    for model_name, probs in model_probs.items():
        extra = tuned if model_name == "tuned_form_softmax" else {}
        metrics.append(_evaluate(model_name, probs, test["actual_result"].reset_index(drop=True), train, test, extra=extra))
        confusion[model_name] = _confusion_matrix(probs, test["actual_result"].reset_index(drop=True))

    metrics_df = pd.DataFrame(metrics).sort_values(["log_loss", "brier"])
    metrics_df.to_csv(root_path(METRICS_OUTPUT), index=False, encoding="utf-8")
    _write_report(data, train, test, metrics_df, confusion, validate_no_leakage(data))
    return metrics_df, confusion


def _write_report(
    data: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    metrics: pd.DataFrame,
    confusion: dict[str, pd.DataFrame],
    leakage: dict[str, Any],
) -> None:
    best = metrics.iloc[0]
    report = "\n\n".join(
        [
            "# Pre-match Calibration Baseline Report",
            "## Executive Summary\n"
            + "\n".join(
                [
                    f"- Input rows: {len(data)}.",
                    f"- Train window: {train['date'].min().date()} to {train['date'].max().date()} ({len(train)} matches).",
                    f"- Test window: {test['date'].min().date()} to {test['date'].max().date()} ({len(test)} matches).",
                    f"- Best baseline by log loss: `{best['model']}`.",
                    f"- Best log loss: {best['log_loss']}; Brier: {best['brier']}; accuracy: {best['accuracy']}%.",
                    f"- Leakage found in feature dates: {leakage['leakage_found']}.",
                ]
            ),
            "## Metrics\n" + _markdown_table(metrics),
            "## Confusion Matrix: Tuned Form Softmax\n" + _markdown_table(confusion["tuned_form_softmax"]),
            "## Baselines\n"
            + "\n".join(
                [
                    "- `tuned_form_softmax`: simple temporal baseline using pre-match deltas, class priors, and train-only slope tuning.",
                    "- `global_class_prior`: train-set W/D/L distribution for every test match.",
                    "- `form_favorite_rule`: fixed probabilities assigned to the team with stronger pre-match form delta.",
                    "- `home_flag_rule`: fixed non-neutral home-team prior, otherwise global class prior.",
                ]
            ),
            "## Limitations\n"
            + "\n".join(
                [
                    "- This is a diagnostic baseline, not a replacement for the production Poisson model.",
                    "- It intentionally avoids current Elo, FIFA ranking, market value, squad quality, and recommended_score.",
                    "- It evaluates whether no-leakage historical features have signal before any production parameter change.",
                ]
            ),
        ]
    )
    destination = root_path(REPORT_OUTPUT)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(report + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate simple no-leakage pre-match calibration baselines.")
    parser.add_argument("--input", default=INPUT_CSV, help="Pre-match feature CSV.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    metrics, _ = run_baseline(args.input)
    best = metrics.iloc[0]
    print("Pre-match calibration baseline generated.")
    print(f"Best baseline: {best['model']}")
    print(f"Log loss: {best['log_loss']}")
    print(f"Brier: {best['brier']}")
    print(f"Accuracy: {best['accuracy']}%")
    print(f"CSV: {root_path(METRICS_OUTPUT)}")
    print(f"Markdown: {root_path(REPORT_OUTPUT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
