from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import poisson

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import root_path
from src.features.historical_pre_match import validate_no_leakage


INPUT_CSV = "data/processed/historical_prematch_features.csv"
REPORT_OUTPUT = "outputs/heldout_prematch_calibration_report.md"
SUMMARY_OUTPUT = "outputs/heldout_prematch_calibration_summary.csv"
BUCKETS_OUTPUT = "outputs/heldout_prematch_calibration_calibration_buckets.csv"
SCORELINES_OUTPUT = "outputs/heldout_prematch_calibration_scorelines.csv"

OUTCOMES = ["team_a_win", "draw", "team_b_win"]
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
FEATURE_COLUMNS = [
    "delta_form_points_last_5",
    "delta_form_points_last_10",
    "delta_form_points_last_20",
    "delta_goal_diff_last_5",
    "delta_goal_diff_last_10",
    "delta_goal_diff_last_20",
    "delta_avg_goals_for_last_5",
    "delta_avg_goals_for_last_10",
    "delta_avg_goals_for_last_20",
    "delta_avg_goals_against_last_5",
    "delta_avg_goals_against_last_10",
    "delta_avg_goals_against_last_20",
    "delta_clean_sheet_rate_last_5",
    "delta_clean_sheet_rate_last_10",
    "delta_clean_sheet_rate_last_20",
    "delta_btts_rate_last_5",
    "delta_btts_rate_last_10",
    "delta_btts_rate_last_20",
    "h2h_matches_before",
    "h2h_goal_diff_before",
    "h2h_points_team_a_before",
    "h2h_points_team_b_before",
    "neutral",
    "home_advantage",
]


def _probability_frame(probs: pd.DataFrame, eps: float = 1e-12) -> pd.DataFrame:
    frame = probs[OUTCOMES].astype(float).clip(lower=eps, upper=1.0)
    return frame.div(frame.sum(axis=1), axis=0)


def log_loss_wdl(probs: pd.DataFrame, actual: pd.Series, eps: float = 1e-12) -> float:
    if len(probs) == 0:
        return float("nan")
    actual = actual.reset_index(drop=True)
    frame = probs[OUTCOMES].astype(float).clip(lower=eps, upper=1.0 - eps).reset_index(drop=True)
    actual_probs = [float(frame.iloc[index][outcome]) for index, outcome in enumerate(actual)]
    return float(-np.mean(np.log(actual_probs)))


def brier_score_wdl(probs: pd.DataFrame, actual: pd.Series) -> float:
    if len(probs) == 0:
        return float("nan")
    frame = _probability_frame(probs).reset_index(drop=True)
    actual = actual.reset_index(drop=True)
    total = 0.0
    for index, outcome in enumerate(actual):
        for column in OUTCOMES:
            target = 1.0 if outcome == column else 0.0
            total += (float(frame.iloc[index][column]) - target) ** 2
    return float(total / len(actual))


def softmax_probabilities(
    strength_scores: pd.Series,
    priors: dict[str, float],
    beta: float,
    draw_penalty: float,
) -> pd.DataFrame:
    scores = pd.to_numeric(strength_scores, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    logits = np.column_stack(
        [
            np.log(float(priors["team_a_win"])) + float(beta) * scores,
            np.log(float(priors["draw"])) - float(draw_penalty) * np.abs(scores),
            np.log(float(priors["team_b_win"])) - float(beta) * scores,
        ]
    )
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    values = exp_values / exp_values.sum(axis=1, keepdims=True)
    return pd.DataFrame(values, columns=OUTCOMES)


def calibration_buckets(predictions: pd.DataFrame, model: str) -> pd.DataFrame:
    if predictions.empty:
        return pd.DataFrame()
    frame = predictions.copy().reset_index(drop=True)
    frame[OUTCOMES] = _probability_frame(frame)
    frame["favorite_side"] = np.where(frame["team_a_win"] >= frame["team_b_win"], "team_a", "team_b")
    frame["favorite_prob"] = np.where(
        frame["favorite_side"] == "team_a",
        frame["team_a_win"],
        frame["team_b_win"],
    )
    frame["favorite_won"] = np.where(
        frame["favorite_side"] == "team_a",
        frame["actual_result"] == "team_a_win",
        frame["actual_result"] == "team_b_win",
    )
    bins = [0.0, 0.45, 0.55, 0.65, 0.75, 0.85, 1.01]
    labels = ["<=0.45", "0.45-0.55", "0.55-0.65", "0.65-0.75", "0.75-0.85", "0.85+"]
    frame["favorite_prob_bucket"] = pd.cut(
        frame["favorite_prob"],
        bins=bins,
        labels=labels,
        include_lowest=True,
        right=False,
    )
    rows = []
    for bucket, group in frame.groupby("favorite_prob_bucket", observed=True):
        rows.append(
            {
                "model": model,
                "favorite_prob_bucket": str(bucket),
                "matches": int(len(group)),
                "avg_favorite_prob": round(float(group["favorite_prob"].mean()), 4),
                "favorite_win_rate": round(float(group["favorite_won"].mean() * 100.0), 2),
            }
        )
    return pd.DataFrame(rows)


def confusion_matrix_wdl(probs: pd.DataFrame, actual: pd.Series) -> pd.DataFrame:
    predicted = _probability_frame(probs).idxmax(axis=1)
    matrix = pd.crosstab(
        actual.reset_index(drop=True),
        predicted.reset_index(drop=True),
        rownames=["actual"],
        colnames=["predicted"],
    )
    return matrix.reindex(index=OUTCOMES, columns=OUTCOMES, fill_value=0).reset_index()


def parse_scoreline(score: str) -> tuple[int, int]:
    goals_a, goals_b = str(score).split("-", maxsplit=1)
    return int(goals_a), int(goals_b)


def scoreline_family(score: str) -> str:
    goals_a, goals_b = parse_scoreline(score)
    low = min(goals_a, goals_b)
    high = max(goals_a, goals_b)
    if goals_a == goals_b:
        family = f"{goals_a}-{goals_b}"
    else:
        family = f"{high}-{low}/{low}-{high}"
    return family if family in SCORELINE_FAMILIES else "other"


def _score_has_clean_sheet(score: str) -> bool:
    goals_a, goals_b = parse_scoreline(score)
    return goals_a == 0 or goals_b == 0


def _score_is_btts(score: str) -> bool:
    goals_a, goals_b = parse_scoreline(score)
    return goals_a > 0 and goals_b > 0


def _total_goals_bucket(score: str) -> str:
    goals_a, goals_b = parse_scoreline(score)
    total = goals_a + goals_b
    return "4+" if total >= 4 else str(total)


def _safe_numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame:
        return pd.Series(0.0, index=frame.index)
    return pd.to_numeric(frame[column], errors="coerce").fillna(0.0)


def _raw_strength_score(frame: pd.DataFrame) -> pd.Series:
    h2h_points_delta = _safe_numeric(frame, "h2h_points_team_a_before") - _safe_numeric(
        frame,
        "h2h_points_team_b_before",
    )
    home_bonus = frame["home_advantage"].astype(bool).astype(float) if "home_advantage" in frame else 0.0
    return (
        0.08 * _safe_numeric(frame, "delta_form_points_last_5")
        + 0.10 * _safe_numeric(frame, "delta_form_points_last_10")
        + 0.04 * _safe_numeric(frame, "delta_form_points_last_20")
        + 0.05 * _safe_numeric(frame, "delta_goal_diff_last_5")
        + 0.08 * _safe_numeric(frame, "delta_goal_diff_last_10")
        + 0.03 * _safe_numeric(frame, "delta_goal_diff_last_20")
        + 0.30 * _safe_numeric(frame, "delta_avg_goals_for_last_10")
        - 0.30 * _safe_numeric(frame, "delta_avg_goals_against_last_10")
        + 0.35 * _safe_numeric(frame, "delta_clean_sheet_rate_last_10")
        + 0.04 * _safe_numeric(frame, "h2h_goal_diff_before")
        + 0.03 * h2h_points_delta
        + 0.22 * home_bonus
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


def _global_base_rate(frame: pd.DataFrame, priors: dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame([{outcome: priors[outcome] for outcome in OUTCOMES} for _ in range(len(frame))])


def _fit_tuned_softmax(train: pd.DataFrame) -> dict[str, float]:
    priors = _class_priors(train)
    train_raw = _raw_strength_score(train)
    train_z = _standardize(train_raw, train_raw)
    best = {"beta": 0.0, "draw_penalty": 0.0, "train_log_loss": float("inf")}
    for beta in np.linspace(0.0, 1.6, 17):
        for draw_penalty in [0.0, 0.1, 0.2, 0.35, 0.5, 0.7]:
            probs = softmax_probabilities(train_z, priors, float(beta), float(draw_penalty))
            score = log_loss_wdl(probs, train["actual_result"].reset_index(drop=True))
            if score < best["train_log_loss"]:
                best = {
                    "beta": round(float(beta), 4),
                    "draw_penalty": round(float(draw_penalty), 4),
                    "train_log_loss": round(float(score), 6),
                }
    return best


def _logistic_regression_probs(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame | None, str]:
    try:
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except Exception as exc:  # pragma: no cover - depends on optional environment
        return None, f"skipped: sklearn unavailable ({exc})"

    columns = [column for column in FEATURE_COLUMNS if column in train.columns]
    if not columns:
        return None, "skipped: no feature columns available"

    x_train = train[columns].copy()
    x_test = test[columns].copy()
    for column in ["neutral", "home_advantage"]:
        if column in x_train:
            x_train[column] = x_train[column].astype(bool).astype(float)
            x_test[column] = x_test[column].astype(bool).astype(float)

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    )
    model.fit(x_train, train["actual_result"])
    raw = model.predict_proba(x_test)
    result = pd.DataFrame(0.0, index=range(len(test)), columns=OUTCOMES)
    for index, class_name in enumerate(model.classes_):
        if class_name in result:
            result[class_name] = raw[:, index]
    return _probability_frame(result), "evaluated"


def _value_or_fallback(row: pd.Series, columns: list[str], fallback: float) -> float:
    for column in columns:
        value = pd.to_numeric(pd.Series([row.get(column, np.nan)]), errors="coerce").iloc[0]
        if pd.notna(value) and float(value) > 0:
            return float(value)
    return float(fallback)


def _poisson_match(lambda_a: float, lambda_b: float, max_goals: int = 8) -> dict[str, Any]:
    goals = np.arange(max_goals + 1)
    probs_a = poisson.pmf(goals, lambda_a)
    probs_b = poisson.pmf(goals, lambda_b)
    matrix = np.outer(probs_a, probs_b)
    matrix = matrix / matrix.sum()
    prob_a = float(np.tril(matrix, k=-1).sum())
    prob_draw = float(np.trace(matrix))
    prob_b = float(np.triu(matrix, k=1).sum())
    best = np.unravel_index(np.argmax(matrix), matrix.shape)
    return {
        "team_a_win": prob_a,
        "draw": prob_draw,
        "team_b_win": prob_b,
        "modal_score": f"{int(best[0])}-{int(best[1])}",
        "lambda_a": float(lambda_a),
        "lambda_b": float(lambda_b),
    }


def _poisson_proxy_from_prematch(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    actual_totals = train["actual_score"].astype(str).map(lambda score: sum(parse_scoreline(score)))
    fallback_team_goals = float(actual_totals.mean() / 2.0) if len(actual_totals) else 1.2
    rows = []
    for _, row in test.iterrows():
        a_for = _value_or_fallback(
            row,
            ["team_a_avg_goals_for_last_10", "team_a_avg_goals_for_last_20", "team_a_avg_goals_for_last_3_years"],
            fallback_team_goals,
        )
        a_against = _value_or_fallback(
            row,
            [
                "team_a_avg_goals_against_last_10",
                "team_a_avg_goals_against_last_20",
                "team_a_avg_goals_against_last_3_years",
            ],
            fallback_team_goals,
        )
        b_for = _value_or_fallback(
            row,
            ["team_b_avg_goals_for_last_10", "team_b_avg_goals_for_last_20", "team_b_avg_goals_for_last_3_years"],
            fallback_team_goals,
        )
        b_against = _value_or_fallback(
            row,
            [
                "team_b_avg_goals_against_last_10",
                "team_b_avg_goals_against_last_20",
                "team_b_avg_goals_against_last_3_years",
            ],
            fallback_team_goals,
        )
        lambda_a = 0.50 * a_for + 0.50 * b_against
        lambda_b = 0.50 * b_for + 0.50 * a_against
        if bool(row.get("home_advantage", False)):
            lambda_a *= 1.08
            lambda_b *= 0.97
        rows.append(_poisson_match(float(np.clip(lambda_a, 0.15, 5.0)), float(np.clip(lambda_b, 0.15, 5.0))))
    return pd.DataFrame(rows)


def _evaluate_model(
    model: str,
    probs: pd.DataFrame,
    actual: pd.Series,
    train: pd.DataFrame,
    test: pd.DataFrame,
    status: str = "evaluated",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if status != "evaluated":
        return {
            "model": model,
            "status": status,
            "train_matches": int(len(train)),
            "test_matches": int(len(test)),
            "log_loss": float("nan"),
            "brier": float("nan"),
            "accuracy": float("nan"),
        }

    frame = _probability_frame(probs)
    predicted = frame.idxmax(axis=1).reset_index(drop=True)
    actual = actual.reset_index(drop=True)
    favorite_prob = frame[["team_a_win", "team_b_win"]].max(axis=1)
    favorite_side = np.where(frame["team_a_win"] >= frame["team_b_win"], "team_a", "team_b")
    underdog_outcome = np.where(favorite_side == "team_a", "team_b_win", "team_a_win")
    real_underdog_win = actual.to_numpy() == underdog_outcome
    predicted_underdog_prob = frame[["team_a_win", "team_b_win"]].min(axis=1)

    row = {
        "model": model,
        "status": status,
        "train_matches": int(len(train)),
        "test_matches": int(len(test)),
        "train_start": train["date"].min().strftime("%Y-%m-%d"),
        "train_end": train["date"].max().strftime("%Y-%m-%d"),
        "test_start": test["date"].min().strftime("%Y-%m-%d"),
        "test_end": test["date"].max().strftime("%Y-%m-%d"),
        "log_loss": round(log_loss_wdl(frame, actual), 6),
        "brier": round(brier_score_wdl(frame, actual), 6),
        "accuracy": round(float((predicted == actual).mean() * 100.0), 2),
        "avg_predicted_draw_probability": round(float(frame["draw"].mean()), 4),
        "avg_favorite_probability": round(float(favorite_prob.mean()), 4),
        "avg_predicted_underdog_win_probability": round(float(predicted_underdog_prob.mean()), 4),
        "real_underdog_win_rate": round(float(real_underdog_win.mean() * 100.0), 2),
        "pred_team_a_win_pct": round(float((predicted == "team_a_win").mean() * 100.0), 2),
        "pred_draw_pct": round(float((predicted == "draw").mean() * 100.0), 2),
        "pred_team_b_win_pct": round(float((predicted == "team_b_win").mean() * 100.0), 2),
    }
    if "modal_score" in probs:
        modal = probs["modal_score"].astype(str)
        row.update(_scoreline_metrics(modal, prefix="modal"))
    if extra:
        row.update(extra)
    return row


def _scoreline_metrics(scores: pd.Series, prefix: str) -> dict[str, Any]:
    scores = scores.dropna().astype(str)
    if scores.empty:
        return {
            f"{prefix}_avg_goals": float("nan"),
            f"{prefix}_clean_sheet_pct": float("nan"),
            f"{prefix}_btts_pct": float("nan"),
        }
    totals = scores.map(lambda score: sum(parse_scoreline(score)))
    return {
        f"{prefix}_avg_goals": round(float(totals.mean()), 4),
        f"{prefix}_clean_sheet_pct": round(float(scores.map(_score_has_clean_sheet).mean() * 100.0), 2),
        f"{prefix}_btts_pct": round(float(scores.map(_score_is_btts).mean() * 100.0), 2),
    }


def _scoreline_distribution(
    scores: pd.Series,
    model: str,
    source_type: str,
) -> list[dict[str, Any]]:
    scores = scores.dropna().astype(str)
    matches = int(len(scores))
    rows: list[dict[str, Any]] = []
    family_counts = scores.map(scoreline_family).value_counts().to_dict()
    for family in SCORELINE_FAMILIES:
        count = int(family_counts.get(family, 0))
        rows.append(
            {
                "model": model,
                "source_type": source_type,
                "distribution_type": "scoreline_family",
                "bucket": family,
                "matches": matches,
                "count": count,
                "pct": round((count / matches * 100.0) if matches else 0.0, 2),
            }
        )
    goal_counts = scores.map(_total_goals_bucket).value_counts().to_dict()
    for bucket in ["0", "1", "2", "3", "4+"]:
        count = int(goal_counts.get(bucket, 0))
        rows.append(
            {
                "model": model,
                "source_type": source_type,
                "distribution_type": "total_goals",
                "bucket": bucket,
                "matches": matches,
                "count": count,
                "pct": round((count / matches * 100.0) if matches else 0.0, 2),
            }
        )
    return rows


def _prepare_data(input_csv: str) -> pd.DataFrame:
    data = pd.read_csv(root_path(input_csv))
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data = data.dropna(subset=["date", "actual_result", "actual_score"]).copy()
    if "history_sufficient" in data:
        data = data[data["history_sufficient"].astype(bool)].copy()
    return data.sort_values(["date", "match_id"]).reset_index(drop=True)


def _train_test_split(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = data[data["date"] <= pd.Timestamp("2017-12-31")].copy()
    test = data[data["date"] >= pd.Timestamp("2018-01-01")].copy()
    if train.empty or test.empty:
        raise ValueError("Not enough data for train <= 2017-12-31 and test >= 2018-01-01.")
    return train, test


def _model_predictions(train: pd.DataFrame, test: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], dict[str, str], dict[str, dict[str, Any]]]:
    priors = _class_priors(train)
    train_raw = _raw_strength_score(train)
    test_raw = _raw_strength_score(test)
    test_z = _standardize(train_raw, test_raw)
    tuned = _fit_tuned_softmax(train)

    predictions = {
        "global_base_rate": _global_base_rate(test, priors),
        "form_softmax": softmax_probabilities(test_z, priors, beta=0.5, draw_penalty=0.15),
        "tuned_form_softmax": softmax_probabilities(test_z, priors, tuned["beta"], tuned["draw_penalty"]),
        "poisson_proxy_from_prematch": _poisson_proxy_from_prematch(train, test),
    }
    statuses = {model: "evaluated" for model in predictions}
    extras = {
        "form_softmax": {"beta": 0.5, "draw_penalty": 0.15},
        "tuned_form_softmax": tuned,
    }
    logistic_probs, logistic_status = _logistic_regression_probs(train, test)
    if logistic_probs is not None:
        predictions["logistic_regression"] = logistic_probs
        statuses["logistic_regression"] = "evaluated"
    else:
        predictions["logistic_regression"] = pd.DataFrame(columns=OUTCOMES)
        statuses["logistic_regression"] = logistic_status
    return predictions, statuses, extras


def _walk_forward_summary(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for year in sorted(data.loc[data["date"].dt.year >= 2018, "date"].dt.year.unique()):
        train = data[data["date"].dt.year < year].copy()
        test = data[data["date"].dt.year == year].copy()
        if train.empty or test.empty:
            continue
        priors = _class_priors(train)
        train_raw = _raw_strength_score(train)
        test_z = _standardize(train_raw, _raw_strength_score(test))
        tuned = _fit_tuned_softmax(train)
        probs = softmax_probabilities(test_z, priors, tuned["beta"], tuned["draw_penalty"])
        rows.append(
            {
                "year": int(year),
                "model": "tuned_form_softmax",
                "train_matches": int(len(train)),
                "test_matches": int(len(test)),
                "log_loss": round(log_loss_wdl(probs, test["actual_result"].reset_index(drop=True)), 6),
                "brier": round(brier_score_wdl(probs, test["actual_result"].reset_index(drop=True)), 6),
            }
        )
    return pd.DataFrame(rows)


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


def _recommendation(summary: pd.DataFrame) -> str:
    evaluated = summary[summary["status"] == "evaluated"].copy()
    if evaluated.empty:
        return "No production change is recommended; no diagnostic model produced metrics."
    best_log = evaluated.sort_values(["log_loss", "brier"]).iloc[0]
    best_dist = evaluated.dropna(subset=["modal_clean_sheet_pct"]) if "modal_clean_sheet_pct" in evaluated else pd.DataFrame()
    lines = [
        "No production change is recommended yet.",
        f"The best no-leakage predictive diagnostic is {best_log['model']} by log loss.",
        "These models intentionally exclude current market value, current Elo and current FIFA snapshots, so they are useful as calibration evidence but not a drop-in production replacement.",
    ]
    if not best_dist.empty:
        poisson_row = best_dist[best_dist["model"] == "poisson_proxy_from_prematch"]
        if not poisson_row.empty:
            row = poisson_row.iloc[0]
            lines.append(
                "The Poisson proxy should be read as a scoreline-shape diagnostic: "
                f"modal clean sheets {row.get('modal_clean_sheet_pct')}%, BTTS {row.get('modal_btts_pct')}%."
            )
    return " ".join(lines)


def _write_report(
    data: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    summary: pd.DataFrame,
    buckets: pd.DataFrame,
    scorelines: pd.DataFrame,
    confusion: dict[str, pd.DataFrame],
    leakage: dict[str, Any],
    walk_forward: pd.DataFrame,
) -> None:
    evaluated = summary[summary["status"] == "evaluated"].copy()
    best_log = evaluated.sort_values(["log_loss", "brier"]).iloc[0]
    best_brier = evaluated.sort_values(["brier", "log_loss"]).iloc[0]
    best_accuracy = evaluated.sort_values(["accuracy", "log_loss"], ascending=[False, True]).iloc[0]
    previous_baseline = root_path("outputs/prematch_calibration_metrics.csv")
    previous_text = "_Previous baseline file not found._"
    if previous_baseline.exists():
        previous = pd.read_csv(previous_baseline)
        previous_text = _markdown_table(previous[["model", "log_loss", "brier", "accuracy", "test_matches"]])

    scoreline_view = scorelines[
        (scorelines["distribution_type"] == "scoreline_family")
        & (scorelines["model"].isin(["actual_test", "poisson_proxy_from_prematch"]))
    ]

    report = "\n\n".join(
        [
            "# Held-out Prematch Calibration Report",
            "## Executive Summary\n"
            + "\n".join(
                [
                    f"- Leakage status: `{'no_leakage_detected' if not leakage['leakage_found'] else 'leakage_detected'}`.",
                    f"- Dataset rows used: {len(data)}.",
                    f"- Train: {train['date'].min().date()} to {train['date'].max().date()} ({len(train)} matches).",
                    f"- Test: {test['date'].min().date()} to {test['date'].max().date()} ({len(test)} matches).",
                    f"- Best log loss: `{best_log['model']}` ({best_log['log_loss']}).",
                    f"- Best Brier: `{best_brier['model']}` ({best_brier['brier']}).",
                    f"- Best accuracy: `{best_accuracy['model']}` ({best_accuracy['accuracy']}%).",
                    f"- Recommendation: {_recommendation(summary)}",
                ]
            ),
            "## Models Evaluated\n"
            + "\n".join(
                [
                    "- `global_base_rate`: W/D/L rates from train.",
                    "- `form_softmax`: fixed softmax from pre-match form deltas.",
                    "- `tuned_form_softmax`: train-only tuning of softmax slope and draw penalty.",
                    "- `logistic_regression`: optional sklearn diagnostic if available.",
                    "- `poisson_proxy_from_prematch`: lambdas from prior goals for/against only; does not use the production Poisson model.",
                ]
            ),
            "## Ranking by Log Loss\n"
            + _markdown_table(evaluated.sort_values(["log_loss", "brier"]), limit=20),
            "## Ranking by Brier\n"
            + _markdown_table(evaluated.sort_values(["brier", "log_loss"]), limit=20),
            "## Ranking by Accuracy\n"
            + _markdown_table(evaluated.sort_values(["accuracy", "log_loss"], ascending=[False, True]), limit=20),
            "## Skipped Models\n"
            + _markdown_table(summary[summary["status"] != "evaluated"][["model", "status"]]),
            "## Calibration Buckets\n" + _markdown_table(buckets, limit=60),
            "## Scoreline Distribution\n" + _markdown_table(scoreline_view, limit=40),
            "## Confusion Matrix: Best Log Loss Model\n" + _markdown_table(confusion[str(best_log["model"])]),
            "## Comparison Against Previous Prematch Baseline\n" + previous_text,
            "## Walk-forward Check\n"
            + (
                _markdown_table(walk_forward)
                if not walk_forward.empty
                else "Walk-forward was not run. Use `--walk-forward` for yearly tuned_form_softmax diagnostics."
            ),
            "## Methodological Notes\n"
            + "\n".join(
                [
                    "- Current Elo, FIFA, market value, squad quality and recommended_score are not used.",
                    "- If a no-market model remains competitive, that is evidence to investigate double counting before changing production.",
                    "- If scoreline distribution improves while log loss worsens, treat it as a reporting/scoreline-selection tradeoff, not an automatic parameter change.",
                ]
            ),
            "## Next Steps\n"
            + "\n".join(
                [
                    "- Compare production 2026 scenario candidates against these no-leakage benchmarks.",
                    "- Add a 2026 feature bridge only after deciding which pre-match signals map cleanly to the current fixture.",
                    "- Keep production unchanged until predictive and distribution metrics point to the same parameter direction.",
                ]
            ),
        ]
    )
    destination = root_path(REPORT_OUTPUT)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(report + "\n", encoding="utf-8")


def run_calibration(input_csv: str = INPUT_CSV, run_walk_forward: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data = _prepare_data(input_csv)
    train, test = _train_test_split(data)
    leakage = validate_no_leakage(data)
    predictions, statuses, extras = _model_predictions(train, test)
    actual = test["actual_result"].reset_index(drop=True)

    summary_rows = []
    bucket_rows = []
    scoreline_rows = _scoreline_distribution(test["actual_score"], "actual_test", "actual")
    confusion: dict[str, pd.DataFrame] = {}

    actual_metrics = _scoreline_metrics(test["actual_score"].astype(str), prefix="actual")
    for model, probs in predictions.items():
        extra = extras.get(model, {})
        summary = _evaluate_model(model, probs, actual, train, test, status=statuses[model], extra=extra)
        summary.update(actual_metrics)
        summary["leakage_status"] = "no_leakage_detected" if not leakage["leakage_found"] else "leakage_detected"
        summary_rows.append(summary)
        if statuses[model] == "evaluated":
            pred_for_buckets = _probability_frame(probs).copy()
            pred_for_buckets["actual_result"] = actual
            bucket_rows.extend(calibration_buckets(pred_for_buckets, model).to_dict(orient="records"))
            confusion[model] = confusion_matrix_wdl(probs, actual)
            if "modal_score" in probs:
                scoreline_rows.extend(_scoreline_distribution(probs["modal_score"], model, "predicted_modal"))

    summary_df = pd.DataFrame(summary_rows)
    buckets_df = pd.DataFrame(bucket_rows)
    scorelines_df = pd.DataFrame(scoreline_rows)
    walk_forward = _walk_forward_summary(data) if run_walk_forward else pd.DataFrame()

    summary_df.to_csv(root_path(SUMMARY_OUTPUT), index=False, encoding="utf-8")
    buckets_df.to_csv(root_path(BUCKETS_OUTPUT), index=False, encoding="utf-8")
    scorelines_df.to_csv(root_path(SCORELINES_OUTPUT), index=False, encoding="utf-8")
    _write_report(data, train, test, summary_df, buckets_df, scorelines_df, confusion, leakage, walk_forward)
    return summary_df, buckets_df, scorelines_df


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run no-leakage held-out calibration from pre-match features.")
    parser.add_argument("--input", default=INPUT_CSV, help="Path to historical pre-match features CSV.")
    parser.add_argument("--walk-forward", action="store_true", help="Run simple yearly tuned_form_softmax walk-forward.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary, buckets, scorelines = run_calibration(args.input, run_walk_forward=args.walk_forward)
    evaluated = summary[summary["status"] == "evaluated"].copy()
    best_log = evaluated.sort_values(["log_loss", "brier"]).iloc[0]
    best_brier = evaluated.sort_values(["brier", "log_loss"]).iloc[0]
    best_accuracy = evaluated.sort_values(["accuracy", "log_loss"], ascending=[False, True]).iloc[0]
    leakage_status = str(summary["leakage_status"].dropna().iloc[0]) if "leakage_status" in summary else "unknown"
    print("Held-out prematch calibration generated.")
    print(f"Leakage status: {leakage_status}")
    print(f"Best log loss model: {best_log['model']} ({best_log['log_loss']})")
    print(f"Best Brier model: {best_brier['model']} ({best_brier['brier']})")
    print(f"Best accuracy model: {best_accuracy['model']} ({best_accuracy['accuracy']}%)")
    print("Production recommendation: no production change yet.")
    print(f"Summary rows: {len(summary)}")
    print(f"Calibration bucket rows: {len(buckets)}")
    print(f"Scoreline rows: {len(scorelines)}")
    print(f"CSV: {root_path(SUMMARY_OUTPUT)}")
    print(f"CSV: {root_path(BUCKETS_OUTPUT)}")
    print(f"CSV: {root_path(SCORELINES_OUTPUT)}")
    print(f"Markdown: {root_path(REPORT_OUTPUT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
