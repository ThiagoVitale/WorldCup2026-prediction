from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ensure_parent
from src.features.match_importance import importance_weight, tournament_category
from src.features.recency_weights import recency_weight
from src.teams import (
    GROUPS,
    tournament_teams,
    CONFEDERATION_BY_TEAM,
    CONFEDERATION_ATTACK_PRIOR,
    CONFEDERATION_DEFENSE_PRIOR,
)


@dataclass(frozen=True)
class StrengthOutputs:
    matches: pd.DataFrame
    teams: pd.DataFrame
    global_goals_per_team: float


def clean_matches(results: pd.DataFrame, config: dict) -> pd.DataFrame:
    model_cfg = config["model"]
    data_cfg = config["data"]
    start = pd.Timestamp(data_cfg["training_start"])
    end = pd.Timestamp(data_cfg["training_end"])

    df = results.copy()
    df = df.dropna(subset=["date", "home_score", "away_score"])
    df = df[(df["date"] >= start) & (df["date"] <= end)].copy()
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    df["category"] = df["tournament"].map(tournament_category)
    df["recency_weight"] = recency_weight(
        df["date"],
        as_of=config["project"]["prediction_date"],
        half_life_days=float(model_cfg["recency_half_life_days"]),
    )
    df["importance_weight"] = df["tournament"].map(
        lambda x: importance_weight(x, model_cfg["match_weights"])
    )
    df["sample_weight"] = df["recency_weight"] * df["importance_weight"]
    return df.sort_values("date").reset_index(drop=True)


def _long_team_matches(matches: pd.DataFrame) -> pd.DataFrame:
    home = pd.DataFrame(
        {
            "date": matches["date"],
            "team": matches["home_team"],
            "opponent": matches["away_team"],
            "goals_for": matches["home_score"],
            "goals_against": matches["away_score"],
            "is_home": ~matches["neutral"],
            "weight": matches["sample_weight"],
        }
    )
    away = pd.DataFrame(
        {
            "date": matches["date"],
            "team": matches["away_team"],
            "opponent": matches["home_team"],
            "goals_for": matches["away_score"],
            "goals_against": matches["home_score"],
            "is_home": False,
            "weight": matches["sample_weight"],
        }
    )
    long_df = pd.concat([home, away], ignore_index=True)
    long_df["points"] = np.select(
        [
            long_df["goals_for"] > long_df["goals_against"],
            long_df["goals_for"] == long_df["goals_against"],
        ],
        [3, 1],
        default=0,
    )
    return long_df


def _weighted_average(values: pd.Series, weights: pd.Series, default: float) -> float:
    total_weight = float(weights.sum())
    if total_weight <= 0:
        return default
    return float(np.average(values, weights=weights))


def _recent_form(long_df: pd.DataFrame, recent_matches: int, gd_scale: float) -> pd.DataFrame:
    rows = []
    for team, group in long_df.sort_values("date").groupby("team"):
        last = group.tail(recent_matches)
        if last.empty:
            continue
        ppg = float(last["points"].mean() / 3.0)
        gd = float((last["goals_for"] - last["goals_against"]).mean())
        form = (ppg - 0.5) + np.tanh(gd / gd_scale) * 0.5
        rows.append(
            {
                "team": team,
                "recent_points_per_match": float(last["points"].mean()),
                "recent_goal_diff_per_match": gd,
                "recent_form_score": float(form),
            }
        )
    return pd.DataFrame(rows)


def _iterative_attack_defense(
    long_df: pd.DataFrame,
    global_goals: float,
    min_matches_for_full_weight: float,
    min_attack: float,
    max_attack: float,
    min_defense: float,
    max_defense: float,
    elo_by_team: dict[str, float] | None = None,
    elo_mean: float = 1500.0,
    confederation_attack_prior: dict[str, float] | None = None,
    confederation_defense_prior: dict[str, float] | None = None,
    team_confederation: dict[str, str] | None = None,
    n_iterations: int = 35,
) -> pd.DataFrame:
    teams = sorted(set(long_df["team"]).union(long_df["opponent"]))
    team_to_idx = {team: i for i, team in enumerate(teams)}
    team_idx = long_df["team"].map(team_to_idx).to_numpy()
    opponent_idx = long_df["opponent"].map(team_to_idx).to_numpy()
    goals_for = long_df["goals_for"].to_numpy(dtype=float)
    goals_against = long_df["goals_against"].to_numpy(dtype=float)
    weights = long_df["weight"].to_numpy(dtype=float)
    n_teams = len(teams)

    weighted_matches = np.bincount(team_idx, weights=weights, minlength=n_teams)
    shrink = np.clip(weighted_matches / min_matches_for_full_weight, 0.0, 1.0)

    if confederation_attack_prior and confederation_defense_prior and team_confederation:
        attack = np.array([
            confederation_attack_prior.get(team_confederation.get(team, "UEFA"), 1.0) for team in teams
        ])
        defense = np.array([
            confederation_defense_prior.get(team_confederation.get(team, "UEFA"), 1.0) for team in teams
        ])
    else:
        attack = np.ones(n_teams)
        defense = np.ones(n_teams)

    if elo_by_team is not None:
        opponent_names = long_df["opponent"].to_numpy()
        elo_scale = 400.0
        raw_elo_diff = (np.array([elo_by_team.get(opp, elo_mean) for opp in opponent_names]) - elo_mean) / elo_scale
        raw_elo_diff = np.clip(raw_elo_diff, -0.8, 0.8)
        opponent_quality_factor = np.exp(raw_elo_diff * 0.5)
        effective_weights = weights * opponent_quality_factor
    else:
        effective_weights = weights

    for _ in range(n_iterations):
        attack_den = np.bincount(
            team_idx,
            weights=effective_weights * global_goals * defense[opponent_idx],
            minlength=n_teams,
        )
        attack_num = np.bincount(team_idx, weights=effective_weights * goals_for, minlength=n_teams)
        raw_attack = np.divide(attack_num, attack_den, out=np.ones(n_teams), where=attack_den > 0)

        defense_den = np.bincount(
            team_idx,
            weights=effective_weights * global_goals * attack[opponent_idx],
            minlength=n_teams,
        )
        defense_num = np.bincount(team_idx, weights=effective_weights * goals_against, minlength=n_teams)
        raw_defense = np.divide(defense_num, defense_den, out=np.ones(n_teams), where=defense_den > 0)

        attack = np.clip(shrink * raw_attack + (1.0 - shrink), min_attack, max_attack)
        defense = np.clip(shrink * raw_defense + (1.0 - shrink), min_defense, max_defense)

        # Keep the international average anchored at one after each update.
        active = weighted_matches > 0
        attack_mean = np.average(attack[active], weights=weighted_matches[active])
        defense_mean = np.average(defense[active], weights=weighted_matches[active])
        attack = np.clip(attack / attack_mean, min_attack, max_attack)
        defense = np.clip(defense / defense_mean, min_defense, max_defense)

    return pd.DataFrame(
        {
            "team": teams,
            "attack_strength_adjusted": attack,
            "defense_weakness_adjusted": defense,
        }
    )


def build_team_strengths(
    matches: pd.DataFrame,
    elo: pd.DataFrame,
    fifa_rankings: pd.DataFrame,
    config: dict,
    processed_matches_path: str | Path | None = None,
    team_features_path: str | Path | None = None,
) -> StrengthOutputs:
    cleaned = clean_matches(matches, config)
    long_df = _long_team_matches(cleaned)

    global_goals = float(config["model"]["poisson"]["global_goal_prior"])
    min_matches = float(config["model"]["min_team_matches_for_full_weight"])
    strength_cfg = config["model"].get("team_strength", {})
    elo_dict = elo.set_index("team")["elo"].to_dict()
    elo_mean = float(elo["elo"].mean())

    adjusted_strengths = _iterative_attack_defense(
        long_df,
        global_goals,
        min_matches,
        min_attack=float(strength_cfg.get("min_attack", 0.55)),
        max_attack=float(strength_cfg.get("max_attack", 1.90)),
        min_defense=float(strength_cfg.get("min_defense_weakness", 0.45)),
        max_defense=float(strength_cfg.get("max_defense_weakness", 1.80)),
        elo_by_team=elo_dict if config["model"].get("team_strength", {}).get("use_opponent_quality", False) else None,
        elo_mean=elo_mean,
        confederation_attack_prior=CONFEDERATION_ATTACK_PRIOR,
        confederation_defense_prior=CONFEDERATION_DEFENSE_PRIOR,
        team_confederation=CONFEDERATION_BY_TEAM,
        n_iterations=int(strength_cfg.get("n_iterations", 35)),
    )

    rows = []
    for team in tournament_teams():
        team_rows = long_df[long_df["team"] == team]
        weight = team_rows["weight"]
        raw_matches = int(len(team_rows))
        gf = _weighted_average(team_rows["goals_for"], weight, global_goals)
        ga = _weighted_average(team_rows["goals_against"], weight, global_goals)
        rows.append(
            {
                "team": team,
                "group": next(g for g, teams in GROUPS.items() if team in teams),
                "raw_matches": raw_matches,
                "effective_weighted_matches": float(weight.sum()),
                "goals_for_per_match": gf,
                "goals_against_per_match": ga,
            }
        )

    team_df = pd.DataFrame(rows)
    team_df = team_df.merge(adjusted_strengths, on="team", how="left")
    team_df["attack_strength"] = team_df["attack_strength_adjusted"].fillna(1.0)
    team_df["defense_weakness"] = team_df["defense_weakness_adjusted"].fillna(1.0)
    team_df = team_df.drop(columns=["attack_strength_adjusted", "defense_weakness_adjusted"])
    form = _recent_form(
        long_df,
        int(config["model"]["recent_form_matches"]),
        float(config["model"]["recent_form_goal_diff_scale"]),
    )
    team_df = team_df.merge(form, on="team", how="left")
    team_df["recent_points_per_match"] = team_df["recent_points_per_match"].fillna(1.0)
    team_df["recent_goal_diff_per_match"] = team_df["recent_goal_diff_per_match"].fillna(0.0)
    team_df["recent_form_score"] = team_df["recent_form_score"].fillna(0.0)

    team_df = team_df.merge(elo[["team", "elo", "elo_rank", "date"]], on="team", how="left")
    team_df = team_df.rename(columns={"date": "elo_date"})
    team_df = team_df.merge(fifa_rankings[["team", "fifa_rank"]], on="team", how="left")
    team_df["elo"] = team_df["elo"].fillna(1500.0)
    team_df["elo_rank"] = team_df["elo_rank"].fillna(999).astype(int)
    team_df["fifa_rank"] = team_df["fifa_rank"].fillna(999).astype(int)
    team_df["global_goals_per_team"] = global_goals

    if processed_matches_path:
        destination = ensure_parent(processed_matches_path)
        cleaned.to_csv(destination, index=False, encoding="utf-8")
    if team_features_path:
        destination = ensure_parent(team_features_path)
        team_df.to_csv(destination, index=False, encoding="utf-8")

    return StrengthOutputs(matches=cleaned, teams=team_df, global_goals_per_team=global_goals)
