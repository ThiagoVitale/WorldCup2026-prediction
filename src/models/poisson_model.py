from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import poisson

from src.models.elo_model import host_elo_adjustment
from src.models.dixon_coles import dixon_coles_correction


@dataclass(frozen=True)
class MatchPrediction:
    lambda_a: float
    lambda_b: float
    prob_a_win: float
    prob_draw: float
    prob_b_win: float
    scoreline_probs: list[tuple[int, int, float]]


class PoissonGoalsModel:
    def __init__(self, team_features: pd.DataFrame, config: dict):
        self.config = config
        self.features = team_features.set_index("team").to_dict(orient="index")
        self.global_goals = float(team_features["global_goals_per_team"].iloc[0])

    def expected_goals(self, team_a: str, team_b: str, host_country: str | None = None) -> tuple[float, float]:
        cfg = self.config["model"]["poisson"]
        a = self.features[team_a]
        b = self.features[team_b]
        host_country = host_country or ""
        elo_adj = host_elo_adjustment(team_a, team_b, host_country, self.config)
        elo_diff = float(a["elo"]) - float(b["elo"]) + elo_adj
        form_diff = float(a["recent_form_score"]) - float(b["recent_form_score"])

        elo_weight = float(cfg["elo_goal_weight"])
        form_weight = float(cfg["form_goal_weight"])
        min_lambda = float(cfg["min_lambda"])
        max_lambda = float(cfg["max_lambda"])

        lambda_a = (
            self.global_goals
            * float(a["attack_strength"])
            * float(b["defense_weakness"])
            * np.exp(elo_weight * elo_diff / 400.0)
            * np.exp(form_weight * form_diff)
        )
        lambda_b = (
            self.global_goals
            * float(b["attack_strength"])
            * float(a["defense_weakness"])
            * np.exp(-elo_weight * elo_diff / 400.0)
            * np.exp(-form_weight * form_diff)
        )
        return (
            float(np.clip(lambda_a, min_lambda, max_lambda)),
            float(np.clip(lambda_b, min_lambda, max_lambda)),
        )

    def predict_match(self, team_a: str, team_b: str, host_country: str | None = None) -> MatchPrediction:
        lambda_a, lambda_b = self.expected_goals(team_a, team_b, host_country)
        max_goals = int(self.config["model"]["poisson"]["max_goals"])
        goals = np.arange(max_goals + 1)
        probs_a = poisson.pmf(goals, lambda_a)
        probs_b = poisson.pmf(goals, lambda_b)
        matrix = np.outer(probs_a, probs_b)
        
        rho = float(self.config["model"]["poisson"].get("rho", 0.0))
        if rho != 0.0:
            for i in range(min(2, max_goals + 1)):
                for j in range(min(2, max_goals + 1)):
                    matrix[i, j] *= dixon_coles_correction(i, j, lambda_a, lambda_b, rho)

        matrix = matrix / matrix.sum()

        prob_a = float(np.tril(matrix, k=-1).sum())
        prob_draw = float(np.trace(matrix))
        prob_b = float(np.triu(matrix, k=1).sum())

        scorelines = []
        for i in range(max_goals + 1):
            for j in range(max_goals + 1):
                scorelines.append((i, j, float(matrix[i, j])))
        scorelines.sort(key=lambda item: item[2], reverse=True)

        return MatchPrediction(
            lambda_a=lambda_a,
            lambda_b=lambda_b,
            prob_a_win=prob_a,
            prob_draw=prob_draw,
            prob_b_win=prob_b,
            scoreline_probs=scorelines,
        )

    def predict_fixture(self, fixture: pd.DataFrame) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        for _, match in fixture.iterrows():
            pred = self.predict_match(match["team_a"], match["team_b"], match.get("host_country"))
            top_scores = "; ".join(
                f"{a}-{b}:{p:.4f}" for a, b, p in pred.scoreline_probs[:5]
            )
            rows.append(
                {
                    **match.to_dict(),
                    "expected_goals_team_a": pred.lambda_a,
                    "expected_goals_team_b": pred.lambda_b,
                    "prob_team_a_win": pred.prob_a_win,
                    "prob_draw": pred.prob_draw,
                    "prob_team_b_win": pred.prob_b_win,
                    "most_likely_score": f"{pred.scoreline_probs[0][0]}-{pred.scoreline_probs[0][1]}",
                    "top_5_scorelines": top_scores,
                }
            )
        return pd.DataFrame(rows)
