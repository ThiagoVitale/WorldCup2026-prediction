from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.models.poisson_model import PoissonGoalsModel
from src.simulation.match_simulator import simulate_goals


@dataclass
class SimulationOutputs:
    expected_tables: pd.DataFrame
    qualification: pd.DataFrame
    best_thirds: pd.DataFrame


def _empty_summary_rows(fixture: pd.DataFrame, team_features: pd.DataFrame) -> dict[str, dict[str, object]]:
    features = team_features.set_index("team")
    teams = sorted(set(fixture["team_a"]).union(fixture["team_b"]))
    rows = {}
    for team in teams:
        group = fixture.loc[(fixture["team_a"] == team) | (fixture["team_b"] == team), "group"].iloc[0]
        rows[team] = {
            "team": team,
            "group": group,
            "sim_points": 0.0,
            "sim_goals_for": 0.0,
            "sim_goals_against": 0.0,
            "finish_1": 0,
            "finish_2": 0,
            "finish_3": 0,
            "finish_4": 0,
            "top2": 0,
            "third": 0,
            "third_qualified": 0,
            "qualified": 0,
            "fifa_rank": int(features.loc[team, "fifa_rank"]),
        }
    return rows


def _simulate_group_arrays(
    group_fixture: pd.DataFrame,
    model: PoissonGoalsModel,
    n: int,
    rng: np.random.Generator,
    squad_quality_adjustments: dict[str, float] | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    squad_quality_adjustments = squad_quality_adjustments or {}
    teams = sorted(set(group_fixture["team_a"]).union(group_fixture["team_b"]))
    team_index = {team: i for i, team in enumerate(teams)}
    points = np.zeros((n, len(teams)), dtype=np.int16)
    gf = np.zeros((n, len(teams)), dtype=np.int16)
    ga = np.zeros((n, len(teams)), dtype=np.int16)
    h2h_goals = np.zeros((n, len(teams), len(teams)), dtype=np.int16)

    for _, match in group_fixture.iterrows():
        team_a = match["team_a"]
        team_b = match["team_b"]
        lambda_a, lambda_b = model.expected_goals(
            team_a,
            team_b,
            match.get("host_country"),
            squad_adj_a=float(squad_quality_adjustments.get(team_a, 1.0)),
            squad_adj_b=float(squad_quality_adjustments.get(team_b, 1.0)),
        )
        goals_a, goals_b = simulate_goals(lambda_a, lambda_b, n, rng)
        ia = team_index[team_a]
        ib = team_index[team_b]
        gf[:, ia] += goals_a
        ga[:, ia] += goals_b
        gf[:, ib] += goals_b
        ga[:, ib] += goals_a
        a_win = goals_a > goals_b
        b_win = goals_b > goals_a
        draw = goals_a == goals_b
        points[a_win, ia] += 3
        points[b_win, ib] += 3
        points[draw, ia] += 1
        points[draw, ib] += 1

        h2h_goals[:, ia, ib] = goals_a
        h2h_goals[:, ib, ia] = goals_b

    return teams, points, gf, ga, h2h_goals


def _split_indices(indices: list[int], values: np.ndarray, reverse: bool = True) -> list[list[int]]:
    buckets: dict[int, list[int]] = {}
    for idx in indices:
        buckets.setdefault(int(values[idx]), []).append(idx)
    return [buckets[value] for value in sorted(buckets.keys(), reverse=reverse)]


def _h2h_triplet(idx: int, tied: list[int], h2h: np.ndarray) -> tuple[int, int, int]:
    points = 0
    goals_for = 0
    goals_against = 0
    for other in tied:
        if other == idx:
            continue
        gf = int(h2h[idx, other])
        ga = int(h2h[other, idx])
        goals_for += gf
        goals_against += ga
        if gf > ga:
            points += 3
        elif gf == ga:
            points += 1
    return points, goals_for - goals_against, goals_for


def _resolve_tie_fast(
    tied: list[int],
    points: np.ndarray,
    gf: np.ndarray,
    ga: np.ndarray,
    fifa_ranks: np.ndarray,
    h2h: np.ndarray,
    criterion_index: int,
) -> list[int]:
    if len(tied) <= 1:
        return tied

    gd = gf - ga
    criteria = [
        (lambda i: _h2h_triplet(i, tied, h2h)[0], True),
        (lambda i: _h2h_triplet(i, tied, h2h)[1], True),
        (lambda i: _h2h_triplet(i, tied, h2h)[2], True),
        (lambda i: int(gd[i]), True),
        (lambda i: int(gf[i]), True),
        (lambda i: 0, True),
        (lambda i: int(fifa_ranks[i]), False),
    ]
    if criterion_index >= len(criteria):
        return sorted(tied)

    value_fn, reverse = criteria[criterion_index]
    buckets: dict[int, list[int]] = {}
    for idx in tied:
        buckets.setdefault(int(value_fn(idx)), []).append(idx)
    ordered_values = sorted(buckets.keys(), reverse=reverse)
    if len(ordered_values) == 1:
        return _resolve_tie_fast(tied, points, gf, ga, fifa_ranks, h2h, criterion_index + 1)

    ranked: list[int] = []
    for value in ordered_values:
        ranked.extend(
            _resolve_tie_fast(buckets[value], points, gf, ga, fifa_ranks, h2h, criterion_index + 1)
        )
    return ranked


def _rank_indices_fast(
    points: np.ndarray,
    gf: np.ndarray,
    ga: np.ndarray,
    fifa_ranks: np.ndarray,
    h2h: np.ndarray,
) -> list[int]:
    groups = _split_indices(list(range(len(points))), points, reverse=True)
    ranked: list[int] = []
    for group in groups:
        ranked.extend(_resolve_tie_fast(group, points, gf, ga, fifa_ranks, h2h, criterion_index=0))
    return ranked


def run_group_stage_simulation(
    fixture: pd.DataFrame,
    model: PoissonGoalsModel,
    team_features: pd.DataFrame,
    n_simulations: int,
    seed: int,
    squad_quality_adjustments: dict[str, float] | None = None,
) -> SimulationOutputs:
    rng = np.random.default_rng(seed)
    features = team_features.set_index("team")
    fifa_rank_by_team = features["fifa_rank"].astype(int).to_dict()
    summary = _empty_summary_rows(fixture, team_features)
    third_rank_counts: dict[str, list[int]] = {team: [0] * 12 for team in summary}

    group_payloads = {}
    for group, group_fixture in fixture.groupby("group", sort=True):
        group_payloads[group] = _simulate_group_arrays(
            group_fixture,
            model,
            n_simulations,
            rng,
            squad_quality_adjustments=squad_quality_adjustments,
        )

    fifa_ranks_by_group: dict[str, np.ndarray] = {}
    for group, payload in group_payloads.items():
        teams, points, gf, ga, _ = payload
        fifa_ranks_by_group[group] = np.array([fifa_rank_by_team[team] for team in teams], dtype=np.int16)
        for idx, team in enumerate(teams):
            summary[team]["sim_points"] += int(points[:, idx].sum())
            summary[team]["sim_goals_for"] += int(gf[:, idx].sum())
            summary[team]["sim_goals_against"] += int(ga[:, idx].sum())

    for sim_idx in range(n_simulations):
        third_teams: list[tuple[str, str, int, int, int, int]] = []

        for group, payload in group_payloads.items():
            teams, points, gf, ga, h2h_goals = payload
            ranking_indices = _rank_indices_fast(
                points[sim_idx],
                gf[sim_idx],
                ga[sim_idx],
                fifa_ranks_by_group[group],
                h2h_goals[sim_idx],
            )

            for position, idx in enumerate(ranking_indices, start=1):
                team = teams[idx]
                summary[team][f"finish_{position}"] += 1
                if position <= 2:
                    summary[team]["top2"] += 1
                    summary[team]["qualified"] += 1
                elif position == 3:
                    summary[team]["third"] += 1
                    third_teams.append(
                        (
                            team,
                            group,
                            int(points[sim_idx, idx]),
                            int(gf[sim_idx, idx] - ga[sim_idx, idx]),
                            int(gf[sim_idx, idx]),
                            int(fifa_ranks_by_group[group][idx]),
                        )
                    )

        third_ranking = sorted(
            third_teams,
            key=lambda x: (-x[2], -x[3], -x[4], x[5], x[0]),
        )
        for rank_idx, team_stats in enumerate(third_ranking, start=1):
            team = team_stats[0]
            third_rank_counts[team][rank_idx - 1] += 1
            if rank_idx <= 8:
                summary[team]["third_qualified"] += 1
                summary[team]["qualified"] += 1

    rows = []
    thirds_rows = []
    for team, row in summary.items():
        out = row.copy()
        out["expected_points"] = out.pop("sim_points") / n_simulations
        out["expected_goals_for"] = out.pop("sim_goals_for") / n_simulations
        out["expected_goals_against"] = out.pop("sim_goals_against") / n_simulations
        out["expected_goal_difference"] = out["expected_goals_for"] - out["expected_goals_against"]
        for position in range(1, 5):
            out[f"prob_finish_{position}"] = out.pop(f"finish_{position}") / n_simulations
        out["prob_top2"] = out.pop("top2") / n_simulations
        out["prob_finish_3"] = out["prob_finish_3"]
        out["prob_third_qualifies"] = out.pop("third_qualified") / n_simulations
        out["prob_qualify"] = out.pop("qualified") / n_simulations
        out["prob_finish_third"] = out.pop("third") / n_simulations
        rows.append(out)

        third_counts = third_rank_counts[team]
        thirds_rows.append(
            {
                "team": team,
                "group": row["group"],
                "prob_finish_third": out["prob_finish_third"],
                "prob_qualify_as_third": out["prob_third_qualifies"],
                **{f"prob_third_rank_{i + 1}": count / n_simulations for i, count in enumerate(third_counts)},
            }
        )

    qualification = pd.DataFrame(rows).sort_values(["group", "expected_points"], ascending=[True, False])
    expected_tables = qualification[
        [
            "group",
            "team",
            "expected_points",
            "expected_goals_for",
            "expected_goals_against",
            "expected_goal_difference",
            "prob_finish_1",
            "prob_finish_2",
            "prob_finish_3",
            "prob_finish_4",
        ]
    ].copy()
    best_thirds = pd.DataFrame(thirds_rows).sort_values(
        ["prob_qualify_as_third", "prob_finish_third"], ascending=False
    )

    return SimulationOutputs(
        expected_tables=expected_tables,
        qualification=qualification,
        best_thirds=best_thirds,
    )
