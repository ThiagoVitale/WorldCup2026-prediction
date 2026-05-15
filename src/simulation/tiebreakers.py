from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TeamStats:
    team: str
    points: int
    goals_for: int
    goals_against: int
    fifa_rank: int
    fair_play: int = 0

    @property
    def goal_difference(self) -> int:
        return self.goals_for - self.goals_against


def _h2h_stats(team: str, tied: list[str], match_scores: dict[tuple[str, str], tuple[int, int]]) -> tuple[int, int, int]:
    points = 0
    goals_for = 0
    goals_against = 0
    for other in tied:
        if other == team:
            continue
        key = tuple(sorted((team, other)))
        goals_sorted = match_scores[key]
        if key[0] == team:
            gf, ga = goals_sorted
        else:
            ga, gf = goals_sorted
        goals_for += gf
        goals_against += ga
        if gf > ga:
            points += 3
        elif gf == ga:
            points += 1
    return points, goals_for - goals_against, goals_for


def _split_by_value(teams: list[str], value_fn, reverse: bool = True) -> list[list[str]]:
    buckets: dict[object, list[str]] = {}
    for team in teams:
        buckets.setdefault(value_fn(team), []).append(team)
    values = sorted(buckets.keys(), reverse=reverse)
    return [buckets[value] for value in values]


def rank_group(
    stats: dict[str, TeamStats],
    match_scores: dict[tuple[str, str], tuple[int, int]],
) -> list[str]:
    by_points = _split_by_value(list(stats), lambda t: stats[t].points, reverse=True)
    ranked: list[str] = []
    for bucket in by_points:
        ranked.extend(_resolve_tie(bucket, stats, match_scores, criterion_index=0))
    return ranked


def _resolve_tie(
    teams: list[str],
    stats: dict[str, TeamStats],
    match_scores: dict[tuple[str, str], tuple[int, int]],
    criterion_index: int,
) -> list[str]:
    if len(teams) <= 1:
        return teams

    def h2h_points(team: str) -> int:
        return _h2h_stats(team, teams, match_scores)[0]

    def h2h_goal_diff(team: str) -> int:
        return _h2h_stats(team, teams, match_scores)[1]

    def h2h_goals_for(team: str) -> int:
        return _h2h_stats(team, teams, match_scores)[2]

    criteria = [
        (h2h_points, True),
        (h2h_goal_diff, True),
        (h2h_goals_for, True),
        (lambda t: stats[t].goal_difference, True),
        (lambda t: stats[t].goals_for, True),
        (lambda t: stats[t].fair_play, True),
        (lambda t: stats[t].fifa_rank, False),
    ]

    if criterion_index >= len(criteria):
        return sorted(teams)

    value_fn, reverse = criteria[criterion_index]
    buckets = _split_by_value(teams, value_fn, reverse=reverse)
    if len(buckets) == 1:
        return _resolve_tie(teams, stats, match_scores, criterion_index + 1)

    resolved: list[str] = []
    for bucket in buckets:
        resolved.extend(_resolve_tie(bucket, stats, match_scores, criterion_index + 1))
    return resolved


def rank_third_placed(teams: list[TeamStats]) -> list[TeamStats]:
    return sorted(
        teams,
        key=lambda t: (
            -t.points,
            -t.goal_difference,
            -t.goals_for,
            -t.fair_play,
            t.fifa_rank,
            t.team,
        ),
    )
