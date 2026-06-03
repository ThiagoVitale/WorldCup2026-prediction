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


@dataclass(frozen=True)
class ThirdPlaceRecord:
    team: str
    group: str
    points: int
    goal_difference: int
    goals_for: int
    fifa_rank: int
    fair_play: int = 0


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


def _split_indices(indices: list[int], values: np.ndarray, reverse: bool = True) -> list[list[int]]:
    buckets: dict[int, list[int]] = {}
    for idx in indices:
        buckets.setdefault(int(values[idx]), []).append(idx)
    return [buckets[value] for value in sorted(buckets.keys(), reverse=reverse)]


def _h2h_triplet_index(idx: int, tied: list[int], h2h: np.ndarray) -> tuple[int, int, int]:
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


def _resolve_tie_indices(
    tied: list[int],
    gf: np.ndarray,
    ga: np.ndarray,
    fifa_ranks: np.ndarray,
    h2h: np.ndarray,
    fair_play_scores: np.ndarray,
    criterion_index: int,
) -> list[int]:
    if len(tied) <= 1:
        return tied

    gd = gf - ga
    criteria = [
        (lambda i: _h2h_triplet_index(i, tied, h2h)[0], True),
        (lambda i: _h2h_triplet_index(i, tied, h2h)[1], True),
        (lambda i: _h2h_triplet_index(i, tied, h2h)[2], True),
        (lambda i: int(gd[i]), True),
        (lambda i: int(gf[i]), True),
        (lambda i: int(fair_play_scores[i]), True),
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
        return _resolve_tie_indices(tied, gf, ga, fifa_ranks, h2h, fair_play_scores, criterion_index + 1)

    ranked: list[int] = []
    for value in ordered_values:
        ranked.extend(
            _resolve_tie_indices(buckets[value], gf, ga, fifa_ranks, h2h, fair_play_scores, criterion_index + 1)
        )
    return ranked


def rank_group_indices(
    points: np.ndarray,
    gf: np.ndarray,
    ga: np.ndarray,
    fifa_ranks: np.ndarray,
    h2h: np.ndarray,
    fair_play_scores: np.ndarray | None = None,
) -> list[int]:
    points = np.asarray(points)
    gf = np.asarray(gf)
    ga = np.asarray(ga)
    fifa_ranks = np.asarray(fifa_ranks)
    h2h = np.asarray(h2h)
    if fair_play_scores is None:
        fair_play_scores = np.zeros(len(points), dtype=np.int16)
    else:
        fair_play_scores = np.asarray(fair_play_scores)

    point_groups = _split_indices(list(range(len(points))), points, reverse=True)
    ranked: list[int] = []
    for group in point_groups:
        ranked.extend(
            _resolve_tie_indices(
                group,
                gf,
                ga,
                fifa_ranks,
                h2h,
                fair_play_scores,
                criterion_index=0,
            )
        )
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


def _third_place_sort_key(record: ThirdPlaceRecord) -> tuple[int, int, int, int, int, str]:
    return (
        -record.points,
        -record.goal_difference,
        -record.goals_for,
        -record.fair_play,
        record.fifa_rank,
        record.team,
    )


def rank_third_placed_records(records: list[ThirdPlaceRecord]) -> list[ThirdPlaceRecord]:
    return sorted(records, key=_third_place_sort_key)


def rank_third_placed(teams: list[TeamStats]) -> list[TeamStats]:
    records = [
        ThirdPlaceRecord(
            team=team.team,
            group="",
            points=team.points,
            goal_difference=team.goal_difference,
            goals_for=team.goals_for,
            fifa_rank=team.fifa_rank,
            fair_play=team.fair_play,
        )
        for team in teams
    ]
    ordered = rank_third_placed_records(records)
    team_by_name = {team.team: team for team in teams}
    return [team_by_name[record.team] for record in ordered]
