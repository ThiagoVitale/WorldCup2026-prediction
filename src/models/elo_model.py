from __future__ import annotations

import math

from src.teams import HOST_COUNTRIES


def elo_expected_score(elo_a: float, elo_b: float, elo_adjustment: float = 0.0) -> float:
    diff = (elo_a + elo_adjustment) - elo_b
    return 1.0 / (1.0 + math.pow(10.0, -diff / 400.0))


def host_elo_adjustment(team_a: str, team_b: str, host_country: str, config: dict) -> float:
    venue_cfg = config["model"]["venue"]
    host_bonus = float(venue_cfg.get("host_bonus_elo", 0))
    if HOST_COUNTRIES.get(team_a) == host_country:
        return host_bonus
    if HOST_COUNTRIES.get(team_b) == host_country:
        return -host_bonus
    return 0.0
