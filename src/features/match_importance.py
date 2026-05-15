from __future__ import annotations


def tournament_category(tournament: str) -> str:
    name = str(tournament).lower()
    if "friendly tournament" in name:
        return "friendly_tournament"
    if "friendly" in name:
        return "friendly"
    if "nations league" in name:
        return "nations_league"
    if "qualification" in name or "qualifier" in name or "qualifying" in name:
        return "qualifier"
    if "fifa world cup" == name:
        return "world_cup"
    continental_terms = [
        "copa america",
        "africa cup",
        "asian cup",
        "gold cup",
        "euro",
        "uefa european championship",
        "ofc nations",
        "confederations cup",
    ]
    if any(term in name for term in continental_terms):
        return "continental"
    return "other"


def importance_weight(tournament: str, weights: dict[str, float]) -> float:
    return float(weights.get(tournament_category(tournament), weights.get("other", 1.0)))
