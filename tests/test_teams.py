from __future__ import annotations

from src.teams import (
    SPANISH_TEAM_ALIASES,
    TOURNAMENT_TEAMS,
    normalize_team_name,
    to_spanish_team_name,
    tournament_teams,
)


def test_tournament_teams_returns_48_unique_canonical_teams() -> None:
    teams = tournament_teams()

    assert len(teams) == 48
    assert len(set(teams)) == 48
    assert teams == TOURNAMENT_TEAMS


def test_normalize_team_name_maps_external_variants_to_canonical_names() -> None:
    cases = {
        "Czechia": "Czech Republic",
        "Türkiye": "Turkey",
        "Turkiye": "Turkey",
        "Democratic Republic of the Congo": "DR Congo",
        "Congo DR": "DR Congo",
        "Côte d'Ivoire": "Ivory Coast",
        "Bosnia-Herzegovina": "Bosnia and Herzegovina",
        "USA": "United States",
        "Korea Republic": "South Korea",
        "Republic of Korea": "South Korea",
        "Curacao": "Curaçao",
    }

    for raw_name, canonical_name in cases.items():
        assert normalize_team_name(raw_name) == canonical_name


def test_to_spanish_team_name_uses_markdown_export_names() -> None:
    cases = {
        "South Korea": "Corea del Sur",
        "Czech Republic": "Republica Checa",
        "United States": "Estados Unidos",
        "DR Congo": "RD Congo",
        "Ivory Coast": "Costa de Marfil",
        "Netherlands": "Paises Bajos",
        "Tunisia": "Tunez",
        "Spain": "Espana",
    }

    for canonical_name, spanish_name in cases.items():
        assert to_spanish_team_name(canonical_name) == spanish_name


def test_spanish_team_aliases_include_pdf_input_variants() -> None:
    cases = {
        "Catar": "Qatar",
        "Arabia Saudi": "Saudi Arabia",
        "Republica Democratica del Congo": "DR Congo",
        "Iraq": "Iraq",
    }

    for spanish_alias, canonical_name in cases.items():
        assert SPANISH_TEAM_ALIASES[spanish_alias] == canonical_name
