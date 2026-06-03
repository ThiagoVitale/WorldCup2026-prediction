from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_script_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "parse_transfermarkt_manual_json.py"
    spec = importlib.util.spec_from_file_location("parse_transfermarkt_manual_json", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_parse_market_value_handles_transfermarkt_units() -> None:
    module = _load_script_module()

    assert module.parse_market_value("\u20ac799.50m") == 799_500_000
    assert module.parse_market_value("\u20ac1.56bn") == 1_560_000_000
    assert module.parse_market_value("\u20ac800k") == 800_000
    assert module.parse_market_value("-") is None
    assert module.parse_market_value("") is None


def test_normalize_team_name_maps_transfermarkt_names_to_fixture_names() -> None:
    module = _load_script_module()

    assert module.normalize_team_name("Czechia") == "Czech Republic"
    assert module.normalize_team_name("Turkiye") == "Turkey"
    assert module.normalize_team_name("Democratic Republic of the Congo") == "DR Congo"


def test_parse_manual_object_generates_total_squad_value() -> None:
    module = _load_script_module()
    item = {
        "clubName": "Argentina",
        "totalMarketValue": "\u20ac799.50m",
        "clubSquad": [
            {"name": "Player A", "marketValue": "\u20ac44.80m"},
            {"name": "Player B", "marketValue": "\u20ac100.00m"},
        ],
    }

    row = module.parse_transfermarkt_club(item, scrape_date="2026-06-03")

    assert row == {
        "team": "Argentina",
        "total_squad_value_eur": 799_500_000,
        "top_player_value_eur": 100_000_000,
        "top_player_name": "Player B",
        "scrape_date": "2026-06-03",
    }


def test_empty_top_player_name_stays_empty_when_club_squad_names_are_empty() -> None:
    module = _load_script_module()
    item = {
        "clubName": "France",
        "totalMarketValue": "\u20ac1.56bn",
        "clubSquad": [
            {"name": "", "marketValue": "\u20ac100.00m"},
            {"name": "", "marketValue": "\u20ac180.00m"},
        ],
    }

    row = module.parse_transfermarkt_club(item, scrape_date="2026-06-03")

    assert row["team"] == "France"
    assert row["total_squad_value_eur"] == 1_560_000_000
    assert row["top_player_value_eur"] == 180_000_000
    assert row["top_player_name"] == ""

