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


def test_duplicate_team_with_same_values_is_allowed() -> None:
    module = _load_script_module()
    raw_objects = [
        {
            "clubName": "USA",
            "totalMarketValue": "\u20ac350.00m",
            "clubSquad": [{"name": "", "marketValue": "\u20ac40.00m"}],
        },
        {
            "clubName": "United States",
            "totalMarketValue": "\u20ac350.00m",
            "clubSquad": [{"name": "", "marketValue": "\u20ac40.00m"}],
        },
    ]

    df, duplicates = module.build_transfermarkt_values(raw_objects, "2026-06-03", strict=True)

    assert df["team"].tolist() == ["United States"]
    assert len(duplicates) == 1
    assert duplicates[0]["team"] == "United States"
    assert duplicates[0]["status"] == "same_values"


def test_duplicate_team_with_different_values_fails_in_strict() -> None:
    module = _load_script_module()
    raw_objects = [
        {
            "clubName": "Czechia",
            "totalMarketValue": "\u20ac190.00m",
            "clubSquad": [{"name": "", "marketValue": "\u20ac20.00m"}],
        },
        {
            "clubName": "Czech Republic",
            "totalMarketValue": "\u20ac191.00m",
            "clubSquad": [{"name": "", "marketValue": "\u20ac20.00m"}],
        },
    ]

    try:
        module.build_transfermarkt_values(raw_objects, "2026-06-03", strict=True)
    except module.DuplicateTeamError as exc:
        assert "Czech Republic" in str(exc)
    else:
        raise AssertionError("strict duplicate conflicts should fail")


def test_enriched_transfermarkt_row_keeps_traceability_fields() -> None:
    module = _load_script_module()
    item = {
        "clubName": "C\u00f4te d'Ivoire",
        "clubUrl": "https://www.transfermarkt.com/ivory-coast/startseite/verein/123",
        "totalMarketValue": "\u20ac250.00m",
        "clubDetails": {
            "Average age": "26.8",
            "FIFA World ranking": "34",
            "Squad size": "26",
        },
        "clubSquad": [
            {"name": "", "marketValue": "\u20ac10.00m", "position": "Defender"},
            {"name": "", "marketValue": "\u20ac40.00m", "specificPosition": "Centre-Forward"},
        ],
    }

    row = module.parse_transfermarkt_club_enriched(item, scrape_date="2026-06-03")

    assert row["team"] == "Ivory Coast"
    assert row["club_url"] == "https://www.transfermarkt.com/ivory-coast/startseite/verein/123"
    assert row["avg_age_transfermarkt"] == 26.8
    assert row["fifa_ranking_transfermarkt"] == 34
    assert row["squad_size_transfermarkt"] == 26
    assert row["raw_club_name"] == "C\u00f4te d'Ivoire"
    assert row["top_player_position"] == "Centre-Forward"
    assert row["top_player_name"] == ""


def test_compact_transfermarkt_csv_keeps_legacy_columns(tmp_path) -> None:
    module = _load_script_module()
    output_path = tmp_path / "transfermarkt_values.csv"
    df = module.build_compact_transfermarkt_frame(
        [
            {
                "team": "Argentina",
                "total_squad_value_eur": 799_500_000,
                "top_player_value_eur": 100_000_000,
                "top_player_name": "",
                "scrape_date": "2026-06-03",
                "club_url": "https://example.test",
            }
        ]
    )

    module.write_transfermarkt_values(df, output_path)

    assert output_path.read_text(encoding="utf-8").splitlines()[0] == (
        "team,total_squad_value_eur,top_player_value_eur,top_player_name,scrape_date"
    )
