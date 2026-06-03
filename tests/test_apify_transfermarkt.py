from __future__ import annotations

import importlib.util
import json
from pathlib import Path


def _load_script_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "fetch_transfermarkt_values_apify.py"
    spec = importlib.util.spec_from_file_location("fetch_transfermarkt_values_apify", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_run_apify_transfermarkt_requires_token(monkeypatch) -> None:
    module = _load_script_module()
    monkeypatch.delenv("APIFY_API_TOKEN", raising=False)

    try:
        module.run_apify_transfermarkt(["Argentina"])
    except RuntimeError as exc:
        assert "APIFY_API_TOKEN" in str(exc)
    else:
        raise AssertionError("run_apify_transfermarkt should require APIFY_API_TOKEN")


def test_run_apify_transfermarkt_posts_club_items_and_chunks(monkeypatch) -> None:
    module = _load_script_module()
    monkeypatch.setenv("APIFY_API_TOKEN", "secret-token")
    calls = []

    class Response:
        status_code = 200
        text = "[]"

        def __init__(self, payload):
            self._payload = payload

        def json(self):
            return [{"query": item} for item in self._payload["items"]]

    def fake_post(url, params, json, timeout):
        calls.append({"url": url, "params": params, "json": json, "timeout": timeout})
        return Response(json)

    monkeypatch.setattr(module.requests, "post", fake_post)

    result = module.run_apify_transfermarkt([f"Team {idx}" for idx in range(21)])

    assert len(calls) == 2
    assert calls[0]["params"] == {"token": "secret-token"}
    assert calls[0]["json"]["scrapeType"] == "clubs"
    assert calls[0]["json"]["proxyConfiguration"] == {
        "useApifyProxy": True,
        "apifyProxyGroups": ["RESIDENTIAL"],
    }
    assert len(calls[0]["json"]["items"]) == 20
    assert len(calls[1]["json"]["items"]) == 1
    assert len(result) == 21


def test_test_mode_items_are_national_teams_only() -> None:
    module = _load_script_module()

    assert module.TEST_ITEMS == ["Argentina", "France", "Germany", "Spain", "Brazil"]


def test_parse_market_value_handles_transfermarkt_units() -> None:
    module = _load_script_module()

    assert module.parse_market_value("\u20ac799.50m") == 799_500_000
    assert module.parse_market_value("\u20ac1.56bn") == 1_560_000_000
    assert module.parse_market_value("\u20ac800k") == 800_000
    assert module.parse_market_value("-") is None
    assert module.parse_market_value("") is None
    assert module.parse_market_value(None) is None


def test_parse_club_raw_generates_team_value_row() -> None:
    module = _load_script_module()
    raw_items = [
        {
            "clubName": "Argentina",
            "clubDetails": {"Average age": "29.1", "FIFA World ranking": "Pos 3"},
            "totalMarketValue": "\u20ac799.50m",
            "clubSquad": [
                {"name": "Player A", "marketValue": "\u20ac20.00m"},
                {"name": "Player B", "marketValue": "\u20ac95.00m"},
            ],
        }
    ]

    parsed = module.parse_transfermarkt_items(raw_items, ["Argentina"], "2026-06-03")

    assert len(parsed) == 1
    row = parsed.iloc[0].to_dict()
    assert row["team"] == "Argentina"
    assert row["total_squad_value_eur"] == 799_500_000
    assert row["top_player_value_eur"] == 95_000_000
    assert row["top_player_name"] == "Player B"
    assert row["scrape_date"] == "2026-06-03"


def test_empty_top_player_name_stays_empty_when_club_squad_names_are_empty() -> None:
    module = _load_script_module()
    raw_items = [
        {
            "clubName": "France",
            "totalMarketValue": "\u20ac1.56bn",
            "clubSquad": [
                {"number": "22", "name": "", "position": "Attack", "age": "27", "marketValue": "\u20ac100.00m"},
                {"number": "10", "name": "", "position": "Attack", "age": "26", "marketValue": "\u20ac180.00m"},
            ],
        }
    ]

    parsed = module.parse_transfermarkt_items(raw_items, ["France"], "2026-06-03")

    assert len(parsed) == 1
    row = parsed.iloc[0].to_dict()
    assert row["team"] == "France"
    assert row["total_squad_value_eur"] == 1_560_000_000
    assert row["top_player_value_eur"] == 180_000_000
    assert row["top_player_name"] == ""


def test_transfermarkt_names_are_normalized_to_fixture_names() -> None:
    module = _load_script_module()
    raw_items = [
        {"clubName": "USA", "totalMarketValue": "\u20ac350.00m", "clubSquad": []},
        {"clubName": "C\u00f4te d'Ivoire", "totalMarketValue": "\u20ac250.00m", "clubSquad": []},
        {"clubName": "Czechia", "totalMarketValue": "\u20ac190.00m", "clubSquad": []},
        {"clubName": "Congo DR", "totalMarketValue": "\u20ac120.00m", "clubSquad": []},
    ]

    parsed = module.parse_transfermarkt_items(
        raw_items,
        ["United States", "Ivory Coast", "Czech Republic", "DR Congo"],
        "2026-06-03",
    )

    assert parsed["team"].tolist() == ["United States", "Ivory Coast", "Czech Republic", "DR Congo"]


def test_from_raw_mode_generates_csv_without_calling_apify(tmp_path, monkeypatch) -> None:
    module = _load_script_module()
    monkeypatch.delenv("APIFY_API_TOKEN", raising=False)

    def fail_post(*args, **kwargs):
        raise AssertionError("from-raw mode must not call Apify")

    monkeypatch.setattr(module.requests, "post", fail_post)
    raw_path = tmp_path / "apify_raw.json"
    output_path = tmp_path / "transfermarkt_values.csv"
    raw_path.write_text(
        json.dumps(
            [
                {
                    "clubName": "Germany",
                    "totalMarketValue": "\u20ac982.00m",
                    "clubSquad": [{"name": "", "marketValue": "\u20ac100.00m"}],
                }
            ]
        ),
        encoding="utf-8",
    )

    exit_code = module.main(["--from-raw", str(raw_path), "--output", str(output_path)])

    assert exit_code == 0
    rows = output_path.read_text(encoding="utf-8").splitlines()
    assert rows[0] == "team,total_squad_value_eur,top_player_value_eur,top_player_name,scrape_date"
    assert rows[1].startswith("Germany,982000000,100000000,,")


def test_from_raw_mode_accepts_utf8_bom_json(tmp_path, monkeypatch) -> None:
    module = _load_script_module()
    monkeypatch.delenv("APIFY_API_TOKEN", raising=False)
    raw_path = tmp_path / "apify_raw_bom.json"
    output_path = tmp_path / "transfermarkt_values.csv"
    raw_path.write_text(
        json.dumps(
            [
                {
                    "clubName": "Spain",
                    "totalMarketValue": "\u20ac1.22bn",
                    "clubSquad": [{"name": "", "marketValue": "\u20ac100.00m"}],
                }
            ]
        ),
        encoding="utf-8-sig",
    )

    exit_code = module.main(["--from-raw", str(raw_path), "--output", str(output_path)])

    assert exit_code == 0
    assert "Spain,1220000000,100000000,," in output_path.read_text(encoding="utf-8")
