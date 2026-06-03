from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ensure_parent, root_path
from src.teams import TEAM_ALIASES, tournament_teams


APIFY_SYNC_ENDPOINT = "https://api.apify.com/v2/acts/data_xplorer~transfermarkt-api-scraper/run-sync-get-dataset-items"
RAW_OUTPUT_PATH = "data/raw/apify_transfermarkt_raw.json"
TRANSFERMARKT_VALUES_PATH = "data/raw/transfermarkt_values.csv"
SCRAPING_LOG_PATH = "outputs/scraping_log.txt"
MAX_ITEMS_PER_RUN = 20
TEST_ITEMS = ["Argentina", "France", "Germany", "Spain", "Brazil"]
OUTPUT_COLUMNS = [
    "team",
    "total_squad_value_eur",
    "top_player_value_eur",
    "top_player_name",
    "scrape_date",
]


class ApifyRequestError(RuntimeError):
    def __init__(self, message: str, raw_response: Any | None = None):
        super().__init__(message)
        self.raw_response = raw_response


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _log(message: str, log_path: str | Path = SCRAPING_LOG_PATH) -> None:
    destination = root_path(log_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    timestamp = _utc_now().isoformat(timespec="seconds")
    with destination.open("a", encoding="utf-8") as f:
        f.write(f"{timestamp} fetch_transfermarkt_values_apify: {message}\n")


def _load_dotenv_if_available() -> None:
    env_path = root_path(".env")
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv  # type: ignore
    except ImportError:
        _log(".env exists but python-dotenv is not installed; APIFY_API_TOKEN will be read from environment only.")
        return
    load_dotenv(env_path)


def _get_token() -> str:
    _load_dotenv_if_available()
    token = os.getenv("APIFY_API_TOKEN", "").strip()
    if not token:
        raise RuntimeError("APIFY_API_TOKEN is not set. Set it in the environment before running this script.")
    return token


def _chunks(items: list[str], size: int = MAX_ITEMS_PER_RUN) -> list[list[str]]:
    return [items[idx : idx + size] for idx in range(0, len(items), size)]


def _actor_input(items: list[str]) -> dict[str, Any]:
    return {
        "scrapeType": "clubs",
        "items": items,
        "proxyConfiguration": {
            "useApifyProxy": True,
            "apifyProxyGroups": ["RESIDENTIAL"],
        },
    }


def _decode_response(response: requests.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        return {"status_code": response.status_code, "text": response.text}


def run_apify_transfermarkt(items: list[str]) -> list[dict]:
    token = _get_token()
    clean_items = [str(item).strip() for item in items if str(item).strip()]
    if not clean_items:
        return []

    dataset_items: list[dict] = []
    for chunk in _chunks(clean_items):
        payload = _actor_input(chunk)
        response = requests.post(
            APIFY_SYNC_ENDPOINT,
            params={"token": token},
            json=payload,
            timeout=300,
        )
        raw = _decode_response(response)
        if response.status_code >= 400:
            raise ApifyRequestError(
                f"Apify request failed with HTTP {response.status_code}.",
                raw_response=raw,
            )
        if not isinstance(raw, list):
            raise ApifyRequestError("Apify did not return a dataset item list.", raw_response=raw)
        dataset_items.extend(item for item in raw if isinstance(item, dict))
    return dataset_items


def _write_json(data: Any, path: str | Path = RAW_OUTPUT_PATH) -> Path:
    destination = ensure_parent(path)
    destination.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return destination


def _read_json(path: str | Path) -> list[dict]:
    source = root_path(path)
    data = json.loads(source.read_text(encoding="utf-8-sig"))
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if isinstance(data, dict):
        for key in ["items", "data", "results"]:
            value = data.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
    raise RuntimeError(f"Raw JSON at {source} is not a dataset item list.")


def _normalise_name(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


def parse_market_value(value: Any) -> int | None:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (int, float)):
        if value <= 0:
            return None
        return int(round(float(value)))

    text = str(value).strip().lower()
    if not text or text in {"-", "n/a", "na", "none"}:
        return None

    multiplier = 1.0
    if any(token in text for token in ["bn", "billion", "mrd"]) or re.search(r"\d\s*b\b", text):
        multiplier = 1_000_000_000.0
    elif any(token in text for token in ["mill", "mio", "m "]):
        multiplier = 1_000_000.0
    elif re.search(r"\d\s*m\b|\dm\b", text):
        multiplier = 1_000_000.0
    elif any(token in text for token in ["k", "th", "tsd"]):
        multiplier = 1_000.0

    match = re.search(r"(\d+(?:[.,]\d+)*)", text)
    if not match:
        return None
    number = match.group(1)
    if "," in number and "." in number:
        number = number.replace(",", "")
    elif "," in number:
        number = number.replace(",", ".")
    try:
        amount = float(number)
    except ValueError:
        return None
    if amount <= 0:
        return None
    return int(round(amount * multiplier))


_parse_value_to_eur = parse_market_value


def _first_present(item: dict, keys: list[str]) -> Any:
    for key in keys:
        if key in item and item[key] not in (None, ""):
            return item[key]
    return None


def _nested_player_lists(item: dict) -> list[dict]:
    players: list[dict] = []
    for key in ["clubSquad", "players", "squad", "squadPlayers", "roster", "members"]:
        value = item.get(key)
        if isinstance(value, list):
            players.extend(entry for entry in value if isinstance(entry, dict))
    return players


def _player_value(player: dict) -> int | None:
    return _parse_value_to_eur(
        _first_present(
            player,
            [
                "marketValueEur",
                "market_value_eur",
                "marketValue",
                "value",
                "currentMarketValue",
                "highestMarketValue",
            ],
        )
    )


def _player_name(player: dict) -> str:
    value = _first_present(player, ["name", "playerName", "fullName", "displayName"])
    return str(value or "").strip()


def _is_player_like(item: dict) -> bool:
    has_player_markers = any(
        key in item
        for key in [
            "position",
            "dateOfBirth",
            "birthDate",
            "currentClub",
            "playerUrl",
            "playerProfileUrl",
        ]
    )
    has_team_markers = bool(_nested_player_lists(item)) or any(
        key in item
        for key in [
            "totalMarketValue",
            "squadMarketValue",
            "squadValue",
            "totalSquadValue",
            "clubSquad",
            "players",
            "squad",
        ]
    )
    return has_player_markers and not has_team_markers


EXTRA_TEAM_ALIASES = {
    "USA": "United States",
    "United States": "United States",
    "Korea Republic": "South Korea",
    "South Korea": "South Korea",
    "Czechia": "Czech Republic",
    "Czech Republic": "Czech Republic",
    "Turkiye": "Turkey",
    "T\u00fcrkiye": "Turkey",
    "Turkey": "Turkey",
    "Cote d'Ivoire": "Ivory Coast",
    "C\u00f4te d'Ivoire": "Ivory Coast",
    "Ivory Coast": "Ivory Coast",
    "DR Congo": "DR Congo",
    "Democratic Republic of the Congo": "DR Congo",
    "Congo DR": "DR Congo",
}


def _requested_lookup(requested_items: list[str]) -> dict[str, str]:
    requested_set = set(requested_items)
    lookup = {_normalise_name(item): item for item in requested_items}
    for alias, canonical in {**TEAM_ALIASES, **EXTRA_TEAM_ALIASES}.items():
        if canonical in requested_set:
            lookup[_normalise_name(alias)] = canonical
            lookup[_normalise_name(canonical)] = canonical
    return lookup


def _team_name(item: dict, requested_lookup: dict[str, str]) -> str | None:
    for key in ["team", "teamName", "nationalTeam", "clubName", "club", "query", "searchQuery", "input", "name", "title"]:
        value = item.get(key)
        normalised = _normalise_name(value)
        if normalised in requested_lookup:
            return requested_lookup[normalised]
    return None


def _total_squad_value(item: dict) -> int | None:
    return _parse_value_to_eur(
        _first_present(
            item,
            [
                "total_squad_value_eur",
                "totalSquadValueEur",
                "totalSquadValue",
                "squadMarketValue",
                "squadValue",
                "totalMarketValue",
                "marketValueTotal",
                "marketValue",
            ],
        )
    )


def _top_player(item: dict) -> tuple[int | None, str]:
    direct_player = item.get("mostValuablePlayer") or item.get("topPlayer")
    if isinstance(direct_player, dict):
        value = _player_value(direct_player)
        if value is not None:
            return value, _player_name(direct_player)

    best_value: int | None = None
    best_name = ""
    for player in _nested_player_lists(item):
        value = _player_value(player)
        if value is None:
            continue
        if best_value is None or value > best_value:
            best_value = value
            best_name = _player_name(player)
    return best_value, best_name


def parse_transfermarkt_items(raw_items: list[dict], requested_items: list[str], scrape_date: str) -> pd.DataFrame:
    requested_lookup = _requested_lookup(requested_items)
    rows: list[dict[str, Any]] = []

    for item in raw_items:
        if not isinstance(item, dict) or _is_player_like(item):
            continue
        team = _team_name(item, requested_lookup)
        if not team:
            continue

        total_value = _total_squad_value(item)
        top_value, top_name = _top_player(item)
        if total_value is None and top_value is None:
            continue

        rows.append(
            {
                "team": team,
                "total_squad_value_eur": total_value,
                "top_player_value_eur": top_value,
                "top_player_name": top_name,
                "scrape_date": scrape_date,
            }
        )

    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS).drop_duplicates("team", keep="first")


def _describe_structure(items: list[dict]) -> str:
    lines = [f"Dataset items: {len(items)}"]
    if not items:
        lines.append("No dataset items returned.")
        return "\n".join(lines)

    sample = items[:3]
    for idx, item in enumerate(sample, start=1):
        keys = sorted(item.keys())
        lines.append(f"Item {idx} keys: {', '.join(keys[:30])}")
        nested_lists = [key for key, value in item.items() if isinstance(value, list)]
        if nested_lists:
            lines.append(f"Item {idx} list fields: {', '.join(nested_lists)}")
        lines.append(f"Item {idx} player_like: {_is_player_like(item)}")
    lines.append("First item sample:")
    lines.append(json.dumps(sample[0], ensure_ascii=False, indent=2)[:2000])
    return "\n".join(lines)


def _max_market_value_label(players: list[dict]) -> str:
    values = [parse_market_value(player.get("marketValue")) for player in players]
    values = [value for value in values if value is not None]
    if not values:
        return ""
    return str(max(values))


def _describe_club_items(items: list[dict]) -> str:
    lines = [f"Dataset items: {len(items)}"]
    if not items:
        lines.append("No dataset items returned.")
        return "\n".join(lines)

    for idx, item in enumerate(items, start=1):
        club_details = item.get("clubDetails") if isinstance(item.get("clubDetails"), dict) else {}
        squad = item.get("clubSquad") if isinstance(item.get("clubSquad"), list) else []
        squad_players = [player for player in squad if isinstance(player, dict)]
        lines.extend(
            [
                f"Item {idx}:",
                f"  clubName: {item.get('clubName', '')}",
                f"  totalMarketValue: {item.get('totalMarketValue', '')}",
                f"  Average age: {club_details.get('Average age', '')}",
                f"  FIFA World ranking: {club_details.get('FIFA World ranking', '')}",
                f"  clubSquad players: {len(squad_players)}",
                f"  max clubSquad marketValue EUR: {_max_market_value_label(squad_players)}",
            ]
        )
    return "\n".join(lines)


def _write_transfermarkt_values(parsed: pd.DataFrame, path: str | Path = TRANSFERMARKT_VALUES_PATH) -> Path:
    destination = ensure_parent(path)
    parsed.to_csv(destination, index=False, encoding="utf-8")
    return destination


def _validation_summary(parsed: pd.DataFrame, fixture_teams: list[str]) -> tuple[str, list[str]]:
    parsed_teams = set(parsed["team"].dropna().astype(str)) if "team" in parsed else set()
    fixture_set = set(fixture_teams)
    missing = sorted(fixture_set - parsed_teams)
    extra = sorted(parsed_teams - fixture_set)
    lines = [
        f"Equipos generados: {len(parsed_teams)}",
        f"Equipos faltantes respecto del fixture: {missing}",
        f"Equipos extra fuera del fixture: {extra}",
    ]

    values = parsed.copy()
    values["total_squad_value_eur"] = pd.to_numeric(values.get("total_squad_value_eur"), errors="coerce")
    valid_values = values.dropna(subset=["total_squad_value_eur"])
    if valid_values.empty:
        lines.append("Top 5 por total_squad_value_eur: []")
        lines.append("Bottom 5 por total_squad_value_eur: []")
    else:
        top5 = valid_values.nlargest(5, "total_squad_value_eur")[["team", "total_squad_value_eur"]]
        bottom5 = valid_values.nsmallest(5, "total_squad_value_eur")[["team", "total_squad_value_eur"]]
        lines.append("Top 5 por total_squad_value_eur:")
        lines.append(top5.to_string(index=False))
        lines.append("Bottom 5 por total_squad_value_eur:")
        lines.append(bottom5.to_string(index=False))

    null_teams = values.loc[values["total_squad_value_eur"].isna(), "team"].dropna().astype(str).tolist()
    lines.append(f"Equipos con total_squad_value_eur nulo: {null_teams}")
    return "\n".join(lines), missing


def _requested_items(test_mode: bool) -> list[str]:
    if test_mode:
        return TEST_ITEMS
    return tournament_teams()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch Transfermarkt values via Apify.")
    parser.add_argument("--test", action="store_true", help="Run a small exploratory request and only write raw JSON.")
    parser.add_argument("--from-raw", default=None, help="Parse a saved Apify raw JSON file without calling Apify.")
    parser.add_argument("--raw-output", default=RAW_OUTPUT_PATH, help="Where to save raw Apify dataset items JSON.")
    parser.add_argument("--output", default=TRANSFERMARKT_VALUES_PATH, help="Where to save parsed Transfermarkt values CSV.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    mode = "from_raw" if args.from_raw else "test" if args.test else "full"
    items = _requested_items(args.test)
    fixture_teams = tournament_teams()
    parse_items = items if args.test else fixture_teams
    _log(f"starting mode={mode}; requested_items={len(items) if not args.from_raw else 0}.")

    if args.from_raw:
        try:
            raw_items = _read_json(args.from_raw)
        except RuntimeError as exc:
            print(f"ERROR: {exc}")
            _log(f"mode={mode}; error reading raw JSON: {exc}")
            return 2
        _log(f"mode={mode}; loaded {len(raw_items)} raw items from {args.from_raw}.")
    else:
        try:
            raw_items = run_apify_transfermarkt(items)
        except RuntimeError as exc:
            raw_response = getattr(exc, "raw_response", None)
            if raw_response is not None:
                raw_path = _write_json(raw_response, args.raw_output)
                print(f"Saved raw Apify error response to {raw_path}")
            print(f"ERROR: {exc}")
            _log(f"mode={mode}; error after requesting {len(items)} items: {exc}")
            return 2

        raw_path = _write_json(raw_items, args.raw_output)
        _log(f"mode={mode}; Apify responded successfully with {len(raw_items)} dataset items. Raw JSON saved to {raw_path}.")

        print(_describe_club_items(raw_items) if args.test else _describe_structure(raw_items))
        print(f"Raw JSON saved to: {raw_path}")

    if args.test:
        parsed_preview = parse_transfermarkt_items(raw_items, parse_items, _utc_now().date().isoformat())
        _log(f"mode={mode}; received={len(raw_items)}; parsed_preview={len(parsed_preview)}; transfermarkt_values.csv not written.")
        print("Test mode: transfermarkt_values.csv was not written.")
        return 0

    scrape_date = _utc_now().date().isoformat()
    parsed = parse_transfermarkt_items(raw_items, parse_items, scrape_date)
    if parsed.empty:
        message = (
            "No team/squad market values could be parsed. transfermarkt_values.csv will contain headers only."
        )
        print(message)

    output_path = _write_transfermarkt_values(parsed, args.output)
    summary, missing = _validation_summary(parsed, fixture_teams)
    print(summary)
    _log(
        f"mode={mode}; received={len(raw_items)}; parsed_teams={len(parsed)}; "
        f"generated transfermarkt_values.csv at {output_path}; missing_teams={missing}."
    )
    print(f"Transfermarkt values CSV saved to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
