from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ensure_parent, root_path


INPUT_DIR = "data/raw/transfermarkt_manual"
OUTPUT_PATH = "data/raw/transfermarkt_values.csv"
SCRAPING_LOG_PATH = "outputs/scraping_log.txt"

OUTPUT_COLUMNS = [
    "team",
    "total_squad_value_eur",
    "top_player_value_eur",
    "top_player_name",
    "scrape_date",
]

EXPECTED_TEAMS = [
    "Mexico",
    "South Africa",
    "South Korea",
    "Czech Republic",
    "Canada",
    "Bosnia and Herzegovina",
    "Qatar",
    "Switzerland",
    "Brazil",
    "Morocco",
    "Haiti",
    "Scotland",
    "United States",
    "Paraguay",
    "Australia",
    "Turkey",
    "Germany",
    "Cura\u00e7ao",
    "Ivory Coast",
    "Ecuador",
    "Netherlands",
    "Japan",
    "Sweden",
    "Tunisia",
    "Belgium",
    "Egypt",
    "Iran",
    "New Zealand",
    "Spain",
    "Cape Verde",
    "Saudi Arabia",
    "Uruguay",
    "France",
    "Senegal",
    "Iraq",
    "Norway",
    "Argentina",
    "Algeria",
    "Austria",
    "Jordan",
    "Portugal",
    "DR Congo",
    "Uzbekistan",
    "Colombia",
    "England",
    "Croatia",
    "Ghana",
    "Panama",
]

TEAM_ALIASES = {
    "Czechia": "Czech Republic",
    "Czech Republic": "Czech Republic",
    "Turkiye": "Turkey",
    "T\u00fcrkiye": "Turkey",
    "Turkey": "Turkey",
    "Democratic Republic of the Congo": "DR Congo",
    "Congo DR": "DR Congo",
    "DR Congo": "DR Congo",
    "United States": "United States",
    "USA": "United States",
    "United States of America": "United States",
    "South Korea": "South Korea",
    "Korea Republic": "South Korea",
    "C\u00f4te d'Ivoire": "Ivory Coast",
    "Cote d'Ivoire": "Ivory Coast",
    "Ivory Coast": "Ivory Coast",
    "Bosnia-Herzegovina": "Bosnia and Herzegovina",
    "Bosnia & Herzegovina": "Bosnia and Herzegovina",
    "Bosnia and Herzegovina": "Bosnia and Herzegovina",
    "Curacao": "Cura\u00e7ao",
    "Cura\u00e7ao": "Cura\u00e7ao",
}


def _fold(value: Any) -> str:
    text = unicodedata.normalize("NFKD", str(value or ""))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", text).strip().casefold()


TEAM_LOOKUP = {_fold(team): team for team in EXPECTED_TEAMS}
TEAM_LOOKUP.update({_fold(alias): canonical for alias, canonical in TEAM_ALIASES.items()})


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _log(message: str, log_path: str | Path = SCRAPING_LOG_PATH) -> None:
    destination = root_path(log_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    timestamp = _utc_now().isoformat(timespec="seconds")
    with destination.open("a", encoding="utf-8") as f:
        f.write(f"{timestamp} parse_transfermarkt_manual_json: {message}\n")


def _normalise_number(raw_number: str) -> float | None:
    number = raw_number.strip()
    if not number:
        return None

    if "," in number and "." in number:
        if number.rfind(",") > number.rfind("."):
            number = number.replace(".", "").replace(",", ".")
        else:
            number = number.replace(",", "")
    elif "," in number:
        number = number.replace(",", ".")

    try:
        return float(number)
    except ValueError:
        return None


def parse_market_value(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return int(round(float(value))) if float(value) > 0 else None

    text = str(value).strip()
    if not text or text in {"-", "*"}:
        return None

    cleaned = text.replace("\u20ac", "").replace("\xa0", " ").strip()
    if cleaned in {"-", "*", ""}:
        return None

    match = re.search(r"([0-9]+(?:[.,][0-9]+)*)\s*(bn|m|k)?", cleaned, flags=re.IGNORECASE)
    if not match:
        return None

    amount = _normalise_number(match.group(1))
    if amount is None or amount <= 0:
        return None

    unit = (match.group(2) or "").lower()
    multiplier = 1
    if unit == "bn":
        multiplier = 1_000_000_000
    elif unit == "m":
        multiplier = 1_000_000
    elif unit == "k":
        multiplier = 1_000
    return int(round(amount * multiplier))


def normalize_team_name(name: Any) -> str:
    folded = _fold(name)
    return TEAM_LOOKUP.get(folded, re.sub(r"\s+", " ", str(name or "")).strip())


def _best_player_from_squad(club_squad: Any) -> tuple[int | None, str]:
    if not isinstance(club_squad, list):
        return None, ""

    best_value: int | None = None
    best_name = ""
    for player in club_squad:
        if not isinstance(player, dict):
            continue
        value = parse_market_value(player.get("marketValue"))
        if value is None:
            continue
        if best_value is None or value > best_value:
            best_value = value
            best_name = str(player.get("name") or "").strip()
    return best_value, best_name


def parse_transfermarkt_club(item: dict[str, Any], scrape_date: str) -> dict[str, Any]:
    team = normalize_team_name(item.get("clubName"))
    top_player_value, top_player_name = _best_player_from_squad(item.get("clubSquad"))
    return {
        "team": team,
        "total_squad_value_eur": parse_market_value(item.get("totalMarketValue")),
        "top_player_value_eur": top_player_value,
        "top_player_name": top_player_name,
        "scrape_date": scrape_date,
    }


def _read_json_file(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if isinstance(data, dict):
        return [data]
    raise ValueError(f"{path} must contain a JSON object or list of objects.")


def load_manual_json_objects(input_dir: str | Path = INPUT_DIR) -> tuple[list[Path], list[dict[str, Any]], list[str]]:
    directory = root_path(input_dir)
    files = sorted(directory.glob("*.json")) if directory.exists() else []
    objects: list[dict[str, Any]] = []
    errors: list[str] = []

    for path in files:
        try:
            objects.extend(_read_json_file(path))
        except Exception as exc:  # pragma: no cover - defensive CLI path
            errors.append(f"{path}: {exc}")
    return files, objects, errors


def build_transfermarkt_values(raw_objects: list[dict[str, Any]], scrape_date: str) -> pd.DataFrame:
    rows = [parse_transfermarkt_club(item, scrape_date) for item in raw_objects if item.get("clubName")]
    df = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    if df.empty:
        return df

    df["team"] = df["team"].astype(str)
    df = df.drop_duplicates("team", keep="first").sort_values("team").reset_index(drop=True)
    return df


def _summary(df: pd.DataFrame, json_files: list[Path], raw_count: int) -> tuple[str, list[str], list[str], list[str], list[str]]:
    teams = set(df["team"].dropna().astype(str)) if not df.empty else set()
    expected = set(EXPECTED_TEAMS)
    missing = sorted(expected - teams)
    extra = sorted(teams - expected)

    lines = [
        f"JSON files read: {len(json_files)}",
        f"Objects/teams found: {raw_count}",
        f"Unique teams after normalization: {len(teams)}",
        f"Missing teams: {missing}",
        f"Extra teams: {extra}",
    ]

    values = df.copy()
    if values.empty:
        null_total: list[str] = []
        null_top: list[str] = []
        lines.append("Top 5 by total_squad_value_eur: []")
        lines.append("Bottom 5 by total_squad_value_eur: []")
    else:
        values["total_squad_value_eur"] = pd.to_numeric(values["total_squad_value_eur"], errors="coerce")
        values["top_player_value_eur"] = pd.to_numeric(values["top_player_value_eur"], errors="coerce")
        valid = values.dropna(subset=["total_squad_value_eur"])
        if valid.empty:
            lines.append("Top 5 by total_squad_value_eur: []")
            lines.append("Bottom 5 by total_squad_value_eur: []")
        else:
            lines.append("Top 5 by total_squad_value_eur:")
            lines.append(valid.nlargest(5, "total_squad_value_eur")[["team", "total_squad_value_eur"]].to_string(index=False))
            lines.append("Bottom 5 by total_squad_value_eur:")
            lines.append(valid.nsmallest(5, "total_squad_value_eur")[["team", "total_squad_value_eur"]].to_string(index=False))
        null_total = values.loc[values["total_squad_value_eur"].isna(), "team"].dropna().astype(str).tolist()
        null_top = values.loc[values["top_player_value_eur"].isna(), "team"].dropna().astype(str).tolist()

    lines.append(f"Teams with null total_squad_value_eur: {null_total}")
    lines.append(f"Teams with null top_player_value_eur: {null_top}")
    return "\n".join(lines), missing, extra, null_total, null_top


def write_transfermarkt_values(df: pd.DataFrame, output_path: str | Path = OUTPUT_PATH) -> Path:
    destination = ensure_parent(output_path)
    df.to_csv(destination, index=False, encoding="utf-8")
    return destination


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parse local Transfermarkt JSON files into transfermarkt_values.csv.")
    parser.add_argument("--input-dir", default=INPUT_DIR, help="Directory containing manual Transfermarkt JSON files.")
    parser.add_argument("--output", default=OUTPUT_PATH, help="Output CSV path.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    scrape_date = _utc_now().date().isoformat()
    files, raw_objects, errors = load_manual_json_objects(args.input_dir)
    df = build_transfermarkt_values(raw_objects, scrape_date)
    output_path = write_transfermarkt_values(df, args.output)
    summary, missing, extra, null_total, null_top = _summary(df, files, len(raw_objects))

    print(summary)
    print(f"Transfermarkt values CSV saved to: {output_path}")
    if errors:
        print("Parsing errors:")
        for error in errors:
            print(f"- {error}")

    _log(
        "mode=manual_json_parse; "
        f"files_read={[str(path) for path in files]}; "
        f"raw_objects={len(raw_objects)}; parsed_teams={len(df)}; "
        f"missing_teams={missing}; extra_teams={extra}; "
        f"null_total_squad_value_teams={null_total}; null_top_player_value_teams={null_top}; "
        f"errors={errors}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

