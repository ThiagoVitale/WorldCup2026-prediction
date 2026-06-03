from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ensure_parent, root_path
from src.teams import normalize_team_name, tournament_teams


INPUT_DIR = "data/raw/transfermarkt_manual"
OUTPUT_PATH = "data/raw/transfermarkt_values.csv"
ENRICHED_OUTPUT_PATH = "data/raw/transfermarkt_values_enriched.csv"
SCRAPING_LOG_PATH = "outputs/scraping_log.txt"

OUTPUT_COLUMNS = [
    "team",
    "total_squad_value_eur",
    "top_player_value_eur",
    "top_player_name",
    "scrape_date",
]

ENRICHED_COLUMNS = [
    "team",
    "total_squad_value_eur",
    "top_player_value_eur",
    "top_player_name",
    "top_player_position",
    "scrape_date",
    "club_url",
    "avg_age_transfermarkt",
    "fifa_ranking_transfermarkt",
    "squad_size_transfermarkt",
    "raw_club_name",
]


class DuplicateTeamError(RuntimeError):
    pass


class TransfermarktValidationError(RuntimeError):
    pass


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


def _parse_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    match = re.search(r"([0-9]+(?:[.,][0-9]+)?)", str(value))
    if not match:
        return None
    try:
        return float(match.group(1).replace(",", "."))
    except ValueError:
        return None


def _parse_int(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, float) and not isinstance(value, bool):
        return int(value)
    match = re.search(r"(\d+)", str(value).replace(",", ""))
    if not match:
        return None
    return int(match.group(1))


def _best_player_from_squad(club_squad: Any) -> tuple[int | None, str, str]:
    if not isinstance(club_squad, list):
        return None, "", ""

    best_value: int | None = None
    best_name = ""
    best_position = ""
    for player in club_squad:
        if not isinstance(player, dict):
            continue
        value = parse_market_value(player.get("marketValue"))
        if value is None:
            continue
        if best_value is None or value > best_value:
            best_value = value
            best_name = str(player.get("name") or "").strip()
            best_position = str(player.get("specificPosition") or player.get("position") or "").strip()
    return best_value, best_name, best_position


def parse_transfermarkt_club(item: dict[str, Any], scrape_date: str) -> dict[str, Any]:
    team = normalize_team_name(item.get("clubName"))
    top_player_value, top_player_name, _ = _best_player_from_squad(item.get("clubSquad"))
    return {
        "team": team,
        "total_squad_value_eur": parse_market_value(item.get("totalMarketValue")),
        "top_player_value_eur": top_player_value,
        "top_player_name": top_player_name,
        "scrape_date": scrape_date,
    }


def parse_transfermarkt_club_enriched(item: dict[str, Any], scrape_date: str) -> dict[str, Any]:
    details = item.get("clubDetails") if isinstance(item.get("clubDetails"), dict) else {}
    top_player_value, top_player_name, top_player_position = _best_player_from_squad(item.get("clubSquad"))
    return {
        "team": normalize_team_name(item.get("clubName")),
        "total_squad_value_eur": parse_market_value(item.get("totalMarketValue")),
        "top_player_value_eur": top_player_value,
        "top_player_name": top_player_name,
        "top_player_position": top_player_position,
        "scrape_date": scrape_date,
        "club_url": str(item.get("clubUrl") or "").strip(),
        "avg_age_transfermarkt": _parse_float(details.get("Average age")),
        "fifa_ranking_transfermarkt": _parse_int(details.get("FIFA World ranking")),
        "squad_size_transfermarkt": _parse_int(details.get("Squad size")),
        "raw_club_name": str(item.get("clubName") or "").strip(),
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


def build_compact_transfermarkt_frame(enriched: pd.DataFrame | list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(enriched)
    return pd.DataFrame(df, columns=OUTPUT_COLUMNS)


def _duplicate_reports(enriched: pd.DataFrame) -> list[dict[str, Any]]:
    if enriched.empty:
        return []
    reports: list[dict[str, Any]] = []
    duplicated = enriched[enriched["team"].duplicated(keep=False)].copy()
    if duplicated.empty:
        return reports
    for team, group in duplicated.groupby("team", sort=True):
        value_pairs = group[["total_squad_value_eur", "top_player_value_eur"]].drop_duplicates()
        status = "same_values" if len(value_pairs) == 1 else "conflicting_values"
        reports.append(
            {
                "team": team,
                "status": status,
                "rows": int(len(group)),
                "raw_club_names": group["raw_club_name"].fillna("").astype(str).tolist(),
                "total_squad_value_eur": group["total_squad_value_eur"].tolist(),
                "top_player_value_eur": group["top_player_value_eur"].tolist(),
            }
        )
    return reports


def _deduplicate_enriched(enriched: pd.DataFrame, strict: bool) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    duplicates = _duplicate_reports(enriched)
    conflicts = [duplicate for duplicate in duplicates if duplicate["status"] == "conflicting_values"]
    if strict and conflicts:
        teams = [duplicate["team"] for duplicate in conflicts]
        raise DuplicateTeamError(f"Transfermarkt duplicate teams with conflicting values: {teams}")
    if enriched.empty:
        return enriched, duplicates
    deduped = enriched.drop_duplicates("team", keep="first").sort_values("team").reset_index(drop=True)
    return deduped, duplicates


def build_transfermarkt_values_enriched(
    raw_objects: list[dict[str, Any]],
    scrape_date: str,
    strict: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    rows = [parse_transfermarkt_club_enriched(item, scrape_date) for item in raw_objects if item.get("clubName")]
    enriched = pd.DataFrame(rows, columns=ENRICHED_COLUMNS)
    if enriched.empty:
        return enriched, []
    enriched["team"] = enriched["team"].astype(str)
    return _deduplicate_enriched(enriched, strict=strict)


def build_transfermarkt_values(
    raw_objects: list[dict[str, Any]],
    scrape_date: str,
    strict: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    enriched, duplicates = build_transfermarkt_values_enriched(raw_objects, scrape_date, strict=strict)
    df = build_compact_transfermarkt_frame(enriched)
    if df.empty:
        return df, duplicates
    df["team"] = df["team"].astype(str)
    return df, duplicates


def _format_duplicate_reports(duplicates: list[dict[str, Any]]) -> list[str]:
    if not duplicates:
        return ["Duplicate teams after normalization: none"]
    lines = ["Duplicate teams after normalization:"]
    for duplicate in duplicates:
        lines.append(
            "- "
            f"{duplicate['team']}: {duplicate['status']}; rows={duplicate['rows']}; "
            f"raw_club_names={duplicate['raw_club_names']}; "
            f"total_squad_value_eur={duplicate['total_squad_value_eur']}; "
            f"top_player_value_eur={duplicate['top_player_value_eur']}"
        )
    return lines


def _summary(
    df: pd.DataFrame,
    enriched: pd.DataFrame,
    json_files: list[Path],
    raw_count: int,
    duplicates: list[dict[str, Any]],
) -> tuple[str, list[str], list[str], list[str], list[str], list[str], list[str]]:
    teams = set(df["team"].dropna().astype(str)) if not df.empty else set()
    expected = set(tournament_teams())
    missing = sorted(expected - teams)
    extra = sorted(teams - expected)
    validation_errors: list[str] = []

    lines = [
        f"JSON files read: {len(json_files)}",
        f"Objects/teams found: {raw_count}",
        f"Unique teams after normalization: {len(teams)}",
        f"Missing teams: {missing}",
        f"Extra teams: {extra}",
    ]
    lines.extend(_format_duplicate_reports(duplicates))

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

    if len(teams) != 48:
        validation_errors.append(f"Expected 48 teams, found {len(teams)}")
    if missing:
        validation_errors.append(f"Missing teams: {missing}")
    if extra:
        validation_errors.append(f"Extra teams: {extra}")
    if null_total:
        validation_errors.append(f"Teams with null total_squad_value_eur: {null_total}")
    if null_top:
        validation_errors.append(f"Teams with null top_player_value_eur: {null_top}")

    enriched_row_count = len(enriched)
    enriched_null_club_url = (
        enriched.loc[enriched["club_url"].fillna("").astype(str).str.strip().eq(""), "team"].astype(str).tolist()
        if "club_url" in enriched
        else []
    )
    enriched_null_fifa = (
        enriched.loc[enriched["fifa_ranking_transfermarkt"].isna(), "team"].astype(str).tolist()
        if "fifa_ranking_transfermarkt" in enriched
        else []
    )
    if enriched_row_count != 48:
        validation_errors.append(f"Expected 48 enriched rows, found {enriched_row_count}")
    if enriched_null_club_url:
        validation_errors.append(f"Teams with null club_url in enriched CSV: {enriched_null_club_url}")

    lines.append(f"Teams with null total_squad_value_eur: {null_total}")
    lines.append(f"Teams with null top_player_value_eur: {null_top}")
    lines.append(f"Enriched rows: {enriched_row_count}")
    lines.append(f"Teams with null club_url in enriched CSV: {enriched_null_club_url}")
    lines.append(f"Teams with null fifa_ranking_transfermarkt in enriched CSV: {enriched_null_fifa}")
    lines.append(f"Validation errors: {validation_errors}")
    return "\n".join(lines), missing, extra, null_total, null_top, enriched_null_fifa, validation_errors


def write_transfermarkt_values(df: pd.DataFrame, output_path: str | Path = OUTPUT_PATH) -> Path:
    destination = ensure_parent(output_path)
    df[OUTPUT_COLUMNS].to_csv(destination, index=False, encoding="utf-8")
    return destination


def write_transfermarkt_values_enriched(df: pd.DataFrame, output_path: str | Path = ENRICHED_OUTPUT_PATH) -> Path:
    destination = ensure_parent(output_path)
    df[ENRICHED_COLUMNS].to_csv(destination, index=False, encoding="utf-8")
    return destination


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parse local Transfermarkt JSON files into transfermarkt_values.csv.")
    parser.add_argument("--input-dir", default=INPUT_DIR, help="Directory containing manual Transfermarkt JSON files.")
    parser.add_argument("--output", default=OUTPUT_PATH, help="Output CSV path.")
    parser.add_argument("--enriched-output", default=ENRICHED_OUTPUT_PATH, help="Output CSV path for enriched QA fields.")
    parser.add_argument("--strict", action="store_true", help="Fail on duplicate teams with conflicting values.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    scrape_date = _utc_now().date().isoformat()
    files, raw_objects, errors = load_manual_json_objects(args.input_dir)
    try:
        enriched, duplicates = build_transfermarkt_values_enriched(raw_objects, scrape_date, strict=args.strict)
    except DuplicateTeamError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        _log(f"mode=manual_json_parse; duplicate_error={exc}.")
        return 1
    df = build_compact_transfermarkt_frame(enriched)
    output_path = write_transfermarkt_values(df, args.output)
    enriched_output_path = write_transfermarkt_values_enriched(enriched, args.enriched_output)
    summary, missing, extra, null_total, null_top, null_fifa, validation_errors = _summary(
        df,
        enriched,
        files,
        len(raw_objects),
        duplicates,
    )

    print(summary)
    print(f"Transfermarkt values CSV saved to: {output_path}")
    print(f"Enriched Transfermarkt values CSV saved to: {enriched_output_path}")
    if errors:
        print("Parsing errors:")
        for error in errors:
            print(f"- {error}")

    _log(
        "mode=manual_json_parse; "
        f"files_read={[str(path) for path in files]}; "
        f"raw_objects={len(raw_objects)}; parsed_teams={len(df)}; "
        f"enriched_rows={len(enriched)}; duplicates={duplicates}; "
        f"missing_teams={missing}; extra_teams={extra}; "
        f"null_total_squad_value_teams={null_total}; null_top_player_value_teams={null_top}; "
        f"null_fifa_ranking_transfermarkt_teams={null_fifa}; validation_errors={validation_errors}; "
        f"errors={errors}."
    )
    if validation_errors:
        print(f"ERROR: Transfermarkt validation failed: {validation_errors}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
