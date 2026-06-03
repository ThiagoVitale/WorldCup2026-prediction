from __future__ import annotations

import argparse
import logging
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ensure_parent, load_config, root_path
from src.teams import CURACAO, TEAM_ALIASES, normalize_team, tournament_teams


SQUAD_COLUMNS = [
    "team",
    "shirt_number",
    "full_name",
    "first_name",
    "last_name",
    "shirt_name",
    "position",
    "birth_date",
    "club",
    "height_cm",
    "is_coach",
]

FEATURE_COLUMNS = [
    "team",
    "avg_age",
    "avg_height_cm",
    "squad_size",
    "n_goalkeepers",
    "n_defenders",
    "n_midfielders",
    "n_forwards",
    "coach_name",
]

SPANISH_TEAM_ALIASES = {
    "Alemania": "Germany",
    "Argelia": "Algeria",
    "Arabia Saudi": "Saudi Arabia",
    "Arabia Saudita": "Saudi Arabia",
    "Australia": "Australia",
    "Austria": "Austria",
    "Belgica": "Belgium",
    "Bosnia y Herzegovina": "Bosnia and Herzegovina",
    "Brasil": "Brazil",
    "Cabo Verde": "Cape Verde",
    "Canada": "Canada",
    "Catar": "Qatar",
    "Colombia": "Colombia",
    "Corea del Sur": "South Korea",
    "Costa de Marfil": "Ivory Coast",
    "Croacia": "Croatia",
    "Curazao": CURACAO,
    "Ecuador": "Ecuador",
    "Egipto": "Egypt",
    "Escocia": "Scotland",
    "Espana": "Spain",
    "Estados Unidos": "United States",
    "Francia": "France",
    "Ghana": "Ghana",
    "Haiti": "Haiti",
    "Inglaterra": "England",
    "Iran": "Iran",
    "Irak": "Iraq",
    "Iraq": "Iraq",
    "Japon": "Japan",
    "Jordania": "Jordan",
    "Marruecos": "Morocco",
    "Mexico": "Mexico",
    "Noruega": "Norway",
    "Nueva Zelanda": "New Zealand",
    "Paises Bajos": "Netherlands",
    "Panama": "Panama",
    "Paraguay": "Paraguay",
    "Portugal": "Portugal",
    "RD Congo": "DR Congo",
    "Republica Checa": "Czech Republic",
    "Republica Democratica del Congo": "DR Congo",
    "Senegal": "Senegal",
    "Sudafrica": "South Africa",
    "Suecia": "Sweden",
    "Suiza": "Switzerland",
    "Tunez": "Tunisia",
    "Turquia": "Turkey",
    "Uruguay": "Uruguay",
    "Uzbekistan": "Uzbekistan",
}

POSITION_TOKENS = {
    "GK": "goalkeeper",
    "PO": "goalkeeper",
    "POR": "goalkeeper",
    "ARQ": "goalkeeper",
    "PORTERO": "goalkeeper",
    "GOALKEEPER": "goalkeeper",
    "DF": "defender",
    "DEF": "defender",
    "DEFENSA": "defender",
    "DEFENDER": "defender",
    "MF": "midfielder",
    "MC": "midfielder",
    "MED": "midfielder",
    "MID": "midfielder",
    "CENTROCAMPISTA": "midfielder",
    "MEDIOCAMPISTA": "midfielder",
    "MIDFIELDER": "midfielder",
    "FW": "forward",
    "DC": "forward",
    "DEL": "forward",
    "AT": "forward",
    "DELANTERO": "forward",
    "FORWARD": "forward",
}


def _fold(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    ascii_text = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", ascii_text).strip().upper()


TEAM_LOOKUP = {_fold(team): team for team in tournament_teams()}
TEAM_LOOKUP.update({_fold(alias): team for alias, team in TEAM_ALIASES.items()})
TEAM_LOOKUP.update({_fold(alias): team for alias, team in SPANISH_TEAM_ALIASES.items()})


def _log(message: str, log_path: str | Path) -> None:
    destination = root_path(log_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8") as f:
        f.write(f"extract_squad_lists: {message}\n")


def _extract_text(pdf_path: Path) -> str:
    try:
        logging.getLogger("pdfminer").setLevel(logging.ERROR)
        import pdfplumber  # type: ignore

        with pdfplumber.open(pdf_path) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages)
    except ImportError:
        pass

    try:
        import fitz  # type: ignore

        with fitz.open(pdf_path) as doc:
            return "\n".join(page.get_text() for page in doc)
    except ImportError as exc:
        raise RuntimeError("Install pdfplumber or PyMuPDF to parse SquadLists-Spanish.pdf") from exc


def _team_from_line(line: str) -> str | None:
    cleaned = re.sub(r"\s*\([A-Z]{2,3}\)\s*$", "", line.strip())
    cleaned = re.sub(r"[:\-]+$", "", cleaned)
    return TEAM_LOOKUP.get(_fold(cleaned))


def _split_name(full_name: str) -> tuple[str, str, str]:
    parts = full_name.split()
    if not parts:
        return "", "", ""
    first_name = parts[0]
    last_name = " ".join(parts[1:]) if len(parts) > 1 else ""
    shirt_name = parts[-1]
    return first_name, last_name, shirt_name


def _parse_height(token: str) -> float | None:
    cleaned = token.lower().replace(",", ".").replace("cm", "")
    if re.fullmatch(r"\d{3}", cleaned):
        return float(cleaned)
    if re.fullmatch(r"1\.\d{2}|2\.\d{2}", cleaned):
        return float(cleaned) * 100.0
    return None


def _parse_player_line(team: str, line: str) -> dict[str, object] | None:
    match = re.match(r"^\s*(\d{1,2})\s+(.+)$", line)
    if not match:
        return None

    shirt_number = int(match.group(1))
    tokens = match.group(2).split()
    if not tokens:
        return None
    first_token = re.sub(r"[^A-Za-z]", "", _fold(tokens[0]))
    if first_token in POSITION_TOKENS:
        position = POSITION_TOKENS[first_token]
        tail = tokens[1:]
    else:
        position_index = None
        position = ""
        for idx, token in enumerate(tokens):
            normalized = re.sub(r"[^A-Za-z]", "", _fold(token))
            if normalized in POSITION_TOKENS:
                position_index = idx
                position = POSITION_TOKENS[normalized]
                break
        if position_index is None or position_index == 0:
            return None
        tail = tokens[:position_index] + tokens[position_index + 1 :]

    date_index = None
    for idx, token in enumerate(tail):
        if re.fullmatch(r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2}", token):
            date_index = idx
            break
    if date_index is None or date_index == 0:
        return None

    name_tokens = tail[:date_index]
    data_tokens = tail[date_index:]
    full_name = " ".join(name_tokens).strip()
    birth_date = ""
    height_cm: float | None = None
    club_parts: list[str] = []
    for token in data_tokens:
        if not birth_date and re.fullmatch(r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2}", token):
            birth_date = token
            continue
        parsed_height = _parse_height(token)
        if height_cm is None and parsed_height is not None:
            height_cm = parsed_height
            continue
        club_parts.append(token)

    first_name, last_name, shirt_name = _split_name(full_name)
    return {
        "team": normalize_team(team),
        "shirt_number": shirt_number,
        "full_name": full_name,
        "first_name": first_name,
        "last_name": last_name,
        "shirt_name": shirt_name,
        "position": position,
        "birth_date": birth_date,
        "club": " ".join(club_parts).strip(),
        "height_cm": height_cm,
        "is_coach": False,
    }


def _parse_coach_line(team: str, line: str) -> dict[str, object] | None:
    if not re.match(r"^\s*(entrenador|seleccionador|director tecnico|dt|coach)\b", line, flags=re.I):
        return None
    cleaned = re.sub(r"^\s*(entrenador|seleccionador|director tecnico|dt|coach)\s*[:\-]?\s*", "", line, flags=re.I)
    full_name = cleaned.strip()
    if not full_name:
        return None
    first_name, last_name, shirt_name = _split_name(full_name)
    return {
        "team": normalize_team(team),
        "shirt_number": pd.NA,
        "full_name": full_name,
        "first_name": first_name,
        "last_name": last_name,
        "shirt_name": shirt_name,
        "position": "coach",
        "birth_date": "",
        "club": "",
        "height_cm": pd.NA,
        "is_coach": True,
    }


def parse_squad_text(text: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    current_team: str | None = None
    for raw_line in text.splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            continue
        detected_team = _team_from_line(line)
        if detected_team:
            current_team = detected_team
            continue
        if current_team is None:
            continue
        coach = _parse_coach_line(current_team, line)
        if coach:
            rows.append(coach)
            continue
        player = _parse_player_line(current_team, line)
        if player:
            rows.append(player)
    return pd.DataFrame(rows, columns=SQUAD_COLUMNS)


def build_squad_features(squad_lists: pd.DataFrame, as_of: str) -> pd.DataFrame:
    players = squad_lists[~squad_lists["is_coach"].astype(bool)].copy()
    if players.empty:
        return pd.DataFrame(columns=FEATURE_COLUMNS)

    players["birth_date_parsed"] = pd.to_datetime(players["birth_date"], errors="coerce", dayfirst=True)
    as_of_date = pd.Timestamp(as_of)
    players["age"] = (as_of_date - players["birth_date_parsed"]).dt.days / 365.25
    players["height_cm"] = pd.to_numeric(players["height_cm"], errors="coerce")

    coaches = squad_lists[squad_lists["is_coach"].astype(bool)].copy()
    coach_by_team = coaches.groupby("team")["full_name"].first().to_dict() if not coaches.empty else {}

    rows: list[dict[str, object]] = []
    for team, group in players.groupby("team"):
        positions = group["position"].fillna("")
        rows.append(
            {
                "team": team,
                "avg_age": float(group["age"].mean()) if group["age"].notna().any() else pd.NA,
                "avg_height_cm": float(group["height_cm"].mean()) if group["height_cm"].notna().any() else pd.NA,
                "squad_size": int(len(group)),
                "n_goalkeepers": int((positions == "goalkeeper").sum()),
                "n_defenders": int((positions == "defender").sum()),
                "n_midfielders": int((positions == "midfielder").sum()),
                "n_forwards": int((positions == "forward").sum()),
                "coach_name": coach_by_team.get(team, ""),
            }
        )
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)


def extract_squad_lists(
    pdf_path: str | Path,
    squad_lists_path: str | Path,
    squad_features_path: str | Path,
    log_path: str | Path,
    as_of: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    pdf = root_path(pdf_path)
    try:
        if not pdf.exists():
            raise FileNotFoundError(pdf)
        text = _extract_text(pdf)
        squad_lists = parse_squad_text(text)
        if squad_lists.empty:
            raise RuntimeError("No player rows detected in PDF text.")
        squad_features = build_squad_features(squad_lists, as_of=as_of)
    except Exception as exc:
        _log(f"failed to parse {pdf}: {exc}", log_path)
        squad_lists = pd.DataFrame(columns=SQUAD_COLUMNS)
        squad_features = pd.DataFrame(columns=FEATURE_COLUMNS)

    squad_lists.to_csv(ensure_parent(squad_lists_path), index=False, encoding="utf-8")
    squad_features.to_csv(ensure_parent(squad_features_path), index=False, encoding="utf-8")
    return squad_lists, squad_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract 2026 World Cup squad lists from SquadLists-Spanish.pdf.")
    parser.add_argument("--pdf", default="SquadLists-Spanish.pdf", help="PDF path.")
    parser.add_argument("--config", default="config.yaml", help="Config path.")
    parser.add_argument("--squad-lists", default=None, help="Output CSV for player-level squad lists.")
    parser.add_argument("--squad-features", default=None, help="Output CSV for team squad features.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    paths = config.get("paths", {})
    squad_lists_path = args.squad_lists or paths.get("squad_lists", "data/raw/squad_lists.csv")
    squad_features_path = args.squad_features or paths.get("squad_features", "data/processed/squad_features.csv")
    log_path = paths.get("scraping_log", "outputs/scraping_log.txt")
    as_of = config.get("project", {}).get("prediction_date", "2026-05-15")
    squad_lists, squad_features = extract_squad_lists(
        args.pdf,
        squad_lists_path,
        squad_features_path,
        log_path,
        as_of=as_of,
    )
    print(f"Wrote {len(squad_lists)} squad rows to {root_path(squad_lists_path)}")
    print(f"Wrote {len(squad_features)} squad feature rows to {root_path(squad_features_path)}")


if __name__ == "__main__":
    main()
