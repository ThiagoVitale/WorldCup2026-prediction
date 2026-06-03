from __future__ import annotations

import re
import unicodedata


CURACAO = "Cura\u00e7ao"


def _fold_team_name(value: object) -> str:
    text = str(value or "").replace("\u2018", "'").replace("\u2019", "'")
    normalized = unicodedata.normalize("NFKD", text)
    ascii_text = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", ascii_text).strip().casefold()


TEAM_ALIASES: dict[str, str] = {
    "USA": "United States",
    "US": "United States",
    "United States": "United States",
    "United States of America": "United States",
    "Korea Republic": "South Korea",
    "Republic of Korea": "South Korea",
    "South Korea": "South Korea",
    "Czechia": "Czech Republic",
    "Czech Republic": "Czech Republic",
    "Türkiye": "Turkey",
    "Turkiye": "Turkey",
    "Turkey": "Turkey",
    "Cote d'Ivoire": "Ivory Coast",
    "Cote D'Ivoire": "Ivory Coast",
    "C\u00f4te d'Ivoire": "Ivory Coast",
    "Ivory Coast": "Ivory Coast",
    "Cabo Verde": "Cape Verde",
    "Cape Verde": "Cape Verde",
    "Curacao": CURACAO,
    CURACAO: CURACAO,
    "Congo DR": "DR Congo",
    "DR Congo": "DR Congo",
    "Democratic Republic of the Congo": "DR Congo",
    "Dem. Rep. of Congo": "DR Congo",
    "IR Iran": "Iran",
    "Iran": "Iran",
    "Bosnia-Herzegovina": "Bosnia and Herzegovina",
    "Bosnia & Herzegovina": "Bosnia and Herzegovina",
    "Bosnia and Herzegovina": "Bosnia and Herzegovina",
}


ELO_SLUGS: dict[str, str] = {
    "Algeria": "Algeria",
    "Argentina": "Argentina",
    "Australia": "Australia",
    "Austria": "Austria",
    "Belgium": "Belgium",
    "Bosnia and Herzegovina": "Bosnia_and_Herzegovina",
    "Brazil": "Brazil",
    "Canada": "Canada",
    "Cape Verde": "Cape_Verde",
    "Colombia": "Colombia",
    "Croatia": "Croatia",
    "Czech Republic": "Czechia",
    "DR Congo": "DR_Congo",
    "Ecuador": "Ecuador",
    "Egypt": "Egypt",
    "England": "England",
    "France": "France",
    "Germany": "Germany",
    "Ghana": "Ghana",
    "Haiti": "Haiti",
    "Iran": "Iran",
    "Iraq": "Iraq",
    "Ivory Coast": "Ivory_Coast",
    "Japan": "Japan",
    "Jordan": "Jordan",
    "Mexico": "Mexico",
    "Morocco": "Morocco",
    "Netherlands": "Netherlands",
    "New Zealand": "New_Zealand",
    "Norway": "Norway",
    "Panama": "Panama",
    "Paraguay": "Paraguay",
    "Portugal": "Portugal",
    "Qatar": "Qatar",
    "Saudi Arabia": "Saudi_Arabia",
    "Scotland": "Scotland",
    "Senegal": "Senegal",
    "South Africa": "South_Africa",
    "South Korea": "South_Korea",
    "Spain": "Spain",
    "Sweden": "Sweden",
    "Switzerland": "Switzerland",
    "Tunisia": "Tunisia",
    "Turkey": "Turkey",
    "United States": "United_States",
    "Uruguay": "Uruguay",
    "Uzbekistan": "Uzbekistan",
    CURACAO: "Curacao",
}


HOST_COUNTRIES = {
    "Mexico": "Mexico",
    "Canada": "Canada",
    "United States": "United States",
}


GROUPS: dict[str, list[str]] = {
    "A": ["Mexico", "South Africa", "South Korea", "Czech Republic"],
    "B": ["Canada", "Bosnia and Herzegovina", "Qatar", "Switzerland"],
    "C": ["Brazil", "Morocco", "Haiti", "Scotland"],
    "D": ["United States", "Paraguay", "Australia", "Turkey"],
    "E": ["Germany", CURACAO, "Ivory Coast", "Ecuador"],
    "F": ["Netherlands", "Japan", "Sweden", "Tunisia"],
    "G": ["Belgium", "Egypt", "Iran", "New Zealand"],
    "H": ["Spain", "Cape Verde", "Saudi Arabia", "Uruguay"],
    "I": ["France", "Senegal", "Iraq", "Norway"],
    "J": ["Argentina", "Algeria", "Austria", "Jordan"],
    "K": ["Portugal", "DR Congo", "Uzbekistan", "Colombia"],
    "L": ["England", "Croatia", "Ghana", "Panama"],
}

TOURNAMENT_TEAMS: list[str] = [team for teams in GROUPS.values() for team in teams]

SPANISH_TEAM_NAMES: dict[str, str] = {
    "Mexico": "Mexico",
    "South Africa": "Sudafrica",
    "South Korea": "Corea del Sur",
    "Czech Republic": "Republica Checa",
    "Canada": "Canada",
    "Bosnia and Herzegovina": "Bosnia y Herzegovina",
    "Qatar": "Qatar",
    "Switzerland": "Suiza",
    "Brazil": "Brasil",
    "Morocco": "Marruecos",
    "Haiti": "Haiti",
    "Scotland": "Escocia",
    "United States": "Estados Unidos",
    "Paraguay": "Paraguay",
    "Australia": "Australia",
    "Turkey": "Turquia",
    "Germany": "Alemania",
    CURACAO: "Curazao",
    "Ivory Coast": "Costa de Marfil",
    "Ecuador": "Ecuador",
    "Netherlands": "Paises Bajos",
    "Japan": "Japon",
    "Sweden": "Suecia",
    "Tunisia": "Tunez",
    "Belgium": "Belgica",
    "Egypt": "Egipto",
    "Iran": "Iran",
    "New Zealand": "Nueva Zelanda",
    "Spain": "Espana",
    "Cape Verde": "Cabo Verde",
    "Saudi Arabia": "Arabia Saudita",
    "Uruguay": "Uruguay",
    "France": "Francia",
    "Senegal": "Senegal",
    "Iraq": "Irak",
    "Norway": "Noruega",
    "Argentina": "Argentina",
    "Algeria": "Argelia",
    "Austria": "Austria",
    "Jordan": "Jordania",
    "Portugal": "Portugal",
    "DR Congo": "RD Congo",
    "Uzbekistan": "Uzbekistan",
    "Colombia": "Colombia",
    "England": "Inglaterra",
    "Croatia": "Croacia",
    "Ghana": "Ghana",
    "Panama": "Panama",
}

SPANISH_TEAM_ALIASES: dict[str, str] = {
    spanish_name: team for team, spanish_name in SPANISH_TEAM_NAMES.items()
}
SPANISH_TEAM_ALIASES.update(
    {
        "Arabia Saudi": "Saudi Arabia",
        "Catar": "Qatar",
        "Iraq": "Iraq",
        "Republica Democratica del Congo": "DR Congo",
    }
)

CONFEDERATION_BY_TEAM = {
    # UEFA
    "Spain": "UEFA", "France": "UEFA", "England": "UEFA",
    "Germany": "UEFA", "Portugal": "UEFA", "Netherlands": "UEFA",
    "Belgium": "UEFA", "Croatia": "UEFA", "Switzerland": "UEFA",
    "Austria": "UEFA", "Sweden": "UEFA", "Scotland": "UEFA",
    "Czech Republic": "UEFA", "Norway": "UEFA", "Turkey": "UEFA",
    "Bosnia and Herzegovina": "UEFA",
    # CONMEBOL
    "Brazil": "CONMEBOL", "Argentina": "CONMEBOL",
    "Colombia": "CONMEBOL", "Ecuador": "CONMEBOL",
    "Uruguay": "CONMEBOL", "Paraguay": "CONMEBOL",
    # CONCACAF
    "United States": "CONCACAF", "Mexico": "CONCACAF",
    "Canada": "CONCACAF", "Panama": "CONCACAF",
    "Haiti": "CONCACAF", "Curaçao": "CONCACAF",
    "Jamaica": "CONCACAF", "Costa Rica": "CONCACAF",
    # CAF
    "Morocco": "CAF", "Senegal": "CAF", "Egypt": "CAF",
    "Ivory Coast": "CAF", "South Africa": "CAF",
    "Ghana": "CAF", "Tunisia": "CAF", "Algeria": "CAF",
    "DR Congo": "CAF", "Cape Verde": "CAF",
    # AFC
    "Japan": "AFC", "South Korea": "AFC", "Iran": "AFC",
    "Australia": "AFC", "Saudi Arabia": "AFC", "Qatar": "AFC",
    "Iraq": "AFC", "Jordan": "AFC", "Uzbekistan": "AFC",
    # OFC
    "New Zealand": "OFC",
}

CONFEDERATION_ATTACK_PRIOR = {
    "UEFA":     1.10,
    "CONMEBOL": 1.05,
    "CONCACAF": 0.90,
    "CAF":      0.92,
    "AFC":      0.88,
    "OFC":      0.82,
}

CONFEDERATION_DEFENSE_PRIOR = {
    "UEFA":     0.88,
    "CONMEBOL": 0.92,
    "CONCACAF": 1.08,
    "CAF":      1.05,
    "AFC":      1.10,
    "OFC":      1.18,
}


FIFA_RANKING_APRIL_2026: dict[str, int] = {
    "France": 1,
    "Spain": 2,
    "Argentina": 3,
    "England": 4,
    "Portugal": 5,
    "Brazil": 6,
    "Netherlands": 7,
    "Morocco": 8,
    "Belgium": 9,
    "Germany": 10,
    "Croatia": 11,
    "Colombia": 13,
    "Senegal": 14,
    "Mexico": 15,
    "United States": 16,
    "Uruguay": 17,
    "Japan": 18,
    "Switzerland": 19,
    "Iran": 21,
    "Turkey": 22,
    "Ecuador": 23,
    "Austria": 24,
    "South Korea": 25,
    "Australia": 27,
    "Algeria": 28,
    "Egypt": 29,
    "Canada": 30,
    "Norway": 31,
    "Panama": 33,
    "Ivory Coast": 34,
    "Sweden": 38,
    "Paraguay": 40,
    "Czech Republic": 41,
    "Scotland": 43,
    "Tunisia": 44,
    "DR Congo": 46,
    "Uzbekistan": 50,
    "Qatar": 55,
    "Iraq": 57,
    "South Africa": 60,
    "Saudi Arabia": 61,
    "Jordan": 63,
    "Bosnia and Herzegovina": 65,
    "Cape Verde": 69,
    "Ghana": 74,
    CURACAO: 82,
    "Haiti": 83,
    "New Zealand": 85,
}


def _build_team_name_lookup() -> dict[str, str]:
    lookup = {_fold_team_name(team): team for team in TOURNAMENT_TEAMS}
    lookup.update({_fold_team_name(alias): canonical for alias, canonical in TEAM_ALIASES.items()})
    return lookup


_TEAM_NAME_LOOKUP = _build_team_name_lookup()


def normalize_team_name(name: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(name or "")).strip()
    return _TEAM_NAME_LOOKUP.get(_fold_team_name(cleaned), cleaned)


def normalize_team(name: str) -> str:
    return normalize_team_name(name)


def tournament_teams() -> list[str]:
    return list(TOURNAMENT_TEAMS)


def to_spanish_team_name(name: str) -> str:
    canonical = normalize_team_name(name)
    return SPANISH_TEAM_NAMES.get(canonical, canonical)
