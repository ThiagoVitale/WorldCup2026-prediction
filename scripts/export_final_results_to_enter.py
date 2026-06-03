from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import root_path


INPUT_PATH = "outputs/group_stage_predictions_adjusted.csv"
OUTPUT_MD = "outputs/final_results_to_enter.md"
OUTPUT_CSV = "outputs/final_results_to_enter.csv"

SPANISH_TEAM_NAMES = {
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
    "Cura\u00e7ao": "Curazao",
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


def _display_team(team: str) -> str:
    return SPANISH_TEAM_NAMES.get(team, team)


def export_final_results() -> tuple[Path, Path, int]:
    predictions = pd.read_csv(root_path(INPUT_PATH))
    required = ["date", "group", "team_a", "team_b", "recommended_score", "expected_winner"]
    missing = [column for column in required if column not in predictions.columns]
    if missing:
        raise ValueError(f"Missing required columns in {INPUT_PATH}: {missing}")

    output_csv = root_path(OUTPUT_CSV)
    output_md = root_path(OUTPUT_MD)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    predictions[required].to_csv(output_csv, index=False, encoding="utf-8")

    sections: list[str] = []
    for group, group_df in predictions.groupby("group", sort=True):
        sections.append(f"Grupo {group}")
        lines = []
        for _, row in group_df.sort_values("match_id").iterrows():
            lines.append(
                f"{_display_team(row['team_a'])} vs {_display_team(row['team_b'])}: {row['recommended_score']}"
            )
        sections.append("\n".join(lines))
    output_md.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    return output_md, output_csv, len(predictions)


def main() -> None:
    output_md, output_csv, n_rows = export_final_results()
    print(f"partidos exportados: {n_rows}")
    print(f"Markdown: {output_md}")
    print(f"CSV: {output_csv}")


if __name__ == "__main__":
    main()

