from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import root_path
from src.teams import to_spanish_team_name


INPUT_PATH = "outputs/group_stage_predictions_adjusted.csv"
OUTPUT_MD = "outputs/final_results_to_enter.md"
OUTPUT_CSV = "outputs/final_results_to_enter.csv"
FRESHNESS_SOURCES = [
    "outputs/predictions.csv",
    "data/processed/squad_quality.csv",
]

def _display_team(team: str) -> str:
    return to_spanish_team_name(team)


def _warn_or_raise(message: str, strict: bool) -> None:
    if strict:
        raise RuntimeError(message)
    print(f"WARNING: {message}", file=sys.stderr)


def _warn_if_stale(input_path: Path, strict: bool) -> None:
    stale_sources = []
    for source in FRESHNESS_SOURCES:
        source_path = root_path(source)
        if source_path.exists() and source_path.stat().st_mtime > input_path.stat().st_mtime:
            stale_sources.append(str(source_path))
    if stale_sources:
        _warn_or_raise(
            f"{input_path} is older than source files {stale_sources}. "
            "Run python scripts/export_adjusted_group_results.py before exporting final results.",
            strict,
        )


def export_final_results(strict: bool = False) -> tuple[Path, Path, int]:
    input_path = root_path(INPUT_PATH)
    if not input_path.exists():
        raise FileNotFoundError(
            f"Missing required input {input_path}. "
            "Run python scripts/export_adjusted_group_results.py before exporting final results."
        )
    _warn_if_stale(input_path, strict)

    predictions = pd.read_csv(input_path)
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export final group-stage results to enter.")
    parser.add_argument("--strict", action="store_true", help="Treat stale input warnings as errors.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        output_md, output_csv, n_rows = export_final_results(strict=args.strict)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"partidos exportados: {n_rows}")
    print(f"Markdown: {output_md}")
    print(f"CSV: {output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
