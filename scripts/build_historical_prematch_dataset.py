from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, root_path
from src.features.historical_pre_match import (
    audit_temporal_data_sources,
    build_prematch_dataset,
    validate_no_leakage,
)


OUTPUT_CSV = "data/processed/historical_prematch_features.csv"
REPORT_OUTPUT = "outputs/historical_prematch_dataset_report.md"


def _parse_tournaments(value: str | None) -> list[str] | None:
    if not value:
        return None
    tournaments = [item.strip() for item in value.split(",") if item.strip()]
    return tournaments or None


def _markdown_table(df: pd.DataFrame, columns: list[str] | None = None, limit: int | None = None) -> str:
    if df.empty:
        return "_No data._"
    view = df[columns].copy() if columns else df.copy()
    if limit is not None:
        view = view.head(limit)
    header = "| " + " | ".join(view.columns) + " |"
    divider = "| " + " | ".join(["---"] * len(view.columns)) + " |"
    rows = ["| " + " | ".join(str(row[column]) for column in view.columns) + " |" for _, row in view.iterrows()]
    return "\n".join([header, divider, *rows])


def _audit_frame(audit: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for source, info in audit.items():
        if info is None:
            continue
        rows.append(
            {
                "source": source,
                "status": info.get("status", "available" if info.get("usable_for_prematch") else "not_available"),
                "usable_for_prematch": info.get("usable_for_prematch", False),
                "rows": info.get("rows", ""),
                "unique_dates": info.get("unique_dates", ""),
                "min_date": info.get("min_date", ""),
                "max_date": info.get("max_date", ""),
                "columns": ", ".join(info.get("columns", [])),
            }
        )
    return pd.DataFrame(rows)


def _coverage_tables(candidates: pd.DataFrame, output: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    by_status = (
        candidates.groupby("history_status", as_index=False)
        .agg(matches=("match_id", "count"))
        .sort_values("history_status")
    )
    by_tournament = (
        output.groupby(["tournament_category", "tournament"], as_index=False)
        .agg(matches=("match_id", "count"))
        .sort_values(["matches", "tournament"], ascending=[False, True])
    )
    return by_status, by_tournament


def _write_report(
    audit: dict[str, Any],
    candidates: pd.DataFrame,
    output: pd.DataFrame,
    leakage: dict[str, Any],
    from_year: int | None,
    tournaments: list[str] | None,
    min_history_matches: int,
    include_low_history: bool,
) -> None:
    audit_table = _audit_frame(audit)
    by_status, by_tournament = _coverage_tables(candidates, output)
    sufficient = int(candidates["history_sufficient"].sum()) if not candidates.empty else 0
    discarded = int(len(candidates) - len(output))
    first_date = output["date"].min() if not output.empty else ""
    last_date = output["date"].max() if not output.empty else ""
    leakage_label = "no_leakage_detected" if not leakage["leakage_found"] else "leakage_detected"

    report = "\n\n".join(
        [
            "# Historical Pre-match Dataset Report",
            "## Executive Summary\n"
            + "\n".join(
                [
                    f"- Output: `{OUTPUT_CSV}`.",
                    f"- Candidate matches after filters: {len(candidates)}.",
                    f"- Matches with sufficient history: {sufficient}.",
                    f"- Rows written: {len(output)}.",
                    f"- Rows discarded by min-history filter: {discarded}.",
                    f"- Leakage status: `{leakage_label}`.",
                    "- Elo and FIFA inputs are used only if real temporal snapshots exist; current snapshots are reported but not used.",
                ]
            ),
            "## Filters\n"
            + "\n".join(
                [
                    f"- from_year: `{from_year}`.",
                    f"- tournaments: `{', '.join(tournaments) if tournaments else 'all'}`.",
                    f"- min_history_matches: `{min_history_matches}`.",
                    f"- include_low_history: `{include_low_history}`.",
                    f"- output date range: `{first_date}` to `{last_date}`.",
                ]
            ),
            "## Source Audit\n" + _markdown_table(audit_table),
            "## History Sufficiency\n" + _markdown_table(by_status),
            "## Tournament Coverage\n" + _markdown_table(by_tournament, limit=30),
            "## Anti-leakage Validation\n"
            + "\n".join(
                [
                    f"- Checked rows: {leakage['checked_rows']}.",
                    f"- Leakage found: {leakage['leakage_found']}.",
                    f"- Violations shown: {len(leakage['violations'])}.",
                ]
            ),
            "## Limitations\n"
            + "\n".join(
                [
                    "- Features are built from prior international results only.",
                    "- `data/raw/elo_ratings.csv` and `data/raw/fifa_rankings.csv` are current snapshots in this repository, so they are not used as historical pre-match features.",
                    "- Confederation is not inferred because no authoritative per-team temporal source is present in the project data.",
                    "- Teams with insufficient prior matches are marked `history_low`; default script output filters them out.",
                ]
            ),
        ]
    )
    destination = root_path(REPORT_OUTPUT)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(report + "\n", encoding="utf-8")


def build_dataset(
    config_path: str,
    from_year: int | None,
    tournaments: list[str] | None,
    min_history_matches: int,
    include_low_history: bool,
) -> pd.DataFrame:
    config = load_config(config_path)
    paths = config["paths"]
    historical_path = paths["historical_results"]
    audit = audit_temporal_data_sources(
        historical_path,
        paths.get("elo_ratings"),
        paths.get("fifa_rankings"),
    )
    historical = pd.read_csv(root_path(historical_path))
    audit["historical_results"]["rows"] = int(len(historical))
    audit["historical_results"]["status"] = "available"
    candidates = build_prematch_dataset(
        historical,
        from_year=from_year,
        tournaments=tournaments,
        min_history_matches=min_history_matches,
        drop_low_history=False,
    )
    output = candidates.copy() if include_low_history else candidates[candidates["history_sufficient"].astype(bool)].copy()
    output_path = root_path(OUTPUT_CSV)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False, encoding="utf-8")
    leakage = validate_no_leakage(candidates)
    _write_report(
        audit,
        candidates,
        output,
        leakage,
        from_year,
        tournaments,
        min_history_matches,
        include_low_history,
    )
    return output


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build no-leakage historical pre-match features.")
    parser.add_argument("--config", default="config.yaml", help="Path to project config.")
    parser.add_argument("--from-year", type=int, default=2010, help="First output year.")
    parser.add_argument("--tournaments", default=None, help="Comma-separated tournament filter.")
    parser.add_argument("--min-history-matches", type=int, default=5, help="Minimum prior matches required per team.")
    parser.add_argument(
        "--include-low-history",
        action="store_true",
        help="Write rows with insufficient prior history instead of filtering them out.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output = build_dataset(
        config_path=args.config,
        from_year=args.from_year,
        tournaments=_parse_tournaments(args.tournaments),
        min_history_matches=args.min_history_matches,
        include_low_history=args.include_low_history,
    )
    sufficient = int(output["history_sufficient"].sum()) if not output.empty else 0
    print("Historical pre-match dataset generated.")
    print(f"Rows written: {len(output)}")
    print(f"Rows with sufficient history: {sufficient}")
    print(f"CSV: {root_path(OUTPUT_CSV)}")
    print(f"Markdown: {root_path(REPORT_OUTPUT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
