from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import root_path
from src.teams import normalize_team, tournament_teams


class ValidationError(RuntimeError):
    pass


def _read_csv(path: str | Path, label: str) -> pd.DataFrame:
    resolved = root_path(path)
    if not resolved.exists():
        raise ValidationError(f"{label}: missing required file {resolved}")
    try:
        return pd.read_csv(resolved)
    except Exception as exc:
        raise ValidationError(f"{label}: failed to read {resolved}: {exc}") from exc


def _team_set(df: pd.DataFrame) -> set[str]:
    teams: set[str] = set()
    if "team" in df.columns:
        teams.update(df["team"].dropna().map(normalize_team).astype(str))
    if "team_a" in df.columns and "team_b" in df.columns:
        teams.update(df["team_a"].dropna().map(normalize_team).astype(str))
        teams.update(df["team_b"].dropna().map(normalize_team).astype(str))
    return teams


def _format_team_diff(missing: set[str], extra: set[str]) -> str:
    parts = []
    if missing:
        parts.append(f"missing teams: {sorted(missing)}")
    if extra:
        parts.append(f"extra teams: {sorted(extra)}")
    return "; ".join(parts)


def validate_team_csv(
    path: str | Path,
    label: str,
    expected_teams: list[str] | None = None,
) -> int:
    df = _read_csv(path, label)
    expected = set(expected_teams or tournament_teams())
    actual = _team_set(df)
    if not actual:
        raise ValidationError(f"{label}: no team columns found in {root_path(path)}")
    missing = expected - actual
    extra = actual - expected
    if missing or extra:
        raise ValidationError(f"{label}: {_format_team_diff(missing, extra)}")
    return len(actual)


def validate_match_csv(
    path: str | Path,
    expected_rows: int = 72,
    label: str = "matches",
    validate_teams: bool = True,
) -> int:
    df = _read_csv(path, label)
    row_count = len(df)
    if row_count != expected_rows:
        raise ValidationError(f"{label}: expected {expected_rows} rows in {root_path(path)}, found {row_count}")
    if validate_teams and {"team_a", "team_b"}.issubset(df.columns):
        expected = set(tournament_teams())
        actual = _team_set(df)
        missing = expected - actual
        extra = actual - expected
        if missing or extra:
            raise ValidationError(f"{label}: {_format_team_diff(missing, extra)}")
    return row_count


def validate_file_exists(path: str | Path, label: str) -> Path:
    resolved = root_path(path)
    if not resolved.exists():
        raise ValidationError(f"{label}: missing required file {resolved}")
    return resolved


def _stale_sources(output: str | Path, sources: list[str | Path]) -> list[Path]:
    output_path = root_path(output)
    if not output_path.exists():
        return []
    output_mtime = output_path.stat().st_mtime
    return [root_path(source) for source in sources if root_path(source).exists() and root_path(source).stat().st_mtime > output_mtime]


def _warn_or_raise(message: str, strict: bool, warnings: list[str]) -> None:
    if strict:
        raise ValidationError(message)
    warnings.append(message)
    print(f"WARNING: {message}", file=sys.stderr)


def _validate_freshness(strict: bool, warnings: list[str]) -> None:
    checks = [
        (
            "data/processed/squad_features.csv",
            ["SquadLists-Spanish.pdf"],
            "data/processed/squad_features.csv is older than SquadLists-Spanish.pdf",
        ),
        (
            "data/raw/transfermarkt_values.csv",
            sorted(Path(root_path("data/raw/transfermarkt_manual")).glob("*.json")),
            "data/raw/transfermarkt_values.csv is older than Transfermarkt manual JSON files",
        ),
        (
            "outputs/final_results_to_enter.csv",
            ["outputs/group_stage_predictions_adjusted.csv"],
            "outputs/final_results_to_enter.csv is older than outputs/group_stage_predictions_adjusted.csv",
        ),
        (
            "outputs/group_stage_predictions_adjusted.csv",
            ["data/processed/squad_quality.csv"],
            "outputs/group_stage_predictions_adjusted.csv is older than data/processed/squad_quality.csv",
        ),
    ]
    for output, sources, message in checks:
        stale = _stale_sources(output, list(sources))
        if stale:
            _warn_or_raise(f"{message}: {[str(path) for path in stale]}", strict, warnings)


def _validate_skipped_input_freshness(args: argparse.Namespace, warnings: list[str]) -> None:
    if args.skip_extract_squads:
        stale = _stale_sources("data/processed/squad_features.csv", ["SquadLists-Spanish.pdf"])
        if stale:
            _warn_or_raise(
                f"data/processed/squad_features.csv is older than SquadLists-Spanish.pdf: {[str(path) for path in stale]}",
                args.strict,
                warnings,
            )
    if args.skip_transfermarkt_parse:
        manual_json = sorted(Path(root_path("data/raw/transfermarkt_manual")).glob("*.json"))
        stale = _stale_sources("data/raw/transfermarkt_values.csv", list(manual_json))
        if stale:
            _warn_or_raise(
                f"data/raw/transfermarkt_values.csv is older than Transfermarkt manual JSON files: {[str(path) for path in stale]}",
                args.strict,
                warnings,
            )


def _run_step(name: str, command: list[str], strict: bool) -> None:
    print(f"\n== {name} ==")
    print(" ".join(command))
    result = subprocess.run(command, cwd=PROJECT_ROOT)
    if result.returncode != 0:
        raise ValidationError(f"{name} failed with exit code {result.returncode}")


def _python_script(script_name: str) -> list[str]:
    return [sys.executable, str(PROJECT_ROOT / "scripts" / script_name)]


def run_full_pipeline(args: argparse.Namespace) -> int:
    warnings: list[str] = []
    _validate_skipped_input_freshness(args, warnings)

    if args.skip_extract_squads:
        print("Skipping squad extraction.")
        validate_team_csv("data/processed/squad_features.csv", "squad_features")
    else:
        _run_step("extract squad lists", _python_script("extract_squad_lists.py"), args.strict)
        teams = validate_team_csv("data/processed/squad_features.csv", "squad_features")
        print(f"Validated squad_features teams: {teams}")

    if args.skip_transfermarkt_parse:
        print("Skipping Transfermarkt manual parse.")
        validate_team_csv("data/raw/transfermarkt_values.csv", "transfermarkt_values")
    else:
        _run_step("parse Transfermarkt manual JSON", _python_script("parse_transfermarkt_manual_json.py"), args.strict)
        teams = validate_team_csv("data/raw/transfermarkt_values.csv", "transfermarkt_values")
        print(f"Validated transfermarkt teams: {teams}")

    pipeline_command = [sys.executable, "-m", "src.run_pipeline", "--simulations", str(args.simulations)]
    if args.download:
        pipeline_command.append("--download")
    _run_step("run prediction pipeline", pipeline_command, args.strict)
    print(f"Validated squad_quality teams: {validate_team_csv('data/processed/squad_quality.csv', 'squad_quality')}")
    print(f"Validated predictions matches: {validate_match_csv('outputs/predictions.csv', label='predictions')}")

    compare_command = _python_script("compare_squad_adjustment_impact.py")
    _run_step("compare squad adjustment impact", compare_command, args.strict)

    adjusted_command = _python_script("export_adjusted_group_results.py")
    if args.strict:
        adjusted_command.append("--strict")
    _run_step("export adjusted group results", adjusted_command, args.strict)
    print(
        "Validated adjusted matches: "
        f"{validate_match_csv('outputs/group_stage_predictions_adjusted.csv', label='group_stage_predictions_adjusted')}"
    )

    final_command = _python_script("export_final_results_to_enter.py")
    if args.strict:
        final_command.append("--strict")
    _run_step("export final results to enter", final_command, args.strict)
    print(f"Validated final result rows: {validate_match_csv('outputs/final_results_to_enter.csv', label='final_results')}")
    validate_file_exists("outputs/final_results_to_enter.md", "final_results markdown")

    _validate_freshness(strict=args.strict, warnings=warnings)
    print("\nFull pipeline completed.")
    print("Validated teams: 48")
    print("Validated matches: 72")
    print(f"Freshness warnings: {len(warnings)}")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Regenerate all World Cup 2026 prediction outputs.")
    parser.add_argument("--simulations", type=int, default=100000, help="Monte Carlo simulations for src.run_pipeline.")
    parser.add_argument("--skip-extract-squads", action="store_true", help="Reuse existing squad_features.csv.")
    parser.add_argument("--skip-transfermarkt-parse", action="store_true", help="Reuse existing transfermarkt_values.csv.")
    parser.add_argument("--download", action="store_true", help="Pass --download to src.run_pipeline.")
    parser.add_argument("--strict", action="store_true", help="Treat freshness warnings as errors.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return run_full_pipeline(args)
    except ValidationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
