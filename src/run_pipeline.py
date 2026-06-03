from __future__ import annotations

import argparse

import pandas as pd

from src.config import load_config, root_path
from src.data.build_fixture import build_fixture
from src.data.download_elo import download_elo
from src.data.download_fifa_rankings import write_fifa_rankings
from src.data.download_results import download_results
from src.data.load_datasets import load_elo, load_fifa_rankings, load_fixture, load_results
from src.features.squad_quality import (
    SQUAD_QUALITY_COLUMNS,
    adjustment_map,
    build_injury_impact,
    build_squad_quality_adjustments,
)
from src.features.team_strength import build_team_strengths
from src.models.poisson_model import PoissonGoalsModel
from src.reports.generate_csv import write_csv
from src.reports.generate_markdown import generate_markdown_report
from src.reports.plot_groups import plot_group_probabilities
from src.simulation.group_simulator import run_group_stage_simulation


def _exists(path: str) -> bool:
    return root_path(path).exists()


def _path(paths: dict, key: str, default: str) -> str:
    return str(paths.get(key, default))


def _log_pipeline_fallback(paths: dict, message: str) -> None:
    log_path = root_path(_path(paths, "scraping_log", "outputs/scraping_log.txt"))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(f"pipeline: {message}\n")


def _fixture_teams(fixture) -> list[str]:
    return sorted(set(fixture["team_a"].astype(str)).union(fixture["team_b"].astype(str)))


def _neutral_squad_quality(teams: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "team": teams,
            "avg_age": 27.0,
            "squad_value_eur": pd.NA,
            "squad_value_score": 0.5,
            "age_score": 1.0,
            "injury_penalty": 1.0,
            "squad_quality_adjustment": 1.0,
            "key_absences": "",
            "adjustment_mode": "no_external_data_adjustment_1_0",
        },
        columns=SQUAD_QUALITY_COLUMNS,
    )


def _ensure_squad_quality_coverage(squad_quality: pd.DataFrame, teams: list[str], paths: dict) -> pd.DataFrame:
    if squad_quality.empty or "team" not in squad_quality:
        _log_pipeline_fallback(paths, "squad_quality empty or invalid; using adjustment=1.0 for all teams.")
        return _neutral_squad_quality(teams)

    squad_quality = squad_quality.copy()
    for column in SQUAD_QUALITY_COLUMNS:
        if column not in squad_quality.columns:
            squad_quality[column] = pd.NA
    squad_quality["team"] = squad_quality["team"].astype(str)
    missing = [team for team in teams if team not in set(squad_quality["team"])]
    if missing:
        _log_pipeline_fallback(paths, f"squad_quality missing fixture teams {missing}; adding adjustment=1.0.")
        squad_quality = pd.concat([squad_quality, _neutral_squad_quality(missing)], ignore_index=True)

    squad_quality["squad_quality_adjustment"] = pd.to_numeric(
        squad_quality["squad_quality_adjustment"], errors="coerce"
    ).fillna(1.0)
    out_of_bounds = ~squad_quality["squad_quality_adjustment"].between(0.88, 1.12)
    if out_of_bounds.any():
        _log_pipeline_fallback(paths, "squad_quality adjustments outside [0.88, 1.12]; clipping.")
    squad_quality["squad_quality_adjustment"] = squad_quality["squad_quality_adjustment"].clip(0.88, 1.12)
    squad_quality["avg_age"] = pd.to_numeric(squad_quality["avg_age"], errors="coerce").fillna(27.0)
    squad_quality["squad_value_score"] = pd.to_numeric(squad_quality["squad_value_score"], errors="coerce").fillna(0.5)
    squad_quality["age_score"] = pd.to_numeric(squad_quality["age_score"], errors="coerce").fillna(1.0)
    squad_quality["injury_penalty"] = pd.to_numeric(squad_quality["injury_penalty"], errors="coerce").fillna(1.0)
    squad_quality["key_absences"] = squad_quality["key_absences"].fillna("")
    squad_quality["adjustment_mode"] = squad_quality["adjustment_mode"].fillna("unknown")
    return squad_quality[SQUAD_QUALITY_COLUMNS].drop_duplicates("team", keep="first")


def _is_stale_squad_quality(squad_quality_path: str, paths: dict) -> bool:
    quality_path = root_path(squad_quality_path)
    if not quality_path.exists():
        return True
    try:
        quality = pd.read_csv(quality_path, nrows=1)
    except Exception:
        return True
    if "adjustment_mode" not in quality.columns:
        return True

    quality_mtime = quality_path.stat().st_mtime
    for key, default in [
        ("squad_features", "data/processed/squad_features.csv"),
        ("transfermarkt_values", "data/raw/transfermarkt_values.csv"),
        ("injury_report", "data/raw/injury_report.csv"),
    ]:
        source = root_path(_path(paths, key, default))
        if source.exists() and source.stat().st_mtime > quality_mtime:
            return True
    return False


def _is_source_newer(output_path: str, source_path: str) -> bool:
    output = root_path(output_path)
    source = root_path(source_path)
    if not output.exists():
        return True
    return source.exists() and source.stat().st_mtime > output.stat().st_mtime


def _load_or_build_squad_quality(paths: dict, config: dict, fixture) -> tuple[pd.DataFrame, pd.DataFrame]:
    teams = _fixture_teams(fixture)
    config_for_quality = {**config, "teams": teams}
    config_for_quality["paths"] = {**paths, "scraping_log": _path(paths, "scraping_log", "outputs/scraping_log.txt")}

    injury_impact_path = _path(paths, "injury_impact", "data/processed/injury_impact.csv")
    injury_report_path = _path(paths, "injury_report", "data/raw/injury_report.csv")
    if not _exists(injury_impact_path) or _is_source_newer(injury_impact_path, injury_report_path):
        build_injury_impact(
            injury_report_path,
            injury_impact_path,
            teams=teams,
            config=config_for_quality,
        )

    squad_quality_path = _path(paths, "squad_quality", "data/processed/squad_quality.csv")
    try:
        if _exists(squad_quality_path) and not _is_stale_squad_quality(squad_quality_path, paths):
            squad_quality = pd.read_csv(root_path(squad_quality_path))
        else:
            squad_quality = build_squad_quality_adjustments(
                squad_features_path=_path(paths, "squad_features", "data/processed/squad_features.csv"),
                transfermarkt_path=_path(paths, "transfermarkt_values", "data/raw/transfermarkt_values.csv"),
                injury_impact_path=injury_impact_path,
                output_path=squad_quality_path,
                config=config_for_quality,
            )
    except Exception as exc:  # pragma: no cover - pipeline guardrail
        _log_pipeline_fallback(paths, f"failed to load/build squad_quality: {exc}; using adjustment=1.0.")
        squad_quality = _neutral_squad_quality(teams)

    try:
        injury_impact = pd.read_csv(root_path(injury_impact_path))
    except Exception as exc:  # pragma: no cover - pipeline guardrail
        _log_pipeline_fallback(paths, f"failed to load injury_impact: {exc}; using injury_impact_score=0.0.")
        injury_impact = pd.DataFrame(
            {
                "team": teams,
                "n_confirmed_out": 0,
                "n_doubtful": 0,
                "injury_impact_score": 0.0,
                "key_absences": "",
            }
        )

    squad_quality = _ensure_squad_quality_coverage(squad_quality, teams, paths)
    squad_quality.to_csv(root_path(squad_quality_path), index=False, encoding="utf-8")
    return squad_quality, injury_impact


def _format_value(value: object) -> str:
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(numeric):
        return "n/a"
    return f"EUR {numeric:,.0f}"


def _host_country_for(fixture, team_a: str, team_b: str) -> str | None:
    exact = fixture[(fixture["team_a"] == team_a) & (fixture["team_b"] == team_b)]
    if not exact.empty:
        return exact.iloc[0].get("host_country")
    unordered = fixture[
        ((fixture["team_a"] == team_a) & (fixture["team_b"] == team_b))
        | ((fixture["team_a"] == team_b) & (fixture["team_b"] == team_a))
    ]
    if not unordered.empty:
        return unordered.iloc[0].get("host_country")
    return None


def _markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    if df.empty:
        return "_No data._"
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = []
    for _, row in df[columns].iterrows():
        rows.append("| " + " | ".join(str(row[column]) for column in columns) + " |")
    return "\n".join([header, divider, *rows])


def _write_and_print_squad_quality_report(
    squad_quality: pd.DataFrame,
    injury_impact: pd.DataFrame,
    model: PoissonGoalsModel,
    fixture,
    adjustments: dict[str, float],
    output_path: str,
) -> None:
    quality = squad_quality.copy()
    quality["squad_quality_adjustment"] = pd.to_numeric(
        quality["squad_quality_adjustment"], errors="coerce"
    ).fillna(1.0)
    quality["squad_value_eur"] = pd.to_numeric(quality["squad_value_eur"], errors="coerce")
    quality["adjustment_mode"] = quality.get("adjustment_mode", "unknown")
    injuries = injury_impact.copy()
    if "injury_impact_score" in injuries:
        injuries["injury_impact_score"] = pd.to_numeric(injuries["injury_impact_score"], errors="coerce").fillna(0.0)
    else:
        injuries["injury_impact_score"] = 0.0
    if "key_absences" not in injuries:
        injuries["key_absences"] = ""
    injuries["key_absences"] = injuries["key_absences"].fillna("").astype(str)

    adjustment_mode = ", ".join(sorted(quality["adjustment_mode"].dropna().astype(str).unique().tolist())) or "unknown"
    adjustment_stats = pd.DataFrame(
        [
            {
                "min": round(float(quality["squad_quality_adjustment"].min()), 4),
                "max": round(float(quality["squad_quality_adjustment"].max()), 4),
                "mean": round(float(quality["squad_quality_adjustment"].mean()), 4),
            }
        ]
    )
    top10 = quality.nlargest(10, "squad_quality_adjustment")[["team", "squad_quality_adjustment"]].round(4)
    bottom10 = quality.nsmallest(10, "squad_quality_adjustment")[["team", "squad_quality_adjustment"]].round(4)
    injury_top = injuries.nlargest(5, "injury_impact_score")[["team", "injury_impact_score", "key_absences"]].round(4)
    youngest = quality.nsmallest(1, "avg_age")[["team", "avg_age"]].round(2)
    oldest = quality.nlargest(1, "avg_age")[["team", "avg_age"]].round(2)
    top10_value = quality.dropna(subset=["squad_value_eur"]).nlargest(10, "squad_value_eur")[
        ["team", "squad_value_eur"]
    ].copy()
    if not top10_value.empty:
        top10_value["squad_value_eur"] = top10_value["squad_value_eur"].map(_format_value)
    value_fallback_teams = quality.loc[quality["squad_value_eur"].isna(), ["team"]].copy()
    market_fallback_text = (
        "Market value fallback teams: none"
        if value_fallback_teams.empty
        else "Market value fallback teams:\n" + value_fallback_teams["team"].to_string(index=False)
    )
    has_real_injury_data = "injuries" in adjustment_mode
    injury_note = (
        "Real injury_report.csv was detected and injury_penalty was included."
        if has_real_injury_data
        else "No real injury_report.csv was found. Injury penalty is neutral for all teams."
    )

    valid_values = quality.dropna(subset=["squad_value_eur"]).copy()
    if valid_values.empty:
        most_valuable = pd.DataFrame([{"team": "n/a", "squad_value_eur": "n/a"}])
        least_valuable = pd.DataFrame([{"team": "n/a", "squad_value_eur": "n/a"}])
    else:
        most_valuable = valid_values.nlargest(1, "squad_value_eur")[["team", "squad_value_eur"]].copy()
        least_valuable = valid_values.nsmallest(1, "squad_value_eur")[["team", "squad_value_eur"]].copy()
        most_valuable["squad_value_eur"] = most_valuable["squad_value_eur"].map(_format_value)
        least_valuable["squad_value_eur"] = least_valuable["squad_value_eur"].map(_format_value)

    comparisons = []
    comparison_matches = [
        ("France", "Senegal"),
        ("Germany", "Cura\u00e7ao"),
        ("Argentina", "Algeria"),
        ("Netherlands", "Japan"),
        ("Ecuador", "Germany"),
    ]
    for team_a, team_b in comparison_matches:
        if team_a not in model.features or team_b not in model.features:
            comparisons.append(
                {
                    "match": f"{team_a} vs {team_b}",
                    "base_lambda_a": "n/a",
                    "base_lambda_b": "n/a",
                    "adjusted_lambda_a": "n/a",
                    "adjusted_lambda_b": "n/a",
                }
            )
            continue
        host_country = _host_country_for(fixture, team_a, team_b)
        base_a, base_b = model.expected_goals(team_a, team_b, host_country)
        adjusted_a, adjusted_b = model.expected_goals(
            team_a,
            team_b,
            host_country,
            squad_adj_a=float(adjustments.get(team_a, 1.0)),
            squad_adj_b=float(adjustments.get(team_b, 1.0)),
        )
        comparisons.append(
            {
                "match": f"{team_a} vs {team_b}",
                "base_lambda_a": round(base_a, 4),
                "base_lambda_b": round(base_b, 4),
                "adjusted_lambda_a": round(adjusted_a, 4),
                "adjusted_lambda_b": round(adjusted_b, 4),
            }
        )
    comparisons_df = pd.DataFrame(comparisons)

    print("\nSquad quality summary")
    print(f"Adjustment mode: {adjustment_mode}")
    print("Top 5 equipos por squad_quality_adjustment:")
    print(top10.head(5).to_string(index=False))
    print("\nBottom 5 equipos por squad_quality_adjustment:")
    print(bottom10.head(5).to_string(index=False))
    print(f"\n{market_fallback_text}")
    print(f"\nInjury data: {injury_note}")
    if has_real_injury_data:
        print("\nEquipos con mayor injury_impact_score:")
        print(injury_top.to_string(index=False))
    print("\nEquipo mas joven:")
    print(youngest.to_string(index=False))
    print("\nEquipo mas veterano:")
    print(oldest.to_string(index=False))
    print("\nEquipo mas valioso:")
    print(most_valuable.to_string(index=False))
    print("\nEquipo menos valioso:")
    print(least_valuable.to_string(index=False))
    print("\nComparacion de lambdas antes/despues:")
    print(comparisons_df.to_string(index=False))

    report = "\n\n".join(
        [
            "# Squad Quality Report",
            f"## Adjustment Mode\n{adjustment_mode}",
            "## Adjustment Range\n" + _markdown_table(adjustment_stats, ["min", "max", "mean"]),
            "## Top 10 Squad Quality\n" + _markdown_table(top10, ["team", "squad_quality_adjustment"]),
            "## Bottom 10 Squad Quality\n" + _markdown_table(bottom10, ["team", "squad_quality_adjustment"]),
            "## Top 10 Squad Value\n" + _markdown_table(top10_value, ["team", "squad_value_eur"]),
            "## Market Value Fallback Teams\n"
            + (
                "Market value fallback teams: none"
                if value_fallback_teams.empty
                else _markdown_table(value_fallback_teams, ["team"])
            ),
            f"## Injury data\n{injury_note}",
            *(
                ["## Highest Injury Impact\n" + _markdown_table(injury_top, ["team", "injury_impact_score", "key_absences"])]
                if has_real_injury_data
                else []
            ),
            "## Youngest Team\n" + _markdown_table(youngest, ["team", "avg_age"]),
            "## Oldest Team\n" + _markdown_table(oldest, ["team", "avg_age"]),
            "## Most Valuable Team\n" + _markdown_table(most_valuable, ["team", "squad_value_eur"]),
            "## Least Valuable Team\n" + _markdown_table(least_valuable, ["team", "squad_value_eur"]),
            "## Lambda Comparisons\n"
            + _markdown_table(
                comparisons_df,
                ["match", "base_lambda_a", "base_lambda_b", "adjusted_lambda_a", "adjusted_lambda_b"],
            ),
        ]
    )
    destination = root_path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(report + "\n", encoding="utf-8")


def run(download: bool, simulations: int | None, config_path: str = "config.yaml") -> None:
    config = load_config(config_path)
    paths = config["paths"]

    if download or not _exists(paths["historical_results"]):
        print("Downloading historical results...")
        download_results(config["data"]["results_url"], paths["historical_results"])

    if download or not _exists(paths["fifa_rankings"]):
        print("Writing FIFA ranking snapshot...")
        write_fifa_rankings(paths["fifa_rankings"])

    if download or not _exists(paths["elo_ratings"]):
        print("Downloading Elo ratings...")
        download_elo(paths["elo_ratings"], config["data"]["elo_base_url"])

    print("Building fixture...")
    build_fixture(paths["historical_results"], paths["fixture"])

    print("Loading datasets...")
    results = load_results(paths["historical_results"])
    fixture = load_fixture(paths["fixture"])
    elo = load_elo(paths["elo_ratings"])
    fifa = load_fifa_rankings(paths["fifa_rankings"])

    print("Building team strengths...")
    strength = build_team_strengths(
        results,
        elo,
        fifa,
        config,
        processed_matches_path=paths["processed_matches"],
        team_features_path=paths["team_features"],
    )

    print("Predicting matches...")
    squad_quality, injury_impact = _load_or_build_squad_quality(paths, config, fixture)
    squad_adjustments = adjustment_map(squad_quality)
    model = PoissonGoalsModel(strength.teams, config)
    predictions = model.predict_fixture(fixture, squad_quality_adjustments=squad_adjustments)
    write_csv(predictions, paths["predictions"])

    n_simulations = int(simulations or config["simulation"]["n_simulations"])
    print(f"Running {n_simulations:,} group-stage simulations...")
    sim = run_group_stage_simulation(
        fixture=fixture,
        model=model,
        team_features=strength.teams,
        n_simulations=n_simulations,
        seed=int(config["project"]["random_seed"]),
        squad_quality_adjustments=squad_adjustments,
        fair_play_fallback=int(config.get("simulation", {}).get("fair_play_fallback", 0)),
    )
    write_csv(sim.expected_tables, paths["expected_tables"])
    write_csv(sim.qualification, paths["qualification"])
    write_csv(sim.best_thirds, paths["best_thirds"])

    print("Generating report and figures...")
    plot_group_probabilities(sim.qualification, paths["figures_dir"])
    generate_markdown_report(
        predictions,
        sim.expected_tables,
        sim.qualification,
        sim.best_thirds,
        paths["report"],
        n_simulations,
    )
    _write_and_print_squad_quality_report(
        squad_quality,
        injury_impact,
        model,
        fixture,
        squad_adjustments,
        _path(paths, "squad_quality_report", "outputs/squad_quality_report.md"),
    )

    print("Done.")
    print(f"- {root_path(paths['predictions'])}")
    print(f"- {root_path(paths['expected_tables'])}")
    print(f"- {root_path(paths['qualification'])}")
    print(f"- {root_path(paths['best_thirds'])}")
    print(f"- {root_path(paths['report'])}")
    print(f"- {root_path(_path(paths, 'squad_quality_report', 'outputs/squad_quality_report.md'))}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict and simulate the 2026 World Cup group stage.")
    parser.add_argument("--download", action="store_true", help="Refresh raw data before running.")
    parser.add_argument("--simulations", type=int, default=None, help="Override Monte Carlo simulation count.")
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(download=args.download, simulations=args.simulations, config_path=args.config)


if __name__ == "__main__":
    main()
