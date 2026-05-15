from __future__ import annotations

import argparse
from pathlib import Path

from src.config import load_config, root_path
from src.data.build_fixture import build_fixture
from src.data.download_elo import download_elo
from src.data.download_fifa_rankings import write_fifa_rankings
from src.data.download_results import download_results
from src.data.load_datasets import load_elo, load_fifa_rankings, load_fixture, load_results
from src.features.team_strength import build_team_strengths
from src.models.poisson_model import PoissonGoalsModel
from src.reports.generate_csv import write_csv
from src.reports.generate_markdown import generate_markdown_report
from src.reports.plot_groups import plot_group_probabilities
from src.simulation.group_simulator import run_group_stage_simulation


def _exists(path: str) -> bool:
    return root_path(path).exists()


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
    model = PoissonGoalsModel(strength.teams, config)
    predictions = model.predict_fixture(fixture)
    write_csv(predictions, paths["predictions"])

    n_simulations = int(simulations or config["simulation"]["n_simulations"])
    print(f"Running {n_simulations:,} group-stage simulations...")
    sim = run_group_stage_simulation(
        fixture=fixture,
        model=model,
        team_features=strength.teams,
        n_simulations=n_simulations,
        seed=int(config["project"]["random_seed"]),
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

    print("Done.")
    print(f"- {root_path(paths['predictions'])}")
    print(f"- {root_path(paths['expected_tables'])}")
    print(f"- {root_path(paths['qualification'])}")
    print(f"- {root_path(paths['best_thirds'])}")
    print(f"- {root_path(paths['report'])}")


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
