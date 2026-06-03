from __future__ import annotations

import pandas as pd

from src.features.squad_quality import (
    build_injury_impact,
    build_squad_quality_adjustments,
    normalize_to_range,
)
from src.run_pipeline import _is_stale_squad_quality
from src.run_pipeline import _write_and_print_squad_quality_report


def test_build_injury_impact_applies_position_weights_status_and_cap(tmp_path) -> None:
    injury_report_path = tmp_path / "injury_report.csv"
    output_path = tmp_path / "injury_impact.csv"
    pd.DataFrame(
        [
            {
                "team": "A",
                "player_name": "Keeper",
                "position": "goalkeeper",
                "injury_type": "reported",
                "status": "out",
                "source_url": "https://example.test/1",
                "scrape_date": "2026-06-01",
            },
            {
                "team": "A",
                "player_name": "Forward",
                "position": "forward",
                "injury_type": "reported",
                "status": "doubtful",
                "source_url": "https://example.test/2",
                "scrape_date": "2026-06-01",
            },
            {
                "team": "A",
                "player_name": "Defender",
                "position": "defender",
                "injury_type": "reported",
                "status": "out",
                "source_url": "https://example.test/3",
                "scrape_date": "2026-06-01",
            },
            {
                "team": "A",
                "player_name": "Midfielder",
                "position": "midfielder",
                "injury_type": "reported",
                "status": "out",
                "source_url": "https://example.test/4",
                "scrape_date": "2026-06-01",
            },
            {
                "team": "A",
                "player_name": "Unknown",
                "position": "unknown",
                "injury_type": "reported",
                "status": "out",
                "source_url": "https://example.test/5",
                "scrape_date": "2026-06-01",
            },
            {
                "team": "A",
                "player_name": "Second Keeper",
                "position": "goalkeeper",
                "injury_type": "reported",
                "status": "out",
                "source_url": "https://example.test/6",
                "scrape_date": "2026-06-01",
            },
        ]
    ).to_csv(injury_report_path, index=False)

    result = build_injury_impact(
        injury_report_path=injury_report_path,
        output_path=output_path,
        teams=["A", "B"],
        config={"paths": {"scraping_log": str(tmp_path / "scraping_log.txt")}},
    )

    team_a = result[result["team"] == "A"].iloc[0]
    team_b = result[result["team"] == "B"].iloc[0]
    assert team_a["n_confirmed_out"] == 5
    assert team_a["n_doubtful"] == 1
    assert team_a["injury_impact_score"] == 0.25
    assert team_b["injury_impact_score"] == 0.0
    assert team_b["key_absences"] == ""


def _write_squad_features(path) -> None:
    pd.DataFrame(
        [
            {
                "team": "A",
                "avg_age": 27.0,
                "avg_height_cm": 181.0,
                "squad_size": 26,
                "n_goalkeepers": 3,
                "n_defenders": 8,
                "n_midfielders": 8,
                "n_forwards": 7,
                "coach_name": "Coach A",
            },
            {
                "team": "B",
                "avg_age": 31.0,
                "avg_height_cm": 184.0,
                "squad_size": 26,
                "n_goalkeepers": 3,
                "n_defenders": 8,
                "n_midfielders": 8,
                "n_forwards": 7,
                "coach_name": "Coach B",
            },
            {
                "team": "C",
                "avg_age": 23.0,
                "avg_height_cm": 179.0,
                "squad_size": 26,
                "n_goalkeepers": 3,
                "n_defenders": 8,
                "n_midfielders": 8,
                "n_forwards": 7,
                "coach_name": "Coach C",
            },
        ]
    ).to_csv(path, index=False)


def _write_transfermarkt(path) -> None:
    pd.DataFrame(
        [
            {
                "team": "A",
                "total_squad_value_eur": 1_000_000_000,
                "top_player_value_eur": 100_000_000,
                "top_player_name": "",
                "scrape_date": "2026-06-03",
            },
            {
                "team": "B",
                "total_squad_value_eur": 100_000_000,
                "top_player_value_eur": 20_000_000,
                "top_player_name": "",
                "scrape_date": "2026-06-03",
            },
            {
                "team": "C",
                "total_squad_value_eur": 300_000_000,
                "top_player_value_eur": 30_000_000,
                "top_player_name": "",
                "scrape_date": "2026-06-03",
            },
        ]
    ).to_csv(path, index=False)


def _write_injury_impact(path) -> None:
    pd.DataFrame(
        [
            {
                "team": "A",
                "n_confirmed_out": 1,
                "n_doubtful": 0,
                "injury_impact_score": 0.08,
                "key_absences": "Player A",
            },
            {
                "team": "B",
                "n_confirmed_out": 0,
                "n_doubtful": 0,
                "injury_impact_score": 0.0,
                "key_absences": "",
            },
            {
                "team": "C",
                "n_confirmed_out": 2,
                "n_doubtful": 0,
                "injury_impact_score": 0.16,
                "key_absences": "Player C1; Player C2",
            },
        ]
    ).to_csv(path, index=False)


def _write_real_injury_report(path) -> None:
    pd.DataFrame(
        [
            {
                "team": "A",
                "player_name": "Player A",
                "position": "goalkeeper",
                "injury_type": "reported",
                "status": "out",
                "source_url": "https://example.test/a",
                "scrape_date": "2026-06-01",
            }
        ]
    ).to_csv(path, index=False)


def _build_quality(tmp_path, transfermarkt_exists: bool, injury_report_real: bool):
    squad_features_path = tmp_path / "squad_features.csv"
    transfermarkt_path = tmp_path / "transfermarkt_values.csv"
    injury_impact_path = tmp_path / "injury_impact.csv"
    injury_report_path = tmp_path / "injury_report.csv"
    output_path = tmp_path / "squad_quality.csv"

    _write_squad_features(squad_features_path)
    _write_injury_impact(injury_impact_path)
    if transfermarkt_exists:
        _write_transfermarkt(transfermarkt_path)
    if injury_report_real:
        _write_real_injury_report(injury_report_path)

    return build_squad_quality_adjustments(
        squad_features_path=squad_features_path,
        transfermarkt_path=transfermarkt_path,
        injury_impact_path=injury_impact_path,
        output_path=output_path,
        config={
            "teams": ["A", "B", "C"],
            "paths": {
                "injury_report": str(injury_report_path),
                "scraping_log": str(tmp_path / "scraping_log.txt"),
            },
        },
    )


def test_no_market_and_no_real_injuries_uses_neutral_adjustment(tmp_path) -> None:
    result = _build_quality(tmp_path, transfermarkt_exists=False, injury_report_real=False)

    assert set(result["team"]) == {"A", "B", "C"}
    assert (result["squad_quality_adjustment"] == 1.0).all()
    assert (result["adjustment_mode"] == "no_external_data_adjustment_1_0").all()


def test_market_only_uses_conservative_range(tmp_path) -> None:
    result = _build_quality(tmp_path, transfermarkt_exists=True, injury_report_real=False)

    assert result["squad_quality_adjustment"].between(0.94, 1.06).all()
    assert result["squad_quality_adjustment"].nunique() > 1
    assert (result["injury_penalty"] == 1.0).all()
    assert (result["adjustment_mode"] == "market_only_adjustment_0_94_1_06").all()


def test_market_and_real_injuries_use_full_range(tmp_path) -> None:
    result = _build_quality(tmp_path, transfermarkt_exists=True, injury_report_real=True)

    assert result["squad_quality_adjustment"].between(0.88, 1.12).all()
    assert (result["adjustment_mode"] == "market_and_injuries_adjustment_0_88_1_12").all()


def test_real_injuries_only_penalize_between_0_94_and_1_00(tmp_path) -> None:
    result = _build_quality(tmp_path, transfermarkt_exists=False, injury_report_real=True)

    assert result["squad_quality_adjustment"].between(0.94, 1.00).all()
    assert result["squad_quality_adjustment"].max() == 1.0
    assert (result["adjustment_mode"] == "injuries_only_adjustment_0_94_1_00").all()


def test_age_alone_never_changes_adjustment(tmp_path) -> None:
    result = _build_quality(tmp_path, transfermarkt_exists=False, injury_report_real=False)

    assert result["age_score"].nunique() > 1
    assert (result["squad_quality_adjustment"] == 1.0).all()


def test_normalize_to_range_returns_one_when_raw_scores_are_equal() -> None:
    result = normalize_to_range(pd.Series([0.5, 0.5, 0.5]), 0.94, 1.06)

    assert result.tolist() == [1.0, 1.0, 1.0]


def test_squad_quality_is_stale_when_squad_features_is_newer(tmp_path) -> None:
    squad_quality_path = tmp_path / "squad_quality.csv"
    squad_features_path = tmp_path / "squad_features.csv"
    transfermarkt_path = tmp_path / "transfermarkt_values.csv"

    pd.DataFrame([{"team": "A", "adjustment_mode": "market_only_adjustment_0_94_1_06"}]).to_csv(
        squad_quality_path,
        index=False,
    )
    pd.DataFrame([{"team": "A"}]).to_csv(transfermarkt_path, index=False)
    pd.DataFrame([{"team": "A"}]).to_csv(squad_features_path, index=False)

    old_time = 1_700_000_000
    new_time = old_time + 10
    squad_quality_path.touch()
    transfermarkt_path.touch()
    squad_features_path.touch()
    import os

    os.utime(squad_quality_path, (old_time, old_time))
    os.utime(transfermarkt_path, (old_time, old_time))
    os.utime(squad_features_path, (new_time, new_time))

    assert _is_stale_squad_quality(
        str(squad_quality_path),
        {
            "squad_features": str(squad_features_path),
            "transfermarkt_values": str(transfermarkt_path),
            "injury_report": str(tmp_path / "injury_report.csv"),
        },
    )


def test_squad_quality_is_stale_when_transfermarkt_values_is_newer(tmp_path) -> None:
    squad_quality_path = tmp_path / "squad_quality.csv"
    squad_features_path = tmp_path / "squad_features.csv"
    transfermarkt_path = tmp_path / "transfermarkt_values.csv"

    pd.DataFrame([{"team": "A", "adjustment_mode": "market_only_adjustment_0_94_1_06"}]).to_csv(
        squad_quality_path,
        index=False,
    )
    pd.DataFrame([{"team": "A"}]).to_csv(squad_features_path, index=False)
    pd.DataFrame([{"team": "A"}]).to_csv(transfermarkt_path, index=False)

    old_time = 1_700_000_000
    new_time = old_time + 10
    import os

    os.utime(squad_quality_path, (old_time, old_time))
    os.utime(squad_features_path, (old_time, old_time))
    os.utime(transfermarkt_path, (new_time, new_time))

    assert _is_stale_squad_quality(
        str(squad_quality_path),
        {
            "squad_features": str(squad_features_path),
            "transfermarkt_values": str(transfermarkt_path),
            "injury_report": str(tmp_path / "injury_report.csv"),
        },
    )


def test_squad_quality_report_omits_zero_injury_ranking_without_real_injury_data(tmp_path, capsys) -> None:
    squad_quality = pd.DataFrame(
        [
            {
                "team": "A",
                "avg_age": 27.0,
                "squad_value_eur": 100_000_000,
                "squad_value_score": 0.5,
                "age_score": 1.0,
                "injury_penalty": 1.0,
                "squad_quality_adjustment": 1.0,
                "key_absences": "",
                "adjustment_mode": "market_only_adjustment_0_94_1_06",
            },
            {
                "team": "B",
                "avg_age": 28.0,
                "squad_value_eur": 90_000_000,
                "squad_value_score": 0.4,
                "age_score": 0.95,
                "injury_penalty": 1.0,
                "squad_quality_adjustment": 0.99,
                "key_absences": "",
                "adjustment_mode": "market_only_adjustment_0_94_1_06",
            },
        ]
    )
    injury_impact = pd.DataFrame(
        [
            {"team": "A", "injury_impact_score": 0.0, "key_absences": ""},
            {"team": "B", "injury_impact_score": 0.0, "key_absences": ""},
        ]
    )

    class FakeModel:
        features = {}

    output_path = tmp_path / "squad_quality_report.md"
    _write_and_print_squad_quality_report(
        squad_quality=squad_quality,
        injury_impact=injury_impact,
        model=FakeModel(),
        fixture=pd.DataFrame(columns=["team_a", "team_b", "host_country"]),
        adjustments={"A": 1.0, "B": 0.99},
        output_path=str(output_path),
    )

    report = output_path.read_text(encoding="utf-8")
    assert "## Injury data" in report
    assert "No real injury_report.csv was found. Injury penalty is neutral for all teams." in report
    assert "## Highest Injury Impact" not in report
    assert "Equipos con mayor injury_impact_score" not in capsys.readouterr().out
