from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import ensure_parent


def _pct(value: float) -> str:
    return f"{value:.1%}"


def generate_markdown_report(
    predictions: pd.DataFrame,
    expected_tables: pd.DataFrame,
    qualification: pd.DataFrame,
    best_thirds: pd.DataFrame,
    path: str | Path,
    n_simulations: int,
) -> Path:
    lines: list[str] = []
    lines.append("# Prediccion fase de grupos Mundial 2026")
    lines.append("")
    lines.append(f"Simulaciones Monte Carlo: `{n_simulations:,}`")
    lines.append("")
    lines.append("## Favoritos por grupo")
    lines.append("")
    for group, group_df in qualification.groupby("group", sort=True):
        ordered = group_df.sort_values("prob_qualify", ascending=False)
        leader = ordered.iloc[0]
        lines.append(
            f"- Grupo {group}: {leader['team']} lidera en probabilidad de clasificar "
            f"({_pct(float(leader['prob_qualify']))}) y de terminar 1ro "
            f"({_pct(float(leader['prob_finish_1']))})."
        )

    lines.append("")
    lines.append("## Partidos con mayor incertidumbre")
    lines.append("")
    tmp = predictions.copy()
    tmp["max_outcome_prob"] = tmp[["prob_team_a_win", "prob_draw", "prob_team_b_win"]].max(axis=1)
    for _, row in tmp.sort_values("max_outcome_prob").head(10).iterrows():
        lines.append(
            f"- Grupo {row['group']}: {row['team_a']} vs {row['team_b']} "
            f"({row['prob_team_a_win']:.1%}/{row['prob_draw']:.1%}/{row['prob_team_b_win']:.1%}), "
            f"marcador modal {row['most_likely_score']}."
        )

    lines.append("")
    lines.append("## Mejores terceros")
    lines.append("")
    thirds = best_thirds.sort_values("prob_qualify_as_third", ascending=False).head(12)
    for _, row in thirds.iterrows():
        lines.append(
            f"- {row['team']} (Grupo {row['group']}): "
            f"3ro {_pct(float(row['prob_finish_third']))}, "
            f"clasifica como 3ro {_pct(float(row['prob_qualify_as_third']))}."
        )

    lines.append("")
    lines.append("## Tablas esperadas")
    for group, group_df in expected_tables.groupby("group", sort=True):
        lines.append("")
        lines.append(f"### Grupo {group}")
        lines.append("")
        lines.append("| Equipo | Pts esp. | GF esp. | GC esp. | DG esp. | 1ro | 2do | 3ro | 4to |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for _, row in group_df.sort_values("expected_points", ascending=False).iterrows():
            lines.append(
                f"| {row['team']} | {row['expected_points']:.2f} | "
                f"{row['expected_goals_for']:.2f} | {row['expected_goals_against']:.2f} | "
                f"{row['expected_goal_difference']:.2f} | "
                f"{_pct(float(row['prob_finish_1']))} | {_pct(float(row['prob_finish_2']))} | "
                f"{_pct(float(row['prob_finish_3']))} | {_pct(float(row['prob_finish_4']))} |"
            )

    destination = ensure_parent(path)
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return destination
