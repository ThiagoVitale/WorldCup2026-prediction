from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.config import root_path


def plot_group_probabilities(qualification: pd.DataFrame, figures_dir: str | Path) -> list[Path]:
    out_dir = root_path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for group, group_df in qualification.groupby("group", sort=True):
        plot_df = group_df.sort_values("prob_qualify", ascending=True)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.barh(plot_df["team"], plot_df["prob_qualify"], color="#2f6f73")
        ax.set_xlim(0, 1)
        ax.set_xlabel("Probability")
        ax.set_title(f"Group {group} qualification probability")
        ax.grid(axis="x", alpha=0.25)
        for i, value in enumerate(plot_df["prob_qualify"]):
            ax.text(min(value + 0.01, 0.98), i, f"{value:.1%}", va="center", fontsize=9)
        fig.tight_layout()
        path = out_dir / f"group_{group}_qualification.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        written.append(path)

    return written
