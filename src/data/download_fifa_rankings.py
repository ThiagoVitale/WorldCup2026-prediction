from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import ensure_parent
from src.teams import FIFA_RANKING_APRIL_2026


def write_fifa_rankings(output_path: str | Path) -> pd.DataFrame:
    rows = [
        {
            "team": team,
            "fifa_rank": rank,
            "ranking_date": "2026-04-01",
            "source": "FIFA/Coca-Cola Men's World Ranking snapshot, April 2026",
        }
        for team, rank in FIFA_RANKING_APRIL_2026.items()
    ]
    df = pd.DataFrame(rows).sort_values("fifa_rank")
    destination = ensure_parent(output_path)
    df.to_csv(destination, index=False, encoding="utf-8")
    return df


def main() -> None:
    from src.config import load_config

    config = load_config()
    write_fifa_rankings(config["paths"]["fifa_rankings"])


if __name__ == "__main__":
    main()
