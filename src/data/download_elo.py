from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import pandas as pd

from src.config import ensure_parent
from src.teams import ELO_SLUGS, tournament_teams


@dataclass(frozen=True)
class EloSnapshot:
    team: str
    elo: float
    elo_rank: int
    date: str
    source_url: str
    team_code: str


def _fetch_tsv(url: str) -> str:
    with urlopen(url, timeout=30) as response:
        return response.read().decode("utf-8", errors="replace")


def _parse_team_snapshot(team: str, base_url: str) -> EloSnapshot:
    slug = ELO_SLUGS[team]
    url = f"{base_url.rstrip('/')}/{slug}.tsv"
    text = _fetch_tsv(url)
    rows = [line.split("\t") for line in text.splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"No Elo rows returned for {team} from {url}")

    latest = rows[-1]
    if len(latest) < 16:
        raise ValueError(f"Unexpected Elo row format for {team}: {latest}")
    codes = [row[3] for row in rows if len(row) > 4] + [row[4] for row in rows if len(row) > 4]
    counts = pd.Series(codes).value_counts()
    latest_codes = [latest[3], latest[4]]
    team_code = max(latest_codes, key=lambda code: int(counts.get(code, 0)))

    if latest[3] == team_code:
        elo = float(latest[10])
        rank = int(latest[14])
    elif latest[4] == team_code:
        elo = float(latest[11])
        rank = int(latest[15])
    else:
        raise ValueError(f"Could not find team code {team_code} in latest row for {team}")

    date = f"{latest[0]}-{latest[1]}-{latest[2]}"
    return EloSnapshot(team=team, elo=elo, elo_rank=rank, date=date, source_url=url, team_code=team_code)


def download_elo(output_path: str | Path, base_url: str = "https://www.eloratings.net") -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    failures: list[str] = []

    for team in tournament_teams():
        try:
            rows.append(_parse_team_snapshot(team, base_url).__dict__)
        except (HTTPError, URLError, TimeoutError, ValueError) as exc:
            failures.append(f"{team}: {exc}")

    if failures:
        raise RuntimeError("Could not fetch Elo ratings:\n" + "\n".join(failures))

    df = pd.DataFrame(rows).sort_values("elo_rank")
    destination = ensure_parent(output_path)
    df.to_csv(destination, index=False, encoding="utf-8")
    return df


def main() -> None:
    from src.config import load_config

    config = load_config()
    download_elo(config["paths"]["elo_ratings"], config["data"]["elo_base_url"])


if __name__ == "__main__":
    main()
