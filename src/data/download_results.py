from __future__ import annotations

from pathlib import Path
from urllib.request import urlretrieve

from src.config import ensure_parent


def download_results(url: str, output_path: str | Path) -> Path:
    destination = ensure_parent(output_path)
    urlretrieve(url, destination)
    return destination


def main() -> None:
    from src.config import load_config

    config = load_config()
    download_results(config["data"]["results_url"], config["paths"]["historical_results"])


if __name__ == "__main__":
    main()
