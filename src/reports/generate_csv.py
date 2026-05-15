from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import ensure_parent


def write_csv(df: pd.DataFrame, path: str | Path) -> Path:
    destination = ensure_parent(path)
    df.to_csv(destination, index=False, encoding="utf-8")
    return destination
