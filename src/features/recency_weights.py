from __future__ import annotations

import numpy as np
import pandas as pd


def recency_weight(dates: pd.Series, as_of: str, half_life_days: float) -> pd.Series:
    as_of_date = pd.Timestamp(as_of)
    age_days = (as_of_date - pd.to_datetime(dates)).dt.days.clip(lower=0)
    return pd.Series(np.power(0.5, age_days / half_life_days), index=dates.index)
