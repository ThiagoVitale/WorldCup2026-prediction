from __future__ import annotations

import numpy as np


def simulate_goals(lambda_a: float, lambda_b: float, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    return rng.poisson(lambda_a, size=n), rng.poisson(lambda_b, size=n)
