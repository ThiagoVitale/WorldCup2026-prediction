from __future__ import annotations
def dixon_coles_correction(score_a: int, score_b: int, lambda_a: float, lambda_b: float, rho: float) -> float:
    """
    Aplica el factor de corrección Dixon-Coles a scorelines bajos.
    rho es el parámetro de correlación (negativo típicamente).
    
    Para (score_a, score_b):
    - (0,0): 1 - lambda_a * lambda_b * rho
    - (1,0): 1 + lambda_b * rho
    - (0,1): 1 + lambda_a * rho
    - (1,1): 1 - rho
    - cualquier otro: 1.0 (sin corrección)
    """
    if score_a == 0 and score_b == 0:
        return 1.0 - lambda_a * lambda_b * rho
    elif score_a == 1 and score_b == 0:
        return 1.0 + lambda_b * rho
    elif score_a == 0 and score_b == 1:
        return 1.0 + lambda_a * rho
    elif score_a == 1 and score_b == 1:
        return 1.0 - rho
    return 1.0


class DixonColesModel:
    """Legacy placeholder kept for compatibility with earlier experiments.

    The production Dixon-Coles low-score correction is applied by
    ``PoissonGoalsModel`` through ``dixon_coles_correction`` in this module.
    This class is not used by the pipeline and remains only as a compatibility
    marker for old exploratory code that imported a model-shaped object.
    """

    def fit(self, *args, **kwargs):
        raise NotImplementedError("Standalone DixonColesModel fitting is not implemented.")

    def predict_match(self, *args, **kwargs):
        raise NotImplementedError("Use PoissonGoalsModel; Dixon-Coles correction is applied there.")
