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
    """Placeholder for a future low-score correlation correction.

    The current production model intentionally uses independent Poisson goals.
    This class marks the extension point for estimating rho and applying the
    Dixon-Coles adjustment to 0-0, 1-0, 0-1, and 1-1 scorelines.
    """

    def fit(self, *args, **kwargs):
        raise NotImplementedError("Dixon-Coles fitting is not implemented yet.")

    def predict_match(self, *args, **kwargs):
        raise NotImplementedError("Use PoissonGoalsModel until Dixon-Coles is implemented.")
