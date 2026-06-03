import pandas as pd
import numpy as np
from scipy.stats import poisson
import yaml
import sys

# Load current config to see what was used
with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)
rho = float(config["model"]["poisson"].get("rho", 0.0))

df = pd.read_csv('outputs/predictions.csv')

def dixon_coles_correction(score_a, score_b, lambda_a, lambda_b, r):
    if score_a == 0 and score_b == 0:
        return max(0.0, 1.0 - lambda_a * lambda_b * r)
    elif score_a == 1 and score_b == 0:
        return max(0.0, 1.0 + lambda_b * r)
    elif score_a == 0 and score_b == 1:
        return max(0.0, 1.0 + lambda_a * r)
    elif score_a == 1 and score_b == 1:
        return max(0.0, 1.0 - r)
    return 1.0

results = []

for _, row in df.iterrows():
    ta = row['team_a']
    tb = row['team_b']
    la = row['expected_goals_team_a']
    lb = row['expected_goals_team_b']
    
    max_goals = 10
    goals = np.arange(max_goals + 1)
    probs_a = poisson.pmf(goals, la)
    probs_b = poisson.pmf(goals, lb)
    matrix = np.outer(probs_a, probs_b)
    
    if rho != 0.0:
        for i in range(min(2, max_goals + 1)):
            for j in range(min(2, max_goals + 1)):
                matrix[i, j] *= dixon_coles_correction(i, j, la, lb, rho)
                
    matrix = matrix / matrix.sum()
    
    p11 = matrix[1, 1]
    p10 = matrix[1, 0]
    p01 = matrix[0, 1]
    
    diff = p11 - max(p10, p01)
    
    results.append({
        'match': f"{ta} vs {tb}",
        'la': la,
        'lb': lb,
        'p11': p11,
        'p10': p10,
        'p01': p01,
        'diff': diff
    })

res_df = pd.DataFrame(results)

print("--- TOP 10 donde 1-1 gana por más margen a 1-0/0-1 ---")
top_11 = res_df.sort_values('diff', ascending=False).head(10)
for _, r in top_11.iterrows():
    print(f"{r['match']:<30} la: {r['la']:.2f}, lb: {r['lb']:.2f} | P(1-1): {r['p11']:.3f}, P(1-0): {r['p10']:.3f}, P(0-1): {r['p01']:.3f} | Diff: {r['diff']:.3f}")

print("\n--- TOP 10 donde 1-0 u 0-1 gana por más margen a 1-1 ---")
top_other = res_df.sort_values('diff', ascending=True).head(10)
for _, r in top_other.iterrows():
    print(f"{r['match']:<30} la: {r['la']:.2f}, lb: {r['lb']:.2f} | P(1-1): {r['p11']:.3f}, P(1-0): {r['p10']:.3f}, P(0-1): {r['p01']:.3f} | Diff: {r['diff']:.3f}")

