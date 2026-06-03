import pandas as pd

df_teams = pd.read_csv('data/processed/team_features.csv')
df_pred = pd.read_csv('outputs/predictions.csv')

# attack_strength
df_atk = df_teams.sort_values('attack_strength', ascending=False)
print("--- Attack Strength ordenado ---")
for _, r in df_atk.iterrows():
    print(f"{r['team']:<25} {r['attack_strength']:.3f}")

print("\n--- Top 5 Attack ---")
for _, r in df_atk.head(5).iterrows(): print(f"{r['team']}: {r['attack_strength']:.3f}")

print("\n--- Bottom 5 Attack ---")
for _, r in df_atk.tail(5).iterrows(): print(f"{r['team']}: {r['attack_strength']:.3f}")

# defense_weakness
df_def = df_teams.sort_values('defense_weakness', ascending=True) # lower is better, so asc or desc? User asked "ordenados". I'll do ascending
print("\n--- Defense Weakness ordenado (menor a mayor, menor = mejor) ---")
for _, r in df_def.iterrows():
    print(f"{r['team']:<25} {r['defense_weakness']:.3f}")

over_180 = (df_teams['attack_strength'] > 1.80).sum()
under_060 = (df_teams['attack_strength'] < 0.60).sum()
print(f"\nEquipos con attack > 1.80: {over_180}")
print(f"Equipos con attack < 0.60: {under_060}")

# Lambdas
matches = [
    ("Germany", "Curaçao"),
    ("Brazil", "Haiti"),
    ("France", "Senegal"),
    ("Argentina", "Algeria"),
    ("Netherlands", "Japan"),
    ("Belgium", "Iran")
]

print("\n--- LAMBDAS DE PARTIDOS ESPECÍFICOS ---")
for a, b in matches:
    match = df_pred[((df_pred['team_a'] == a) & (df_pred['team_b'] == b)) | ((df_pred['team_a'] == b) & (df_pred['team_b'] == a))]
    if not match.empty:
        r = match.iloc[0]
        la = r['expected_goals_team_a'] if r['team_a'] == a else r['expected_goals_team_b']
        lb = r['expected_goals_team_b'] if r['team_a'] == a else r['expected_goals_team_a']
        print(f"{a} vs {b}: lambda_{a} = {la:.3f}, lambda_{b} = {lb:.3f}")

print(f"\nPromedio prob_draw: {df_pred['prob_draw'].mean():.4f}")
print(f"Promedio lambda_a + lambda_b: {(df_pred['expected_goals_team_a'] + df_pred['expected_goals_team_b']).mean():.4f}")
