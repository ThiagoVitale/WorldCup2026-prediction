import pandas as pd

df_teams = pd.read_csv('data/processed/team_features.csv')
df_pred = pd.read_csv('outputs/predictions.csv')

teams = [
    "Qatar", "Haiti", "Curaçao", "Uzbekistan", "Japan", "South Korea",
    "Iraq", "New Zealand", "Ecuador", "Morocco",
    "Spain", "Argentina", "France", "Germany", "England"
]

print("--- 1. Attack Strength y Defense Weakness ---")
for t in teams:
    r = df_teams[df_teams['team'] == t]
    if not r.empty:
        r = r.iloc[0]
        print(f"{t:<15} Attack: {r['attack_strength']:5.3f} | Defense: {r['defense_weakness']:5.3f}")

matches = [
    ("Germany", "Curaçao"),
    ("Brazil", "Haiti"),
    ("Qatar", "Switzerland"),
    ("Japan", "Sweden"),
    ("Netherlands", "Japan"),
    ("Ecuador", "Germany"),
    ("France", "Senegal"),
    ("Argentina", "Algeria"),
    ("Spain", "Cape Verde")
]

print("\n--- 2. Lambdas ---")
for a, b in matches:
    match = df_pred[((df_pred['team_a'] == a) & (df_pred['team_b'] == b)) | ((df_pred['team_a'] == b) & (df_pred['team_b'] == a))]
    if not match.empty:
        r = match.iloc[0]
        la = r['expected_goals_team_a'] if r['team_a'] == a else r['expected_goals_team_b']
        lb = r['expected_goals_team_b'] if r['team_a'] == a else r['expected_goals_team_a']
        print(f"{a} vs {b}: lambda_{a} = {la:.3f}, lambda_{b} = {lb:.3f}")

print("\n--- 3. Promedios ---")
print(f"Promedio prob_draw: {df_pred['prob_draw'].mean():.4f}")
print(f"Promedio lambda_a + lambda_b: {(df_pred['expected_goals_team_a'] + df_pred['expected_goals_team_b']).mean():.4f}")

print("\n--- 4. Distribución de most_likely_score ---")
print(df_pred['most_likely_score'].value_counts().to_string())
