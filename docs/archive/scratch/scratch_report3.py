import pandas as pd

df_teams = pd.read_csv('data/processed/team_features.csv')
teams = ['Qatar', 'Haiti', 'Curaçao', 'Uzbekistan', 'Japan', 'Ecuador', 'Spain', 'Argentina', 'France', 'Germany', 'Morocco']

print('--- A) Attack Strength y Partidos Ponderados ---')
for t in teams:
    r = df_teams[df_teams['team'] == t]
    if not r.empty:
        r = r.iloc[0]
        print(f"{t:<12} attack: {r['attack_strength']:.3f}, matches: {r['effective_weighted_matches']:.1f}")

df_pred = pd.read_csv('outputs/predictions.csv')
matches = [
    ("Germany", "Curaçao"),
    ("Brazil", "Haiti"),
    ("Qatar", "Switzerland"),
    ("Ecuador", "Germany"),
    ("Netherlands", "Japan"),
    ("France", "Senegal")
]

print('\n--- B) Lambdas de partidos ---')
for a, b in matches:
    match = df_pred[((df_pred['team_a'] == a) & (df_pred['team_b'] == b)) | ((df_pred['team_a'] == b) & (df_pred['team_b'] == a))]
    if not match.empty:
        r = match.iloc[0]
        la = r['expected_goals_team_a'] if r['team_a'] == a else r['expected_goals_team_b']
        lb = r['expected_goals_team_b'] if r['team_a'] == a else r['expected_goals_team_a']
        print(f"{a} vs {b}: lambda_{a} = {la:.3f}, lambda_{b} = {lb:.3f}")

print(f'\n--- C) Promedios ---')
print(f"Promedio prob_draw: {df_pred['prob_draw'].mean():.4f}")
print(f"Promedio lambda_a + lambda_b: {(df_pred['expected_goals_team_a'] + df_pred['expected_goals_team_b']).mean():.4f}")
