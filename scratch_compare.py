import pandas as pd

df_old = pd.read_csv("data/processed/team_features_old.csv")
df_new = pd.read_csv("data/processed/team_features.csv")

weak_teams = ["Curaçao", "Haiti", "Uzbekistan", "Qatar", "Bosnia and Herzegovina"]
strong_teams = ["Spain", "Argentina", "France", "Brazil", "England"]

print("--- COMPARACIÓN DE EQUIPOS DÉBILES ---")
for team in weak_teams:
    old_a = df_old[df_old['team'] == team]['attack_strength'].iloc[0]
    new_a = df_new[df_new['team'] == team]['attack_strength'].iloc[0]
    old_d = df_old[df_old['team'] == team]['defense_weakness'].iloc[0]
    new_d = df_new[df_new['team'] == team]['defense_weakness'].iloc[0]
    print(f"{team}:\n  Attack: {old_a:.3f} -> {new_a:.3f}\n  Defense: {old_d:.3f} -> {new_d:.3f}")

print("\n--- COMPARACIÓN DE EQUIPOS FUERTES ---")
for team in strong_teams:
    old_a = df_old[df_old['team'] == team]['attack_strength'].iloc[0]
    new_a = df_new[df_new['team'] == team]['attack_strength'].iloc[0]
    old_d = df_old[df_old['team'] == team]['defense_weakness'].iloc[0]
    new_d = df_new[df_new['team'] == team]['defense_weakness'].iloc[0]
    print(f"{team}:\n  Attack: {old_a:.3f} -> {new_a:.3f}\n  Defense: {old_d:.3f} -> {new_d:.3f}")

df_pred = pd.read_csv("outputs/predictions.csv")

matches = [
    ("Germany", "Curaçao"),
    ("Brazil", "Haiti"),
    ("Spain", "Cape Verde"),
    ("France", "Senegal"),
    ("Argentina", "Algeria")
]

print("\n--- LAMBDAS DE PARTIDOS ESPECÍFICOS ---")
for a, b in matches:
    match = df_pred[((df_pred['team_a'] == a) & (df_pred['team_b'] == b)) | ((df_pred['team_a'] == b) & (df_pred['team_b'] == a))]
    if not match.empty:
        r = match.iloc[0]
        la = r['expected_goals_team_a'] if r['team_a'] == a else r['expected_goals_team_b']
        lb = r['expected_goals_team_b'] if r['team_a'] == a else r['expected_goals_team_a']
        print(f"{a} vs {b}: lambda_{a} = {la:.3f}, lambda_{b} = {lb:.3f}")
