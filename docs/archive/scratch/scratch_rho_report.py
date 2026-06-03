import pandas as pd
df = pd.read_csv('outputs/predictions.csv')

print('Promedio prob_draw:', df['prob_draw'].mean())

dist = df['most_likely_score'].value_counts()
print('\nDistribución completa de most_likely_score:')
print(dist.to_string())

print('\nCuántas veces aparece 1-1:', dist.get('1-1', 0))

def get_match_info(a, b):
    match = df[((df['team_a'] == a) & (df['team_b'] == b)) | ((df['team_a'] == b) & (df['team_b'] == a))]
    if not match.empty:
        r = match.iloc[0]
        return r
    return None

bm = get_match_info('Brazil', 'Morocco')
if bm is not None:
    print(f"\nBrasil vs Marruecos:\n- most_likely_score: {bm['most_likely_score']}\n- prob_draw: {bm['prob_draw']}")

fs = get_match_info('France', 'Senegal')
if fs is not None:
    print(f"\nFrancia vs Senegal:\n- most_likely_score: {fs['most_likely_score']}\n- prob_draw: {fs['prob_draw']}")

ec = get_match_info('Spain', 'Cape Verde')
if ec is not None:
    print(f"\nEspaña vs Cabo Verde:\n- most_likely_score: {ec['most_likely_score']}\n- lambda_a (España): {ec['expected_goals_team_a']}\n- lambda_b (Cabo Verde): {ec['expected_goals_team_b']}")
