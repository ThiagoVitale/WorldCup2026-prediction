import pandas as pd
df = pd.read_csv('outputs/predictions.csv')

dist = df['most_likely_score'].value_counts()
print('Distribución completa de most_likely_score:')
print(dist.to_string())
print('\nCuántas veces aparece 1-1:', dist.get('1-1', 0))

print('\nPromedio prob_draw:', df['prob_draw'].mean())
print('Promedio lambda_a + lambda_b:', (df['expected_goals_team_a'] + df['expected_goals_team_b']).mean())

def get_match_info(a, b):
    match = df[((df['team_a'] == a) & (df['team_b'] == b)) | ((df['team_a'] == b) & (df['team_b'] == a))]
    if not match.empty:
        return match.iloc[0]
    return None

ec = get_match_info('Spain', 'Cape Verde')
if ec is not None:
    print(f"\nEspaña vs Cabo Verde:\n- most_likely_score: {ec['most_likely_score']}\n- lambda_a: {ec['expected_goals_team_a']}\n- lambda_b: {ec['expected_goals_team_b']}")

bm = get_match_info('Brazil', 'Morocco')
if bm is not None:
    print(f"\nBrasil vs Marruecos:\n- most_likely_score: {bm['most_likely_score']}\n- prob_draw: {bm['prob_draw']}")

aa = get_match_info('Argentina', 'Algeria')
if aa is not None:
    print(f"\nArgentina vs Argelia:\n- most_likely_score: {aa['most_likely_score']}\n- lambda_a: {aa['expected_goals_team_a']}\n- lambda_b: {aa['expected_goals_team_b']}")
