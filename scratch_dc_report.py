import pandas as pd
import numpy as np

df = pd.read_csv('outputs/predictions.csv')

print('Promedio prob_draw:', df['prob_draw'].mean())

def get_prob_draw(a, b):
    match = df[((df['team_a'] == a) & (df['team_b'] == b)) | ((df['team_a'] == b) & (df['team_b'] == a))]
    if not match.empty:
        return match.iloc[0]['prob_draw']
    return None

print('Brasil vs Marruecos prob_draw:', get_prob_draw('Brazil', 'Morocco'))
print('Francia vs Senegal prob_draw:', get_prob_draw('France', 'Senegal'))

print('\nDistribución completa de most_likely_score:')
print(df['most_likely_score'].value_counts().to_string())

sum_probs = df['prob_team_a_win'] + df['prob_draw'] + df['prob_team_b_win']
is_one = np.isclose(sum_probs, 1.0)
all_one = is_one.all()
if all_one:
    print('\nConfirmado: prob_a + prob_draw + prob_b = 1.0 para todos los partidos.')
else:
    print('\nERROR: la suma no es 1.0 en todos los partidos. Fallos en:', (~is_one).sum(), 'partidos.')
