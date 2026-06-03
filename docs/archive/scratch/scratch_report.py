import pandas as pd
df = pd.read_csv('outputs/predictions.csv')
total_lambdas = df['expected_goals_team_a'] + df['expected_goals_team_b']
df['total_lambdas'] = total_lambdas

print('Promedio lambda_a + lambda_b:', total_lambdas.mean())
print('Promedio prob_draw:', df['prob_draw'].mean())
print('\nDistribución completa de most_likely_score:')
print(df['most_likely_score'].value_counts().to_string())

top5 = df.nlargest(5, 'total_lambdas')
print('\nLos 5 partidos con mayor lambda_a + lambda_b:')
for _, r in top5.iterrows():
    print(f"{r['team_a']} vs {r['team_b']} ({r['total_lambdas']:.2f})")

bot5 = df.nsmallest(5, 'total_lambdas')
print('\nLos 5 partidos con menor lambda_a + lambda_b:')
for _, r in bot5.iterrows():
    print(f"{r['team_a']} vs {r['team_b']} ({r['total_lambdas']:.2f})")
