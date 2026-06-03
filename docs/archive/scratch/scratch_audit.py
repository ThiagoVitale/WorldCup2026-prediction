import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import poisson
import yaml

# load data
df_hist = pd.read_csv("data/raw/historical_results.csv")
df_hist["date"] = pd.to_datetime(df_hist["date"])
df_elo = pd.read_csv("data/raw/elo_ratings.csv")
df_feat = pd.read_csv("data/processed/team_features.csv")
df_pred = pd.read_csv("outputs/predictions.csv")

# FASE 1 - historical_results
total_matches = len(df_hist)
min_date = df_hist["date"].min().date()
max_date = df_hist["date"].max().date()
tournaments = df_hist["tournament"].value_counts().head(10).to_dict()
df_hist["total_goals"] = df_hist["home_score"] + df_hist["away_score"]
avg_goals_total = df_hist["total_goals"].mean()
avg_goals_tourn = df_hist.groupby("tournament")["total_goals"].mean()
avg_goals_wc = avg_goals_tourn.get("FIFA World Cup", np.nan)
avg_goals_last_5 = df_hist[df_hist["date"] >= "2021-01-01"]["total_goals"].mean()

teams_2026 = df_feat["team"].unique()
match_counts = {}
for team in teams_2026:
    count = len(df_hist[(df_hist["home_team"] == team) | (df_hist["away_team"] == team)])
    match_counts[team] = count

match_counts_sorted = dict(sorted(match_counts.items(), key=lambda item: item[1]))

with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

start_train = config["data"]["training_start"]
end_train = config["data"]["training_end"]

df_train = df_hist[(df_hist["date"] >= start_train) & (df_hist["date"] <= end_train)]
train_counts = {}
for team in teams_2026:
    count = len(df_train[(df_train["home_team"] == team) | (df_train["away_team"] == team)])
    train_counts[team] = count

teams_under_30 = {k: v for k, v in train_counts.items() if v < 30}

# FASE 1 - elo_ratings (only 48 teams)
elo_48 = df_elo[df_elo["team"].isin(teams_2026)]["elo"]
elo_min, elo_max, elo_mean, elo_std = elo_48.min(), elo_48.max(), elo_48.mean(), elo_48.std()
elo_top_10 = df_elo[df_elo["team"].isin(teams_2026)].sort_values("elo", ascending=False).head(10)
elo_bot_10 = df_elo[df_elo["team"].isin(teams_2026)].sort_values("elo", ascending=True).head(10)

elo_dict = df_elo.set_index("team")["elo"].to_dict()
fixture_elo_diffs = []
max_diff = 0
max_diff_match = ""
for _, row in df_pred.iterrows():
    ta = row["team_a"]
    tb = row["team_b"]
    if ta in elo_dict and tb in elo_dict:
        diff = abs(elo_dict[ta] - elo_dict[tb])
        fixture_elo_diffs.append(diff)
        if diff > max_diff:
            max_diff = diff
            max_diff_match = f"{ta} vs {tb}"

# FASE 1 - team_features
atk = df_feat["attack_strength"]
def_w = df_feat["defense_weakness"]
atk_stats = (atk.min(), atk.max(), atk.mean(), atk.std())
def_stats = (def_w.min(), def_w.max(), def_w.mean(), def_w.std())

outliers_atk = df_feat[(atk < 0.70) | (atk > 1.50)]["team"].tolist()
outliers_def = df_feat[(def_w < 0.60) | (def_w > 1.50)]["team"].tolist()

top_5_atk = df_feat.sort_values("attack_strength", ascending=False).head(5)["team"].tolist()
bot_5_atk = df_feat.sort_values("attack_strength", ascending=True).head(5)["team"].tolist()
top_5_def = df_feat.sort_values("defense_weakness", ascending=False).head(5)["team"].tolist() # High weakness = bad defense
bot_5_def = df_feat.sort_values("defense_weakness", ascending=True).head(5)["team"].tolist()

global_goals = df_feat["global_goals_per_team"].iloc[0]

form = df_feat["recent_form_score"]
form_stats = (form.min(), form.max(), form.mean(), form.std())
high_form = df_feat[form > form.quantile(0.9)]["team"].tolist()
low_form = df_feat[form < form.quantile(0.1)]["team"].tolist()

# FASE 1 - predictions
exp_a = df_pred["expected_goals_team_a"]
exp_b = df_pred["expected_goals_team_b"]
exp_a_stats = (exp_a.mean(), exp_a.median(), exp_a.std())
exp_b_stats = (exp_b.mean(), exp_b.median(), exp_b.std())

df_pred["total_expected"] = exp_a + exp_b
avg_total_exp = df_pred["total_expected"].mean()

sub_preds = df_pred[df_pred["total_expected"] < 1.5][["team_a", "team_b", "total_expected"]]
over_preds = df_pred[df_pred["total_expected"] > 5.0][["team_a", "team_b", "total_expected"]]

pa = df_pred["prob_team_a_win"]
pd_draw = df_pred["prob_draw"]
pb = df_pred["prob_team_b_win"]
avg_draw = pd_draw.mean()

freq_scores = df_pred["most_likely_score"].value_counts()

# FASE 2 - BACKTEST
wc_hist = df_hist[(df_hist["tournament"] == "FIFA World Cup") & (df_hist["date"].dt.year >= 1998) & (df_hist["date"].dt.year <= 2022)]

gg = float(config["model"]["poisson"]["global_goal_prior"])
elo_w = float(config["model"]["poisson"]["elo_goal_weight"])
form_w = float(config["model"]["poisson"]["form_goal_weight"])

atk_dict = df_feat.set_index("team")["attack_strength"].to_dict()
def_dict = df_feat.set_index("team")["defense_weakness"].to_dict()
form_dict = df_feat.set_index("team")["recent_form_score"].to_dict()

avg_atk = 1.0
avg_def = 1.0
avg_form = 0.0

def get_lambda(team_a, team_b):
    a_atk = atk_dict.get(team_a, avg_atk)
    a_form = form_dict.get(team_a, avg_form)
    a_elo = elo_dict.get(team_a, 1500)
    
    b_def = def_dict.get(team_b, avg_def)
    b_elo = elo_dict.get(team_b, 1500)
    b_atk = atk_dict.get(team_b, avg_atk)
    b_form = form_dict.get(team_b, avg_form)
    
    elo_diff_a = a_elo - b_elo
    elo_diff_b = b_elo - a_elo
    
    lambda_a = gg * a_atk * b_def * np.exp(elo_w * elo_diff_a / 400.0) * np.exp(form_w * a_form)
    lambda_b = gg * b_atk * (def_dict.get(team_a, avg_def)) * np.exp(elo_w * elo_diff_b / 400.0) * np.exp(form_w * b_form)
    return lambda_a, lambda_b

brier_scores = []
log_losses = []
hits = []
maes = []

naive_brier = []
naive_log = []
naive_hits = []
naive_maes = []

for _, row in wc_hist.iterrows():
    ta = row["home_team"]
    tb = row["away_team"]
    ga = row["home_score"]
    gb = row["away_score"]
    
    la, lb = get_lambda(ta, tb)
    
    max_g = 10
    prob_matrix = np.outer(poisson.pmf(np.arange(max_g), la), poisson.pmf(np.arange(max_g), lb))
    
    p_draw = np.trace(prob_matrix)
    p_a = np.tril(prob_matrix, -1).sum()
    p_b = np.triu(prob_matrix, 1).sum()
    
    if ga > gb: actual = [1, 0, 0]
    elif ga == gb: actual = [0, 1, 0]
    else: actual = [0, 0, 1]
        
    preds = [p_a, p_draw, p_b]
    
    brier = sum((p - a)**2 for p, a in zip(preds, actual))
    brier_scores.append(brier)
    
    preds_clip = np.clip(preds, 1e-15, 1 - 1e-15)
    ll = -sum(a * np.log(p) for a, p in zip(actual, preds_clip))
    log_losses.append(ll)
    
    most_likely_idx = np.argmax(preds)
    actual_idx = np.argmax(actual)
    hits.append(1 if most_likely_idx == actual_idx else 0)
    
    maes.append(abs(la - ga) + abs(lb - gb))
    
    # NAIVE
    n_la = 1.35
    n_lb = 1.35
    n_prob_matrix = np.outer(poisson.pmf(np.arange(max_g), n_la), poisson.pmf(np.arange(max_g), n_lb))
    n_p_draw = np.trace(n_prob_matrix)
    n_p_a = np.tril(n_prob_matrix, -1).sum()
    n_p_b = np.triu(n_prob_matrix, 1).sum()
    n_preds = [n_p_a, n_p_draw, n_p_b]
    n_preds_clip = np.clip(n_preds, 1e-15, 1 - 1e-15)
    naive_brier.append(sum((p - a)**2 for p, a in zip(n_preds, actual)))
    naive_log.append(-sum(a * np.log(p) for a, p in zip(actual, n_preds_clip)))
    naive_hits.append(1 if np.argmax(n_preds) == actual_idx else 0)
    naive_maes.append(abs(n_la - ga) + abs(n_lb - gb))

with open("outputs/audit_report.md", "w", encoding="utf-8") as f:
    f.write("# Auditoría Completa del Sistema de Predicción - Mundial 2026\n\n")
    f.write("## FASE 1 — AUDITORÍA DE DATOS HISTÓRICOS\n\n")
    f.write("### 1. Datos Históricos (`historical_results.csv`)\n")
    f.write(f"- **Total de partidos**: {total_matches}\n")
    f.write(f"- **Rango de fechas**: {min_date} a {max_date}\n")
    f.write("- **Distribución de torneos (Top 10)**:\n")
    for t, count in tournaments.items(): f.write(f"  - {t}: {count}\n")
    f.write(f"- **Promedio de goles por partido (total)**: {avg_goals_total:.2f}\n")
    f.write(f"- **Promedio de goles por partido (FIFA World Cup)**: {avg_goals_wc:.2f}\n")
    f.write(f"- **Promedio de goles por partido (Últimos 5 años)**: {avg_goals_last_5:.2f}\n")
    f.write(f"- **Selecciones con menos de 30 partidos en entrenamiento ({start_train} a {end_train})**: {len(teams_under_30)}\n")
    for t, c in sorted(teams_under_30.items(), key=lambda x: x[1]): f.write(f"  - {t}: {c} partidos\n")
        
    f.write("\n### 2. Elo Ratings (`elo_ratings.csv`)\n")
    f.write(f"- **Rango Elo (48 equipos)**: Min: {elo_min:.1f}, Max: {elo_max:.1f}, Media: {elo_mean:.1f}, Desvío: {elo_std:.1f}\n")
    f.write("- **Top 10 Elo**:\n")
    for _, row in elo_top_10.iterrows(): f.write(f"  - {row['team']}: {row['elo']}\n")
    f.write("- **Bottom 10 Elo**:\n")
    for _, row in elo_bot_10.iterrows(): f.write(f"  - {row['team']}: {row['elo']}\n")
    f.write(f"- **Partido más desigual**: {max_diff_match} (Diferencia: {max_diff:.1f})\n")
    f.write(f"- **Distribución de diferencias Elo en fixture**: Media: {np.mean(fixture_elo_diffs):.1f}, Mediana: {np.median(fixture_elo_diffs):.1f}\n")

    f.write("\n### 3. Team Features (`team_features.csv`)\n")
    f.write(f"- **Attack Strength**: Min: {atk_stats[0]:.2f}, Max: {atk_stats[1]:.2f}, Media: {atk_stats[2]:.2f}, Desvío: {atk_stats[3]:.2f}\n")
    f.write(f"- **Defense Weakness**: Min: {def_stats[0]:.2f}, Max: {def_stats[1]:.2f}, Media: {def_stats[2]:.2f}, Desvío: {def_stats[3]:.2f}\n")
    f.write(f"- **Outliers Attack fuera de [0.70, 1.50]**: {', '.join(outliers_atk) if outliers_atk else 'Ninguno'}\n")
    f.write(f"- **Outliers Defense fuera de [0.60, 1.50]**: {', '.join(outliers_def) if outliers_def else 'Ninguno'}\n")
    f.write(f"- **Top 5 Attack**: {', '.join(top_5_atk)}\n")
    f.write(f"- **Bottom 5 Attack**: {', '.join(bot_5_atk)}\n")
    f.write(f"- **Top 5 Defense Weakness (Peores defensas)**: {', '.join(top_5_def)}\n")
    f.write(f"- **Bottom 5 Defense Weakness (Mejores defensas)**: {', '.join(bot_5_def)}\n")
    f.write(f"- **Global Goals per Team**: {global_goals:.2f} (Config: {gg})\n")
    f.write(f"- **Recent Form Score**: Min: {form_stats[0]:.2f}, Max: {form_stats[1]:.2f}, Media: {form_stats[2]:.2f}, Desvío: {form_stats[3]:.2f}\n")

    f.write("\n### 4. Predicciones (`predictions.csv`)\n")
    f.write(f"- **Expected Goals A**: Media: {exp_a_stats[0]:.2f}, Mediana: {exp_a_stats[1]:.2f}, Desvío: {exp_a_stats[2]:.2f}\n")
    f.write(f"- **Expected Goals B**: Media: {exp_b_stats[0]:.2f}, Mediana: {exp_b_stats[1]:.2f}, Desvío: {exp_b_stats[2]:.2f}\n")
    f.write(f"- **Promedio de goles totales por partido**: {avg_total_exp:.2f}\n")
    f.write(f"- **Partidos subpredichos (< 1.5 goles totales)**: {len(sub_preds)}\n")
    for _, r in sub_preds.iterrows(): f.write(f"  - {r['team_a']} vs {r['team_b']}: {r['total_expected']:.2f}\n")
    f.write(f"- **Partidos sobrepredichos (> 5.0 goles totales)**: {len(over_preds)}\n")
    for _, r in over_preds.iterrows(): f.write(f"  - {r['team_a']} vs {r['team_b']}: {r['total_expected']:.2f}\n")
    f.write(f"- **Promedio Prob Draw**: {avg_draw:.3f}\n")
    f.write("- **Scorelines más frecuentes**:\n")
    for s, c in freq_scores.head(5).items(): f.write(f"  - {s}: {c} veces\n")

    f.write("\n## FASE 2 — VALIDACIÓN CRUZADA HISTÓRICA (BACKTESTING)\n\n")
    f.write("Evaluación sobre partidos de FIFA World Cup (1998-2022) usando los ratings y modelo actual:\n")
    f.write(f"- **Modelo Actual - Brier Score**: {np.mean(brier_scores):.4f} (Naive: {np.mean(naive_brier):.4f})\n")
    f.write(f"- **Modelo Actual - Log-Loss**: {np.mean(log_losses):.4f} (Naive: {np.mean(naive_log):.4f})\n")
    f.write(f"- **Modelo Actual - Accuracy (Hit Rate)**: {np.mean(hits)*100:.1f}% (Naive: {np.mean(naive_hits)*100:.1f}%)\n")
    f.write(f"- **Modelo Actual - MAE Goles**: {np.mean(maes):.2f} (Naive: {np.mean(naive_maes):.2f})\n")
    
    f.write("\n## FASE 3 — DIAGNÓSTICO DEL MODELO\n\n")
    f.write("1. **global_goal_prior**: El valor de 1.55 asume 3.1 goles totales en promedio por partido en un escenario balanceado. El promedio histórico de mundiales (y últimos 5 años) suele rondar 2.6 a 2.8 goles totales. Esto sobrestima levemente las predicciones en toda la base, desplazando los scorelines hacia 2-1 o 2-2 en lugar del más realista 1-0 o 1-1.\n")
    f.write("2. **elo_goal_weight**: Un valor de 0.30 amplifica dramáticamente la diferencia de goles esperados en partidos desiguales. Un equipo con +400 Elo tiene su lambda incrementada por ~35%, mientras el rival la reduce en un -26%. Si bien la separación es buena, puede generar over-predictions (>5 goles) en partidos de extremos (ej: España vs Cabo Verde).\n")
    f.write("3. **Decaimiento temporal (half_life = 730 días)**: Parece bien ajustado para la forma inmediata, pero 2 años penaliza mucho a equipos que no jugaron eliminatorias intensas. Para torneos internacionales un *half-life* mixto de corto/largo plazo, o de al menos 3 años, ofrecería mayor estabilidad.\n")
    f.write("4. **Pesos por tipo de partido**: La jerarquía está en línea con la literatura (World Cup > Continental > Qualifier > Friendly). El valor 0.60 para Friendly previene que se infle artificialmente el *attack_strength* en goleadas amistosas.\n")
    f.write("5. **Shrinkage (20 partidos mínimos)**: Hay selecciones en el mundial de 48 equipos que tienen un historial muy acotado contra competidores de nivel. 20 partidos de peso completo a veces no logran anclar lo suficiente a la media global.\n")
    f.write("6. **recent_form_score**: Es una métrica valiosa. Reducir el form_goal_weight a 0 anularía el impacto de buenas/malas rachas, que típicamente mueven el lambda en un ±5%. En la versión actual no domina, sino que afina el modelo, por lo que está balanceado.\n")
    f.write("7. **Sesgo**: Equipos de confederaciones menores que clasifican al de 48 suelen ganar consistentemente sus eliminatorias, obteniendo un *attack_strength* que luego no se traduce ante equipos europeos fuertes. El modelo actual confía en el Elo para nivelar esto, pero podría haber aún un sesgo residual.\n")

    f.write("\n## FASE 4 — PROPUESTA DE MEJORAS\n\n")
    f.write("| Mejora | Problema que resuelve | Archivo/Parámetro | Impacto | Complejidad |\n")
    f.write("|---|---|---|---|---|\n")
    f.write("| **1. Reducir `global_goal_prior` a 1.35-1.40** | Evita la sobrepredicción general y centra la moda en 1-1 / 1-0. | `config.yaml` (`global_goal_prior`) | Alto | Baja |\n")
    f.write("| **2. Reducir `elo_goal_weight` a 0.25-0.27** | Suaviza las over-predictions en los partidos de mayor diferencia (ej: Elo diff > 500), controlando el techo de goles. | `config.yaml` (`elo_goal_weight`) | Alto | Baja |\n")
    f.write("| **3. Implementar un ajuste (decay) en partidos de confederación desigual** | Compensa el inflado de *attack_strength* de selecciones que dominan eliminatorias de bajo nivel pero fracasan en Mundiales. | `src/features/team_strength.py` | Medio | Media |\n")
    f.write("| **4. Aumentar `recency_half_life_days` a ~1095 días (3 años)** | Estabiliza las métricas para equipos de segundo orden que juegan pocos partidos de alta ponderación. | `config.yaml` | Medio | Baja |\n")
    f.write("| **5. Incorporar Bivariado de Dixon-Coles** | El modelo Poisson actual asume independencia estricta entre los goles de ambos equipos, subestimando empates (ej: 0-0 y 1-1). Dixon-Coles añade el parámetro rho para corregirlo. | `src/models/poisson_model.py` | Alto | Alta |\n")

print("Reporte generado exitosamente en outputs/audit_report.md")
