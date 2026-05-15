# Mundial 2026 Predictor

Proyecto Python para predecir y simular la fase de grupos del Mundial 2026 con
resultados historicos, ratings Elo, ranking FIFA, Poisson y Monte Carlo.

## Uso rapido

```powershell
python -m pip install -r requirements.txt
python -m src.run_pipeline --download --simulations 100000
```

Para una corrida rapida de prueba:

```powershell
python -m src.run_pipeline --download --simulations 5000
```

## Outputs

- `outputs/predictions.csv`: prediccion partido por partido.
- `outputs/group_expected_tables.csv`: tabla esperada por grupo.
- `outputs/qualification_probabilities.csv`: probabilidades de posicion y clasificacion.
- `outputs/best_thirds.csv`: ranking/probabilidades de mejores terceros.
- `outputs/report.md`: reporte resumen.
- `outputs/figures/*.png`: graficos simples por grupo.

## Fuentes

- Resultados historicos: `martj42/international_results`.
- Elo: `eloratings.net`, scrapeado por equipo y cacheado en `data/raw/elo_ratings.csv`.
- Ranking FIFA: snapshot manual de abril 2026 para las 48 selecciones del torneo.
- Fixture: derivado del dataset historico si trae los partidos futuros 2026; si no,
  fallback estatico versionado en codigo.

## Notas metodologicas

El modelo base usa ataque/defensa ponderados por recencia e importancia del
partido. La probabilidad W/D/L y los marcadores salen de una matriz Poisson.
Elo y forma reciente ajustan los goles esperados. Los desempates siguen el
orden FIFA 2026 hasta donde los datos disponibles lo permiten; fair play se
trata como empate y se usa ranking FIFA como fallback determinista.
