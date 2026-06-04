# Mundial 2026 Predictor

Proyecto Python para predecir y simular la fase de grupos del Mundial 2026 con
resultados historicos, ratings Elo, ranking FIFA, Poisson y Monte Carlo.

Contribuciones: ver `CONTRIBUTING.md`.

## Uso rapido

```powershell
python -m pip install -r requirements.txt
python -m src.run_pipeline --download --simulations 100000
```

Para una corrida rapida de prueba:

```powershell
python -m src.run_pipeline --download --simulations 5000
```

## Regenerar predicciones completas

Para regenerar todos los artefactos desde los inputs manuales y dejar los
exports finales frescos:

```powershell
python scripts\run_full_pipeline.py --simulations 100000
```

Este comando corre, en orden:

- extraccion de squads desde `SquadLists-Spanish.pdf`;
- parseo manual de Transfermarkt desde `data/raw/transfermarkt_manual/*.json`;
- pipeline principal;
- comparacion del impacto de squad quality;
- export ajustado;
- export final para ingresar resultados.

Version rapida reutilizando squads y Transfermarkt ya generados:

```powershell
python scripts\run_full_pipeline.py --simulations 1000 --skip-extract-squads --skip-transfermarkt-parse
```

Usar `--download` si se quieren refrescar historicos, Elo y ranking FIFA antes
de entrenar. Usar `--strict` para convertir advertencias de freshness en error.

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
- Transfermarkt: `data/raw/transfermarkt_values.csv` es el archivo compacto
  usado por `squad_quality`; `data/raw/transfermarkt_values_enriched.csv`
  conserva campos de trazabilidad/QA del JSON manual. `top_player_name` puede
  quedar vacio si el scraper manual no trae nombres, mientras
  `top_player_value_eur` se calcula como el mayor `marketValue` en `clubSquad`.
- Fixture: derivado del dataset historico si trae los partidos futuros 2026; si no,
  fallback estatico versionado en codigo.

## Notas metodologicas

El modelo base usa ataque/defensa ponderados por recencia e importancia del
partido. La probabilidad W/D/L y los marcadores salen de una matriz Poisson.
Elo y forma reciente ajustan los goles esperados. Los desempates siguen el
orden FIFA 2026 hasta donde los datos disponibles lo permiten: puntos,
head-to-head entre equipos empatados, diferencia de gol global, goles a favor,
fair play y ranking FIFA. No hay datos reales de fair play; la simulacion usa
`simulation.fair_play_fallback` como valor neutral comun y ranking FIFA como
fallback determinista final.
