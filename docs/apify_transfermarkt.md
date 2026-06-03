# Apify Transfermarkt Fetcher

Standalone fetcher for the Apify actor:

`data_xplorer/transfermarkt-api-scraper`

The script treats national teams as Transfermarkt "clubs" by sending `scrapeType="clubs"`. It is not connected to the main prediction pipeline yet.

## Token

Create an Apify API token from your Apify account settings, then set it in PowerShell:

```powershell
$env:APIFY_API_TOKEN="TU_TOKEN"
```

The script also tries to read `.env` if `python-dotenv` is installed:

```text
APIFY_API_TOKEN=TU_TOKEN
```

The token is never printed or saved. If no token is available and `--from-raw` is not used, the script prints a clear error and exits with code `2`.

## Test Mode

Run a small request first:

```powershell
python scripts\fetch_transfermarkt_values_apify.py --test
```

Test mode requests only:

```text
Argentina
France
Germany
Spain
Brazil
```

It saves raw JSON to:

`data/raw/apify_transfermarkt_raw.json`

For each returned item it prints `clubName`, `totalMarketValue`, `Average age`, `FIFA World ranking`, club squad size, and the highest detected `clubSquad.marketValue`. It does not write `data/raw/transfermarkt_values.csv`.

## Full Mode

Run all 48 fixture teams:

```powershell
python scripts\fetch_transfermarkt_values_apify.py
```

The actor batch limit is 20 items, so the script chunks the 48 teams automatically.

Full mode writes:

`data/raw/apify_transfermarkt_raw.json`

and:

`data/raw/transfermarkt_values.csv`

with columns:

```text
team,total_squad_value_eur,top_player_value_eur,top_player_name,scrape_date
```

`total_squad_value_eur` comes from `totalMarketValue`. `top_player_value_eur` is the maximum `marketValue` inside `clubSquad`. If the top player's `name` is empty, `top_player_name` remains empty.

## Parse Existing Raw JSON

To generate the CSV from a saved raw response without another Apify call:

```powershell
python scripts\fetch_transfermarkt_values_apify.py --from-raw data/raw/apify_transfermarkt_raw.json
```

This mode does not require `APIFY_API_TOKEN`.

## Logs

Every run appends to:

`outputs/scraping_log.txt`

The log includes UTC timestamp, mode (`test`, `full`, or `from_raw`), requested item count, received item count, parsed team count, errors, fallbacks, and missing teams.

