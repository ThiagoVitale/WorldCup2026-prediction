# Contributing

Thanks for your interest in contributing to WorldCup2026-prediction. This is a
Python project for reproducible World Cup 2026 prediction, simulation,
diagnostics, tests, and exports.

## Setup

Clone the repository:

```powershell
git clone https://github.com/ThiagoVitale/WorldCup2026-prediction.git
cd WorldCup2026-prediction
```

Create and activate a Python environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Run tests:

```powershell
pytest -q
```

## Pipelines

Run a fast pipeline check:

```powershell
python scripts\run_full_pipeline.py --simulations 1000 --skip-extract-squads --skip-transfermarkt-parse
```

Run the full pipeline:

```powershell
python scripts\run_full_pipeline.py --simulations 100000
```

## Contribution Rules

- Do not commit generated outputs unless the maintainer asks for them.
- Do not change model logic, `config.yaml`, or production parameters without a
  clear methodological justification.
- Keep the tournament validation intact: 48 teams and 72 group-stage matches.
- Keep tests focused and reproducible.
- Open a pull request with a clear description of the motivation, changes,
  validation commands, output impact, and risks.

## Pull Requests

Before opening a pull request, run `pytest -q`. For model, pipeline, or export
changes, also run a fast pipeline check and explain whether protected outputs
changed.
