from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


def _load_script_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "export_final_results_to_enter.py"
    spec = importlib.util.spec_from_file_location("export_final_results_to_enter", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_export_final_results_fails_clearly_when_adjusted_predictions_are_missing(tmp_path, monkeypatch) -> None:
    module = _load_script_module()
    monkeypatch.setattr(module, "INPUT_PATH", str(tmp_path / "missing_adjusted.csv"))
    monkeypatch.setattr(module, "OUTPUT_MD", str(tmp_path / "final.md"))
    monkeypatch.setattr(module, "OUTPUT_CSV", str(tmp_path / "final.csv"))

    with pytest.raises(FileNotFoundError, match="scripts/export_adjusted_group_results.py"):
        module.export_final_results()
