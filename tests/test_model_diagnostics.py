from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_script_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "model_diagnostics.py"
    spec = importlib.util.spec_from_file_location("model_diagnostics", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_compress_adjustment_moves_halfway_toward_one() -> None:
    module = _load_script_module()

    assert module.compress_adjustment(1.06, factor=0.5) == 1.03
    assert module.compress_adjustment(0.94, factor=0.5) == 0.97
    assert module.compress_adjustment(1.0, factor=0.5) == 1.0


def test_clean_sheet_detection() -> None:
    module = _load_script_module()

    assert module.score_has_clean_sheet("0-0")
    assert module.score_has_clean_sheet("2-0")
    assert module.score_has_clean_sheet("0-1")
    assert not module.score_has_clean_sheet("2-1")


def test_btts_detection() -> None:
    module = _load_script_module()

    assert module.score_is_btts("2-1")
    assert module.score_is_btts("3-2")
    assert not module.score_is_btts("1-0")
    assert not module.score_is_btts("0-0")


def test_classify_score() -> None:
    module = _load_script_module()

    assert module.classify_score("2-1") == "team_a_win"
    assert module.classify_score("1-1") == "draw"
    assert module.classify_score("0-2") == "team_b_win"
