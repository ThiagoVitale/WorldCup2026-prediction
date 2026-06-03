from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_script_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "audit_dead_code.py"
    spec = importlib.util.spec_from_file_location("audit_dead_code", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_find_unused_imports_reports_only_unused_names() -> None:
    module = _load_script_module()
    source = "import os\nimport sys\nfrom pathlib import Path\nprint(sys.version)\nPath('x')\n"

    findings = module.find_unused_imports_in_source(source, Path("sample.py"))

    assert [(finding.symbol_or_file, finding.classification) for finding in findings] == [
        ("os", "safe_to_delete")
    ]
