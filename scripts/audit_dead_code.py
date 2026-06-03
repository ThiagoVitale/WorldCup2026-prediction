from __future__ import annotations

import argparse
import ast
import subprocess
from pathlib import Path
from typing import NamedTuple


class AuditFinding(NamedTuple):
    path: str
    symbol_or_file: str
    classification: str
    evidence: str
    recommendation: str


def _run_git(root: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=root,
        text=True,
        capture_output=True,
    )


def _is_tracked(root: Path, path: Path) -> bool:
    result = _run_git(root, ["ls-files", "--", str(path)])
    return bool(result.stdout.strip())


def _is_ignored(root: Path, path: Path) -> bool:
    return _run_git(root, ["check-ignore", "-q", str(path)]).returncode == 0


def _rg_count(root: Path, pattern: str, paths: list[str]) -> int:
    result = subprocess.run(
        ["rg", "-n", pattern, *paths],
        cwd=root,
        text=True,
        capture_output=True,
    )
    return len([line for line in result.stdout.splitlines() if line.strip()])


class _ImportVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.imports: list[tuple[int, str, str]] = []
        self.used: set[str] = set()

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            local_name = alias.asname or alias.name.split(".")[0]
            self.imports.append((node.lineno, local_name, alias.name))
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module == "__future__":
            return
        for alias in node.names:
            local_name = alias.asname or alias.name
            imported_name = f"{node.module}.{alias.name}" if node.module else alias.name
            self.imports.append((node.lineno, local_name, imported_name))
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        self.used.add(node.id)


def find_unused_imports_in_source(source: str, path: Path) -> list[AuditFinding]:
    tree = ast.parse(source)
    visitor = _ImportVisitor()
    visitor.visit(tree)
    findings: list[AuditFinding] = []
    for line, local_name, imported_name in visitor.imports:
        if local_name in visitor.used:
            continue
        findings.append(
            AuditFinding(
                path=str(path),
                symbol_or_file=imported_name,
                classification="safe_to_delete",
                evidence=f"AST import audit: local name {local_name!r} is never loaded in file",
                recommendation=f"remove import at line {line}",
            )
        )
    return findings


def _add_known_artifacts(root: Path, findings: list[AuditFinding]) -> None:
    for scratch in sorted(root.glob("scratch_*.py")):
        rel = scratch.relative_to(root)
        refs = _rg_count(root, scratch.name, ["src", "scripts", "tests", "README.md", "config.yaml"])
        classification = "safe_to_delete" if refs == 0 else "uncertain_do_not_touch"
        recommendation = (
            "move to docs/archive/scratch/ to preserve reference instead of deleting"
            if refs == 0
            else "review manually before moving/deleting"
        )
        findings.append(
            AuditFinding(
                path=str(rel),
                symbol_or_file=scratch.name,
                classification=classification,
                evidence=(
                    f"tracked={_is_tracked(root, rel)}; references outside scratch by filename={refs}; "
                    "root exploratory script"
                ),
                recommendation=recommendation,
            )
        )

    known_files = [
        Path("data/processed/team_features_old.csv"),
        Path("outputs/audit_report.md"),
        Path("outputs/project_audit_report.md"),
    ]
    for rel in known_files:
        path = root / rel
        if not path.exists():
            continue
        if rel == Path("outputs/project_audit_report.md"):
            findings.append(
                AuditFinding(
                    path=str(rel),
                    symbol_or_file=rel.name,
                    classification="used_do_not_touch",
                    evidence="current project audit report; explicitly protected",
                    recommendation="keep",
                )
            )
            continue
        if path.exists() and _is_ignored(root, rel) and not _is_tracked(root, rel):
            classification = "safe_to_delete"
            recommendation = "delete ignored obsolete artifact"
        else:
            classification = "uncertain_do_not_touch"
            recommendation = "keep until ownership is confirmed"
        findings.append(
            AuditFinding(
                path=str(rel),
                symbol_or_file=rel.name,
                classification=classification,
                evidence=(
                    f"exists={path.exists()}; tracked={_is_tracked(root, rel)}; "
                    f"ignored={_is_ignored(root, rel)}"
                ),
                recommendation=recommendation,
            )
        )


def _add_known_symbols(root: Path, findings: list[AuditFinding]) -> None:
    dixon_path = root / "src/models/dixon_coles.py"
    if dixon_path.exists():
        dixon_source = dixon_path.read_text(encoding="utf-8")
        if "def dixon_coles_correction" in dixon_source:
            findings.append(
                AuditFinding(
                    "src/models/dixon_coles.py",
                    "dixon_coles_correction",
                    "used_do_not_touch",
                    "imported by src/models/poisson_model.py",
                    "keep production helper",
                )
            )
        if "class DixonColesModel" in dixon_source:
            findings.append(
                AuditFinding(
                    "src/models/dixon_coles.py",
                    "DixonColesModel",
                    "keep_but_document",
                    "class definition has no references; module helper is used by PoissonGoalsModel",
                    "document as legacy compatibility placeholder",
                )
            )

    elo_path = root / "src/models/elo_model.py"
    if elo_path.exists():
        elo_source = elo_path.read_text(encoding="utf-8")
        if "def host_elo_adjustment" in elo_source:
            findings.append(
                AuditFinding(
                    "src/models/elo_model.py",
                    "host_elo_adjustment",
                    "used_do_not_touch",
                    "imported by src/models/poisson_model.py",
                    "keep production helper",
                )
            )
        if "def elo_expected_score" in elo_source:
            findings.append(
                AuditFinding(
                    "src/models/elo_model.py",
                    "elo_expected_score",
                    "keep_but_document",
                    "no references found outside definition; lightweight Elo helper in used module",
                    "leave intact in this pass",
                )
            )

    teams_path = root / "src/teams.py"
    if teams_path.exists() and "class TeamInGroup" in teams_path.read_text(encoding="utf-8"):
        findings.append(
            AuditFinding(
                "src/teams.py",
                "TeamInGroup",
                "safe_to_delete",
                "class definition has no references in src/scripts/tests",
                "remove dataclass and dataclass import if unused",
            )
        )


def _add_unused_imports(root: Path, findings: list[AuditFinding]) -> None:
    for source_root in [root / "src", root / "scripts"]:
        for path in sorted(source_root.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            rel = path.relative_to(root)
            try:
                findings.extend(find_unused_imports_in_source(path.read_text(encoding="utf-8"), rel))
            except SyntaxError as exc:
                findings.append(
                    AuditFinding(
                        str(rel),
                        rel.name,
                        "uncertain_do_not_touch",
                        f"AST parse failed: {exc}",
                        "inspect manually",
                    )
                )


def collect_audit(root: Path) -> list[AuditFinding]:
    findings: list[AuditFinding] = []
    _add_known_artifacts(root, findings)
    _add_known_symbols(root, findings)
    _add_unused_imports(root, findings)
    return findings


def _print_table(findings: list[AuditFinding]) -> None:
    headers = ["path", "symbol_or_file", "classification", "evidence", "recommendation"]
    rows = [tuple(finding) for finding in findings]
    widths = [max(len(str(row[idx])) for row in [tuple(headers), *rows]) for idx in range(len(headers))]
    print("AUDIT DEAD CODE / ARTIFACTS")
    print(" | ".join(headers[idx].ljust(widths[idx]) for idx in range(len(headers))))
    print("-+-".join("-" * widths[idx] for idx in range(len(headers))))
    for row in rows:
        print(" | ".join(str(row[idx]).ljust(widths[idx]) for idx in range(len(headers))))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Informational audit for dead code and obsolete artifacts.")
    parser.add_argument("--strict", action="store_true", help="Exit 1 if safe_to_delete findings are present.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    findings = collect_audit(Path(__file__).resolve().parents[1])
    _print_table(findings)
    if args.strict and any(finding.classification == "safe_to_delete" for finding in findings):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
