"""Strict decoupling & CI-dependency guard for HPC-Kernels-Lab.

Enforces:
1. Zero imports from private/sibling SAR repositories (`uavsar_*`).
2. Zero `scipy` imports across `src/`, `scripts/`, `tests/`, and `benchmarks/` so GitHub Actions CI
   stays 100% pure NumPy without optional heavy scientific packages.
"""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_SIBLING_IMPORTS = {
    "uavsar_sim",
    "uavsar_imaging",
    "uavsar_app",
    "uavsar_ai",
    "uavsar_factory",
}
FORBIDDEN_OPTIONAL_IMPORTS = {
    "scipy",
}


def _collect_import_violations(paths: list[Path], forbidden: set[str]) -> list[str]:
    violations: list[str] = []
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in forbidden:
                        violations.append(f"{path.relative_to(REPO_ROOT)}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in forbidden:
                    violations.append(f"{path.relative_to(REPO_ROOT)}: from {node.module} import ...")
    return violations


def test_zero_coupling_to_sibling_repositories() -> None:
    py_files = (
        list((REPO_ROOT / "src").rglob("*.py"))
        + list((REPO_ROOT / "scripts").rglob("*.py"))
        + list((REPO_ROOT / "tests").rglob("*.py"))
        + list((REPO_ROOT / "benchmarks").rglob("*.py"))
    )
    assert py_files, "Expected Python source files under src/, scripts/, tests/, or benchmarks/"

    violations = _collect_import_violations(py_files, FORBIDDEN_SIBLING_IMPORTS)
    assert not violations, f"Forbidden sibling repo imports detected: {violations}"


def test_zero_scipy_imports_for_pure_numpy_ci() -> None:
    py_files = (
        list((REPO_ROOT / "src").rglob("*.py"))
        + list((REPO_ROOT / "scripts").rglob("*.py"))
        + list((REPO_ROOT / "tests").rglob("*.py"))
        + list((REPO_ROOT / "benchmarks").rglob("*.py"))
    )
    assert py_files, "Expected Python source files under src/, scripts/, tests/, or benchmarks/"

    violations = _collect_import_violations(py_files, FORBIDDEN_OPTIONAL_IMPORTS)
    assert not violations, f"Forbidden scipy imports detected (CI is pure NumPy): {violations}"
