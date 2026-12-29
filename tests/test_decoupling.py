"""Strict decoupling guard ensuring HPC-Kernels-Lab never imports private/sibling SAR repos."""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_IMPORTS = {
    "uavsar_sim",
    "uavsar_imaging",
    "uavsar_app",
    "uavsar_ai",
    "uavsar_factory",
}


def test_zero_coupling_to_sibling_repositories() -> None:
    py_files = list((REPO_ROOT / "src").rglob("*.py")) + list((REPO_ROOT / "scripts").rglob("*.py"))
    assert py_files, "Expected Python source files under src/ or scripts/"

    violations: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in FORBIDDEN_IMPORTS:
                        violations.append(f"{path.relative_to(REPO_ROOT)}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in FORBIDDEN_IMPORTS:
                    violations.append(f"{path.relative_to(REPO_ROOT)}: from {node.module} import ...")

    assert not violations, f"Forbidden sibling repo imports detected: {violations}"
