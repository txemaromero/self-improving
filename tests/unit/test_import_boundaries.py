"""Top-level modules depend only on csia.core, never on each other."""

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "csia"
MODULES = ("entigraph", "s1", "sbp", "researcher")


def imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
    return names


def test_modules_do_not_import_each_other() -> None:
    violations = []
    for mod in MODULES:
        for py in (SRC / mod).rglob("*.py") if (SRC / mod).exists() else []:
            for name in imported_modules(py):
                parts = name.split(".")
                if parts[0] == "csia" and len(parts) > 1 and parts[1] in MODULES and parts[1] != mod:
                    violations.append(f"{py.relative_to(SRC)} imports {name}")
    assert not violations, "\n".join(violations)


def test_core_does_not_import_modules() -> None:
    violations = [
        f"{py.relative_to(SRC)} imports {name}"
        for py in (SRC / "core").rglob("*.py")
        for name in imported_modules(py)
        if name.split(".")[0] == "csia" and len(name.split(".")) > 1 and name.split(".")[1] in MODULES
    ]
    assert not violations, "\n".join(violations)
