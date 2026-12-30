#!/usr/bin/env python3
"""Lightweight repository sanity check (stdlib only)."""

from pathlib import Path
import ast
import sys

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    errors = []
    python_files = [
        p
        for p in ROOT.rglob("*.py")
        if ".git" not in p.parts and "__pycache__" not in p.parts
    ]
    for path in python_files:
        try:
            ast.parse(path.read_text(encoding="utf-8"))
        except Exception as exc:  # pragma: no cover - reporting tool
            errors.append(f"{path.relative_to(ROOT)}: {exc}")

    required = [
        "run.py",
        "README.md",
        "requirements.txt",
        "agent/hamhppo.py",
        "agent/hamhppo_rec.py",
        "configs/tsc/hamhppo_rec300.yml",
    ]
    for rel in required:
        if not (ROOT / rel).exists():
            errors.append(f"missing required file: {rel}")

    for path in sorted(ROOT.glob("configs/tsc/*.yml")):
        if path.name == "base.yml":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "path:" not in text:
            errors.append(f"config missing path: {path.relative_to(ROOT)}")

    print(f"checked {len(python_files)} Python files")
    if errors:
        print("FAILED")
        print("\n".join(errors))
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
