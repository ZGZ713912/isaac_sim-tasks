"""Every package outside the direct simulation tasks is importable on a CPU host."""
import importlib
from pathlib import Path

import wheelleg


def test_cpu_modules():
    root = Path(wheelleg.__file__).parent
    for path in sorted(root.rglob("*.py")):
        parts = path.relative_to(root).with_suffix("").parts
        if parts[:2] == ("tasks", "direct") and parts[-1] != "__init__":
            continue
        if parts[-1] == "__init__":
            parts = parts[:-1]
        importlib.import_module(".".join(("wheelleg", *parts)))
