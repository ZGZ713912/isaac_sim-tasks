#!/usr/bin/env python3
"""Launch from this checkout even when another snapshot is installed."""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from wheelleg.training.launch import main

    main()
