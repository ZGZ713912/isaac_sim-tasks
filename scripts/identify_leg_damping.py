#!/usr/bin/env python3
"""Fit provisional installed-leg damping from separate RMCS revision 10 acquisitions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wheeled_tasks.chassis.full_robot_v202 import FullRobotV202
from wheeled_tasks.wheelbipe_port.damping_fit import identify
from wheeled_tasks.wheelbipe_port.damping_recording import Recording


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", nargs="+", type=Path)
    parser.add_argument("--quadratic", action="store_true", help="Include direction-specific quadratic rod drag")
    parser.add_argument("--output", type=Path, required=True, help="New JSON candidate file")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("The candidate output already exists")
    recordings = [Recording(path) for path in args.recordings]
    candidate = identify(FullRobotV202(), recordings, quadratic=args.quadratic)
    with args.output.open("x") as stream:
        json.dump(candidate, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for side, report in candidate["audit"].items():
        state = "provisional" if side in candidate["sides"] else "insufficient acquisition"
        print(f"{side} {state}, {report['used_stages']} usable strokes, {len(report['missing_cells'])} missing cells")
    print(args.output)
    return 0 if set(candidate["sides"]) == {"left", "right"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
