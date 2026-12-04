#!/usr/bin/env python3
"""Audit installed-leg loss estimates against held-out historical acquisitions."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wheeled_tasks.chassis.full_robot_v202 import FullRobotV202
from wheeled_tasks.wheelbipe_port.damping_fit import (
    TABLE, InverseDynamics, Linkage, baseline_axis, baseline_plant, solve_stages, stage_response,
)
from wheeled_tasks.wheelbipe_port.damping_recording import Recording


# Revision 7–9 moving plateaus and probes, excluding approach/settle stages.
WAVEFORMS = {2, 3, 6, 7}
TERMS = ("coulomb_nm", "motor_viscous_nm_s_rad", "armature_kg_m2", "gas_viscous_n_s_m",
         "gas_quadratic_n_s2_m2")


def score(stages, coefficient):
    mse = [np.mean((stage["matrix"] @ coefficient - stage["target"]) ** 2, axis=0)
           for stage in stages]
    return np.sqrt(np.mean(mse, axis=0)).tolist()


def analyze(groups, baseline, *, quadratic=False):
    prior = np.concatenate([baseline[key] for key in TERMS])
    all_stages = [stage for group in groups for stage in group]
    result = {"holdout": []}
    for index, held in enumerate(groups):
        if not held:
            continue
        train = [stage for i, group in enumerate(groups) if i != index for stage in group]
        fold = {"acquisition": index, "baseline_rmse_nm": score(held, prior)}
        try:
            coefficient, fold["design_condition"] = solve_stages(train, quadratic=quadratic)
            fold["fitted_rmse_nm"] = score(held, coefficient)
            fold["coefficients"] = parameters(coefficient)
        except ValueError as error:
            fold["reason"] = str(error)
        result["holdout"].append(fold)
    try:
        coefficient, result["design_condition"] = solve_stages(all_stages, quadratic=quadratic)
        result["coefficients"] = parameters(coefficient)
        result["fit_rmse_nm"] = score(all_stages, coefficient)
        result["baseline_rmse_nm"] = score(all_stages, prior)
    except ValueError as error:
        result["reason"] = str(error)
    return result


def parameters(coefficient):
    return {key: coefficient[2*i:2*i+2].tolist() for i, key in enumerate(TERMS)}


def audit(asset, inputs, side):
    spec, plant = baseline_plant(asset)
    linkage = Linkage(asset, json.loads(TABLE.read_text()), side)
    baseline = baseline_axis(spec, side)
    gravity = [0., 0., 0.]
    dynamics = InverseDynamics(asset, linkage, gravity)
    groups, sources = [], []
    for path in inputs:
        recording = Recording(path, legacy_side=side, legacy_gravity=gravity)
        if recording.raw_sha256 in {row["raw_sha256"] for row in sources}:
            raise ValueError(f"Duplicate acquisition: {path}")
        stages, used, excluded = [], [], []
        for stage in recording.stages():
            if stage["waveform"] not in WAVEFORMS:
                continue
            if stage["issues"]:
                excluded.append({"stage": stage["id"], "issues": stage["issues"]})
                continue
            try:
                row = stage_response(recording, stage, linkage, plant, dynamics,
                                     baseline["actuation_delay_s"])
                if not np.isfinite(row["matrix"]).all() or not np.isfinite(row["target"]).all():
                    raise ValueError("Nonfinite inverse-dynamics sample")
            except ValueError as error:
                excluded.append({"stage": stage["id"], "issues": [str(error)]})
                continue
            stages.append(row)
            used.append({**stage, "samples": len(row["target"]),
                         "slider_speed_p95_m_s": row["slider_speed_p95_m_s"]})
        groups.append(stages)
        sources.append({**recording.identity, "file": path.name, "used": used, "excluded": excluded,
                        "used_by_waveform": dict(Counter(row["waveform"] for row in used))})
    return {"sources": sources, "linear": analyze(groups, baseline),
            "quadratic": analyze(groups, baseline, quadratic=True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, nargs="+", required=True, help="Horizontal legacy CSVs")
    parser.add_argument("--right", type=Path, nargs="+", required=True, help="Horizontal legacy CSVs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    asset = FullRobotV202()
    report = {"schema": "wheelbipe-legacy-leg-identification-audit-v1", "runtime_admissible": False,
              "scope": "Horizontal historical runs, encoded torque and CAD geometry. Gas terms are installed-pair equivalent losses on a fixed static curve. No measured output torque or spring force.",
              "axis_order": ["hip", "knee"], "gas_direction_order": ["compression", "rebound"],
              "sides": {side: audit(asset, getattr(args, side), side) for side in ("left", "right")}}
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
