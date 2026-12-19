#!/usr/bin/env python3
"""Automated MuJoCo sim2sim cross-validation suite across USD, identified bundles, and closed-chain forms."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wheeled_sim2sim.runner import (
    DEFAULT_DEPLOYMENT_JSON,
    DEFAULT_ONNX,
    SimConfig,
    run_episode,
)

DEFAULT_USDS = [
    ROOT / "model/wheel_leg_v2.0.2/friction_v1/isaac/robot.usda",
    ROOT / "model/wheel_leg_v2.0.2/friction_v1/training/robot.usda",
]


def _cases():
    return [
        ("stand", 5.0, "standing", None, lambda _t: (0.0, 0.0, 0.305)),
        ("accel_forward", 6.0, "standing", None, lambda t: (1.2 if t >= 0.5 else 0.0, 0.0, 0.305)),
        ("spin_left", 5.0, "standing", None, lambda t: (0.0, 2.5 if t >= 0.5 else 0.0, 0.305)),
        (
            "height_scan",
            6.0,
            "standing",
            None,
            lambda t: (0.0, 0.0, 0.25 if t < 2.0 else (0.38 if t < 4.0 else 0.305)),
        ),
        ("abrupt_brake", 6.0, "standing", None, lambda t: (1.2 if t < 2.5 else 0.0, 0.0, 0.305)),
        ("push_reject", 6.0, "standing", 2.5, lambda _t: (0.0, 0.0, 0.305)),
        ("recover_belly", 8.0, "belly_down", None, lambda _t: (0.0, 0.0, 0.305)),
    ]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    p.add_argument("--deployment-json", type=Path, default=DEFAULT_DEPLOYMENT_JSON)
    p.add_argument("--usds", type=Path, nargs="+", default=DEFAULT_USDS)
    p.add_argument("--identified-dirs", type=Path, nargs="*", default=[])
    p.add_argument("--formulations", nargs="+", choices=("connect6", "tendon4"), default=["connect6", "tendon4"])
    p.add_argument("--solrefs", nargs="+", default=["0.002 1"])
    p.add_argument("--control-hz", type=int, choices=(200, 1000), default=200)
    p.add_argument("--physics-hz", type=int, default=2000)
    p.add_argument("--cases", nargs="*", default=None, help="Optional subset of case names")
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.output or (ROOT / ".codex/report/mujoco_sim2sim_v25" / f"cross_val_{ts}")
    traj_dir = out_dir / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)

    selected_cases = [c for c in _cases() if args.cases is None or c[0] in set(args.cases)]
    id_dirs = args.identified_dirs if args.identified_dirs else [None]

    rows = []
    for usd in args.usds:
        for id_dir in id_dirs:
            for form in args.formulations:
                solrefs = args.solrefs if form == "connect6" else ["0.002 1"]
                for sr in solrefs:
                    variant_id = f"{usd.parent.parent.name}_{usd.parent.name}__{form}__sr_{sr.replace(' ', '_')}"
                    if id_dir is not None:
                        variant_id += f"__{id_dir.name}"
                    for cname, secs, spawn, push_s, cmd_fn in selected_cases:
                        cfg = SimConfig(
                            usd_path=usd,
                            identified_dir=id_dir,
                            onnx_path=args.onnx,
                            deployment_json=args.deployment_json,
                            formulation=form,
                            physics_hz=args.physics_hz,
                            control_hz=args.control_hz,
                            solref=sr,
                            spawn=spawn,
                        )
                        summary = run_episode(
                            cfg,
                            seconds=secs,
                            command_fn=cmd_fn,
                            push_every_s=push_s,
                            record_trajectory=True,
                        )
                        csv_path = traj_dir / f"{variant_id}__{cname}.csv"
                        if summary.trajectory:
                            with csv_path.open("w", newline="") as f:
                                w = csv.DictWriter(f, fieldnames=list(summary.trajectory[0].keys()))
                                w.writeheader()
                                w.writerows(summary.trajectory)

                        row = asdict(summary)
                        row.pop("trajectory", None)
                        row["variant"] = variant_id
                        row["case"] = cname
                        row["solref"] = sr
                        rows.append(row)
                        print(
                            f"[{variant_id}] {cname:14s}: survived={str(summary.survived):5s} "
                            f"h={summary.mean_height_m:.3f}m vx_mae={summary.vx_mae_m_s:.3f} "
                            f"tilt_max={summary.max_tilt_deg:.1f}deg eq_max={summary.max_eq_viol_m:.2e}m"
                        )

    (out_dir / "report.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")

    md = [
        "# MuJoCo Sim2Sim V25 交叉验证报告\n",
        f"- ONNX: `{args.onnx}`",
        f"- Physics: `{args.physics_hz} Hz`, Control: `{args.control_hz} Hz`\n",
        "| Variant | Case | Survived | Recovered(s) | Mean H(m) | vx MAE(m/s) | wz MAE(rad/s) | Max Tilt(deg) | Max EqViol(m) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        rec = f"{r['recovered_at_s']:.2f}" if r["recovered_at_s"] is not None else "-"
        md.append(
            f"| {r['variant']} | {r['case']} | {r['survived']} | {rec} | "
            f"{r['mean_height_m']:.3f} | {r['vx_mae_m_s']:.3f} | {r['wz_mae_rad_s']:.3f} | "
            f"{r['max_tilt_deg']:.1f} | {r['max_eq_viol_m']:.2e} |"
        )
    (out_dir / "REPORT.md").write_text("\n".join(md) + "\n")
    print(f"\nSaved cross-validation report to: {out_dir}")


if __name__ == "__main__":
    main()
