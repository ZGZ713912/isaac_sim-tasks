#!/usr/bin/env python3
"""Run V25 ONNX in MuJoCo (Milestone 1 single-episode runner)."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import mujoco.viewer
from wheeled_sim2sim.runner import (
    DEFAULT_DEPLOYMENT_JSON,
    DEFAULT_ONNX,
    DEFAULT_USD,
    MuJoCoV25Env,
    SimConfig,
    run_episode,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--usd", type=Path, default=DEFAULT_USD)
    p.add_argument("--identified-dir", type=Path, default=None)
    p.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    p.add_argument("--deployment-json", type=Path, default=DEFAULT_DEPLOYMENT_JSON)
    p.add_argument("--formulation", choices=("connect6", "tendon4"), default="connect6")
    p.add_argument("--physics-hz", type=int, default=2000)
    p.add_argument("--control-hz", type=int, choices=(200, 1000), default=200)
    p.add_argument("--scene", choices=("flat", "arena"), default="flat")
    p.add_argument("--spawn", choices=("standing", "belly_down", "left", "right", "inverted"), default="standing")
    p.add_argument("--vx", type=float, default=0.0)
    p.add_argument("--wz", type=float, default=0.0)
    p.add_argument("--height", type=float, default=0.305)
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--push-every", type=float, default=None)
    p.add_argument("--gimbal-disturbance", action="store_true")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--realtime", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--output-json", type=Path, default=None)
    args = p.parse_args()

    cfg = SimConfig(
        usd_path=args.usd,
        identified_dir=args.identified_dir,
        onnx_path=args.onnx,
        deployment_json=args.deployment_json,
        formulation=args.formulation,
        physics_hz=args.physics_hz,
        control_hz=args.control_hz,
        scene=args.scene,
        spawn=args.spawn,
        gimbal_disturbance=args.gimbal_disturbance,
    )

    if args.headless:
        summary = run_episode(
            cfg,
            seconds=args.seconds,
            command_fn=lambda _t: (args.vx, args.wz, args.height),
            push_every_s=args.push_every,
        )
        out = asdict(summary)
        out.pop("trajectory", None)
        print(json.dumps(out, indent=2, ensure_ascii=False))
        if args.output_json:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
        return

    env = MuJoCoV25Env(cfg)
    env.reset()
    viewer = mujoco.viewer.launch_passive(env.model, env.data)
    t_next = time.monotonic()
    total_ticks = int(round(args.seconds / env.policy_dt))
    try:
        for tick in range(total_ticks):
            if not viewer.is_running():
                break
            info = env.step_policy_tick(args.vx, args.wz, args.height)
            viewer.sync()
            if args.realtime:
                t_next += env.policy_dt
                sleep_s = t_next - time.monotonic()
                if sleep_s > 0:
                    time.sleep(sleep_s)
            if tick % 25 == 0:
                print(
                    f"t={info['t']:5.2f}s phase={info['phase']:7s} h={info['height_m']:.3f}m "
                    f"vx={info['vx_m_s']:+.2f} wz={info['wz_rad_s']:+.2f} "
                    f"tilt={info['tilt_deg']:4.1f}deg eq={info['eq_viol_m']:.2e}m"
                )
    finally:
        viewer.close()


if __name__ == "__main__":
    main()
