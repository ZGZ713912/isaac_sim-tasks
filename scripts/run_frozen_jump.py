"""V28 24999 motion ABI. Sweep training labels or validate a separate trigger."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SHA = "b1582852197db6af0d01160fb5ce63094a4526144d75134278310e2f5ae79567"


def run(a):
    import torch
    from evaluate_v100_auto_jump import results
    from wheeled_tasks.wheelbipe_port.auto_jump import Approach
    from wheeled_tasks.wheelbipe_port.auto_jump_environment import AutoJumpEnv
    from wheeled_tasks.wheelbipe_port.config import WheelbipePortFlatCfg
    from wheeled_tasks.wheelbipe_port.motion import actor_from_state_dict
    from wheeled_tasks.wheelbipe_port.training_profile import (
        configure_profile,
        apply_phase,
        apply_simulation_clock,
        solver_settings,
    )

    policy_hold = None
    if a.window:
        from wheeled_tasks.wheelbipe_port.step_fusion import JumpWindow

        window = torch.load(a.window, map_location="cpu", weights_only=True)
        if window["actor_sha"] != SHA or min(a.speeds) < 1.2 or max(a.speeds) > 1.8:
            raise ValueError("Invalid V28 skill or speed range")
        net = JumpWindow().eval()
        net.load_state_dict(window["model"])
        outputs = net.choose(torch.tensor(a.speeds)).detach().tolist()
        policy_hold = [end for dist, end in outputs for _ in range(a.repeat)]
        cases = [
            Approach(
                speed=v,
                request_distance=dist,
                rise=0.2,
                start_distance=a.start,
                apex=0.55,
            )
            for v, (dist, end) in zip(a.speeds, outputs)
            for _ in range(a.repeat)
        ]
    else:
        cases = [
            Approach(
                speed=v, request_distance=x, rise=h, start_distance=a.start, apex=z
            )
            for v in a.speeds
            for x in a.distances
            for h in a.rises
            for z in a.apexes
            for end in a.tuck_ends
        ]
    cfg = WheelbipePortFlatCfg()
    cfg.scene.num_envs, cfg.scene.env_spacing, cfg.seed = len(cases), 6.0, a.seed
    cfg.sim.device = "cuda:0"
    configure_profile(cfg, "foundation-jump-v28")
    if a.geometry:
        from wheeled_tasks.wheelbipe_port.model import BUNDLE, digest

        geom = json.loads((a.geometry / "geometry.json").read_text())
        usd = a.geometry.resolve() / "robot.usda"
        if (
            digest(usd) != geom["usd_sha256"]
            or digest(BUNDLE / "robot.usda") != geom["v31_sha256"]
        ):
            raise ValueError("Unexpected detailed collision asset")
        cfg.robot_cfg.spawn.usd_path = str(usd)
    spec = cfg.port_mixed_spec
    apply_simulation_clock(cfg, a.physics_hz)
    solver = solver_settings(spec)
    props = cfg.robot_cfg.spawn.articulation_props
    props.solver_position_iteration_count = solver["position_iterations"]
    props.solver_velocity_iteration_count = solver["velocity_iterations"]
    cfg.robot_cfg.actuators["legs_act"].armature = 0.015795
    cfg.port_start_completed_updates = 25000
    cfg.port_randomization_profile = a.domain
    cfg.port_randomization_strength = float(a.domain != "nominal")
    apply_phase(cfg, 25000, spec)
    cfg.use_leg_random_start = False
    cfg.events.reset_base.params["pose_range"] = {}
    cfg.events.reset_base.params["velocity_range"] = {}
    cfg.episode_length_s = a.seconds + 2.0
    state = torch.load(a.checkpoint, map_location="cpu", weights_only=True)[
        "model_state_dict"
    ]
    actor = (
        actor_from_state_dict(state, 175, cfg.sim.device).eval().requires_grad_(False)
    )
    cfg.double_step = a.double
    env = AutoJumpEnv(cfg, cases, a.sensor)
    if a.sensor != "oracle":
        from wheeled_tasks.wheelbipe_port.step_fusion import RangePilot

        env.speed_ref = env.commands[:, 0]
        env.pilot = RangePilot(env, a.sensor, a.double)
        env.brake_speed = a.brake_speed
        env.brake_start = a.brake_start
        env.pilot.blank = a.blank
    hold = env.apex.new_tensor(a.tuck_ends).repeat(len(cases) // len(a.tuck_ends))
    if policy_hold:
        hold = env.apex.new_tensor(policy_hold)
    length = env.apex.new_full((len(cases), 2), 0.16)
    tuck = env.reset_lookup.sample(length, torch.zeros_like(length))
    ids = env._legs_act_idx
    target = (
        tuck[:, ids] - env.robot.data.default_joint_pos[:, ids]
    ) / env.leg_action_scale
    trace = []
    try:
        with torch.inference_mode():
            obs, _ = env.reset()
            for tick in range(round(a.seconds * a.policy_hz)):
                cmd = actor(obs["policy"])
                age = env._age() - env.request_s
                gain = ((age - 0.425) / 0.035).clamp(0.0, 1.0) * (
                    (hold + 0.10 - age) / 0.10
                ).clamp(0.0, 1.0)
                cmd[:, :4] = torch.lerp(cmd[:, :4], target, gain[:, None])
                if not cmd.isfinite().all():
                    raise ValueError("Nonfinite actor")
                obs, *_ = env.step(cmd)
                d = env.robot.data
                trace.append(
                    torch.cat(
                        (
                            d.root_link_pos_w - env.terrain.env_origins,
                            d.projected_gravity_b,
                            d.body_link_pos_w.flatten(1)
                            - env.terrain.env_origins.repeat(
                                1, len(env.robot.cad_body_names)
                            ),
                            d.body_link_quat_w.flatten(1),
                            env.finished[:, None],
                        ),
                        1,
                    ).cpu()
                )
                if env.finished.all():
                    break
            rows = results(env, cases)
            if hasattr(env, "pilot"):
                torch.save(torch.stack(env.pilot.log), a.output / "sensor.pt")
            for row, value in zip(rows, hold.tolist()):
                row["tuck_end_s"] = value
            (a.output / "rows.json").write_text(json.dumps(rows, allow_nan=False))
            torch.save(
                dict(names=env.robot.cad_body_names, trace=torch.stack(trace)),
                a.output / "motion.pt",
            )
            print("success", sum(row["success"] for row in rows), len(rows), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("output", "checkpoint"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--window", type=Path)
    p.add_argument("--geometry", type=Path)
    p.add_argument("--repeat", type=int, default=1)
    for key in ("speeds", "distances", "apexes", "rises"):
        p.add_argument("--" + key, type=float, nargs="+", required=key == "speeds")
    p.add_argument(
        "--sensor", choices=("oracle", "fused", "frame", "off"), default="oracle"
    )
    p.add_argument("--double", action="store_true")
    p.add_argument("--brake-speed", type=float)
    p.add_argument("--brake-start", type=float, default=0.46)
    p.add_argument(
        "--blank",
        nargs=2,
        type=float,
        help="Simulate a short loss of valid depth returns, exposure seconds",
    )
    p.add_argument("--tuck-ends", nargs="+", type=float, default=[0.0])
    p.add_argument("--start", type=float, default=1.6)
    p.add_argument("--seconds", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=173)
    p.add_argument("--physics-hz", type=int, choices=(200,), required=True)
    p.add_argument("--policy-hz", type=int, choices=(50,), required=True)
    p.add_argument("--domain", choices=("requested", "nominal"), default="nominal")
    p.add_argument("--python", help=argparse.SUPPRESS)
    a = p.parse_args()
    if not a.window and not (a.distances and a.rises and a.apexes):
        p.error("Choose a window or an explicit sweep")
    if a.window and (a.distances or a.rises or a.apexes or a.tuck_ends != [0.0]):
        p.error("Window selects timing for the 20 cm skill")
    if hashlib.sha256(a.checkpoint.read_bytes()).hexdigest() != SHA:
        p.error("Expected the V28 24999 checkpoint")
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / "args.json").write_text(json.dumps(vars(a), default=str))
    from wheeled_tasks.wheelbipe_port.model import expose_source

    expose_source()
    from isaaclab.app import AppLauncher

    app = AppLauncher(dict(headless=True, device="cuda:0", enable_cameras=False)).app
    try:
        run(a)
    except BaseException:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close(skip_cleanup=True)
