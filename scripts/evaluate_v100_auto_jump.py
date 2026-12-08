#!/usr/bin/env python3
"""Sweep or replay automatic jump requests against a frozen V24 actor in Isaac Sim."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import random
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
CONTRACT_FILE = ROOT/"contracts/wheelbipe_auto_jump_v100.json"
LANDING_FILE = ROOT/"contracts/wheelbipe_auto_jump_landing_v100.json"
TOF_FILE = ROOT/"contracts/wheelbipe_tof_v100.json"
sys.path.insert(0, str(ROOT/"src"))


def approaches(args, approach):
    if args.cases:
        rows = json.loads(args.cases.read_text())
        if not isinstance(rows, list) or not rows:
            raise ValueError("--cases requires a nonempty JSON array of approaches")
        return [approach(**row) for row in rows]
    rng = random.Random(args.seed)
    return [approach(surface=surface, speed=speed, request_distance=distance, start_distance=start,
                     rise=height if height is not None else rng.uniform(*args.rise_range),
                     yaw_deg=args.yaw, lateral_m=args.lateral, apex=apex, crossing_speed=crossing,
                     crossing_start_s=args.crossing_start)
            for surface in args.surfaces for speed in args.speeds for distance in args.distances
            for start in args.starts for apex in args.apexes for crossing in args.crossing_speeds
            for height in (args.rises if args.rise_range is None else [None]) for _ in range(args.repeat)]


def results(env, cases):
    import torch
    from wheeled_tasks.wheelbipe_port.auto_jump import FIELDS

    landing = env.landing
    tensors = dict(request_m=env.request_dx, request_s=env.first_request_s, request_vx_m_s=env.request_vx,
                   requests=env.request_count, liftoff_s=env.airborne_s, landed_s=landing.stable_s,
                   liftoff_vx_m_s=env.airborne_vx,
                   landing_wheel_x_m=landing.stable_x, min_edge_clearance_m=landing.clearance.amin(-1),
                   peak_bilateral_wheel_bottom_m=env.peak_bottom, body_strike=env.struck_body,
                   max_wheel_x_above_top_m=env.max_wheel_x_above_top,
                   min_lens_distance_m=env.min_lens_distance, first_body_strike_s=env.body_strike_s,
                   wheel_strike=env.struck_wheel, terminated=env.terminated, success=env.succeeded,
                   stable_on_deck=landing.stable_on_deck, safe_touchdown=landing.safe_touchdown,
                   stable_inside=landing.stable_inside,
                   minimum_touchdown_margin_m=landing.first_touchdown_margin.amin(-1),
                   first_riser_pixels_s=env.first_visible_s, first_riser_pixels_distance_truth_m=env.first_visible_m,
                   first_riser_pixels_vx_m_s=env.first_visible_vx, first_riser_pixels_distance_estimate_m=env.first_visible_est_m,
                   first_riser_pixels_age_s=env.first_visible_age_s)
    if env.tof is not None and env.sensor is not None:
        transport = env.sensor.transport
        tensors["first_sensor_delivery_s"] = (transport.first_delivery.float()/env.tof.rate_hz).masked_fill(
            transport.first_delivery < 0, torch.nan)
        tensors["received_sensor_frames"] = transport.total_received
    cpu = {key: tensor.detach().cpu().tolist() for key, tensor in tensors.items()}
    proprioception = env.request_state.cpu().tolist()
    touchdown = dict(time_s=landing.first_touchdown_s.cpu().tolist(),
                     wheel_center_x_m=landing.first_touchdown_x.cpu().tolist(),
                     wheel_center_y_m=landing.first_touchdown_y.cpu().tolist(),
                     edge_margin_m=landing.first_touchdown_margin.cpu().tolist(),
                     surface_error_m=landing.first_touchdown_z_error.cpu().tolist(),
                     on_deck=landing.first_touchdown_deck.cpu().tolist(),
                     edge_crossing_clearance_m=landing.clearance.cpu().tolist())
    rows = []
    for i, case in enumerate(cases):
        row = asdict(case)
        row.update({key: (value[i] if not isinstance(value[i], float) or math.isfinite(value[i]) else None)
                    for key, value in cpu.items()})
        row["first_touchdown"] = {
            side: {key: value[i][j] if math.isfinite(value[i][j]) else None for key, value in touchdown.items()}
            for j, side in enumerate(("left", "right"))
        }
        if row["liftoff_s"] is not None and row["request_s"] is not None:
            row["request_to_liftoff_s"] = row["liftoff_s"]-row["request_s"]
        if row["request_s"] is not None:
            row["request_proprioception"] = {key: value if math.isfinite(value) else None
                                             for key, value in zip(FIELDS, proprioception[i])}
        rows.append(row)
    if not torch.isfinite(env.port_constraint_gap_peak):
        raise ValueError("Non-finite simulation state")
    return rows


def simulate(args, cases, app):
    import torch
    from wheeled_tasks.wheelbipe_port.auto_jump import CONTRACT, CONTRACT_FILE, TerrainTriggerNet, validate_window
    from wheeled_tasks.wheelbipe_port.auto_jump_environment import AutoJumpEnv
    from wheeled_tasks.wheelbipe_port.config import WheelbipePortFlatCfg
    from wheeled_tasks.wheelbipe_port.motion import actor_from_state_dict
    from wheeled_tasks.wheelbipe_port.tof_array import TOF, ToFConfig
    from wheeled_tasks.wheelbipe_port.tof_trigger import ToFTerrainNet, validate_tof_window
    from wheeled_tasks.wheelbipe_port.training_profile import (
        apply_phase, apply_simulation_clock, configure_profile, physics_frequency, solver_settings,
    )
    from torch.utils.tensorboard import SummaryWriter

    args.output.mkdir(parents=True, exist_ok=False)
    cfg = WheelbipePortFlatCfg()
    cfg.scene.num_envs, cfg.scene.env_spacing, cfg.seed = len(cases), 6., args.seed
    cfg.sim.device = args.device
    profile = CONTRACT["locomotion_profile"]
    configure_profile(cfg, profile)
    spec = cfg.port_mixed_spec
    apply_simulation_clock(cfg, physics_frequency(spec, args.physics_hz))
    cfg.sim.physx.solver_type = 1
    solver = solver_settings(spec)
    cfg.robot_cfg.spawn.articulation_props.solver_position_iteration_count = solver["position_iterations"]
    cfg.robot_cfg.spawn.articulation_props.solver_velocity_iteration_count = solver["velocity_iterations"]
    cfg.robot_cfg.actuators["legs_act"].armature = .015795
    cfg.port_start_completed_updates = 20000
    cfg.port_randomization_profile = args.domain
    cfg.port_randomization_strength = float(args.domain != "nominal")
    apply_phase(cfg, 20000, spec)
    cfg.use_leg_random_start = False
    cfg.events.reset_base.params["pose_range"] = {}
    cfg.events.reset_base.params["velocity_range"] = {}
    cfg.episode_length_s = args.seconds+2.
    if args.gui:
        cfg.viewer.eye = (1.65, -1.65, 1.30)
        cfg.viewer.lookat = (-.15, 0., .14)
    actor = actor_from_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model_state_dict"],
                                  175, args.device).requires_grad_(False)
    trigger, window = None, None
    tof = ToFConfig(args.tof_pitch) if args.sensor == "tof" else None
    contract_hash = tof.sha256 if tof is not None else hashlib.sha256(CONTRACT_FILE.read_bytes()).hexdigest()
    if args.mode == "auto":
        model_info = torch.load(args.trigger, map_location="cpu", weights_only=True)
        if model_info["contract_sha256"] != contract_hash or model_info.get("sensor", "depth") != args.sensor:
            raise ValueError("Trigger weights must match the selected sensor, including the ToF pitch. Retrain for new optics.")
        if tof is None:
            window, trigger = validate_window(model_info["window"]), TerrainTriggerNet()
        else:
            window, trigger = validate_tof_window(model_info["window"]), ToFTerrainNet()
        trigger.to(args.device).eval().requires_grad_(False)
        trigger.load_state_dict(model_info["state_dict"])
        cases = [replace(case, apex=window["requested_apex_m"], crossing_speed=window.get("crossing_speed_m_s"),
                         crossing_start_s=window.get("crossing_start_s", 0.)) for case in cases]

    receipt = dict(status="running", mode=args.mode, domain=args.domain, seed=args.seed,
                   physics_hz=args.physics_hz, policy_hz=args.policy_hz, physics_solver=solver,
                   hardware_io=False, ppo_updates=0, locomotion_profile_sha256=cfg.port_profile_sha256,
                   locomotion_checkpoint_sha256=args.checkpoint_digest, perception_contract_sha256=contract_hash,
                   request_window=window, depth_dropout_probability=args.depth_dropout,
                   landing_contract_sha256=hashlib.sha256(LANDING_FILE.read_bytes()).hexdigest(),
                   graphics_enabled=args.gui, recording_enabled=args.record, requested_seconds=args.seconds)
    receipt["sensor"] = args.sensor
    if tof is not None:
        receipt["sensor_config"] = {**TOF, "pitch_down_deg": tof.pitch_down_deg,
                                    "pinhole_diagonal_fov_deg": tof.pinhole_diagonal_fov_deg}
    env = writer = viewer = None
    traces = []
    started = time.monotonic()
    try:
        env = AutoJumpEnv(cfg, cases, args.mode, model=trigger, window=window, tof=tof,
                          render_mode="human" if args.gui else None)
        if args.mode != "oracle" or args.gui or args.oracle_sensor:
            from wheeled_tasks.wheelbipe_port.auto_jump_sensor import JumpDepthStream, JumpToFStream
            env.sensor = (JumpToFStream(env, tof, args.seed, dropout=args.depth_dropout) if tof is not None
                          else JumpDepthStream(env, args.seed, dense=args.gui, dropout=args.depth_dropout))
        if args.gui:
            from wheeled_tasks.wheelbipe_port.auto_jump_view import JumpViewer
            viewer = JumpViewer(env, args.output, video=args.record)
        writer = SummaryWriter(str(args.output/"events"))
        with torch.inference_mode():
            obs, _ = env.reset()
            if obs["policy"].shape != (len(cases), 175) or not torch.isfinite(obs["policy"]).all():
                raise ValueError("V24 actor input differs from its frozen contract")
            for step in range(round(args.seconds*args.policy_hz)):
                if not app.is_running():
                    break
                wall_start = time.monotonic()
                obs, _, _, _, _ = env.step(actor(obs["policy"]))
                root = env.robot.data.root_pos_w-env.terrain.env_origins
                trace = torch.stack((env._lens_distance_truth(), root[:, 2], env.robot.data.root_lin_vel_w[:, 0],
                                     env.peak_bottom, torch.isfinite(env.request_s), env.entered_air,
                                     env.succeeded, env.struck_body, env.struck_wheel), dim=-1)
                if env.perception is not None:
                    trace = torch.cat((trace, torch.stack(env.perception, dim=-1)), dim=-1)
                traces.append(trace.cpu())
                if viewer is not None:
                    viewer.update(step)
                    time.sleep(max(0., .025-(time.monotonic()-wall_start)))
                if step % 50 == 0:
                    writer.add_scalar("V100/requested_count", float(env.request_count.sum()), step)
                    writer.add_scalar("V100/stable_platform_landing_count", float(env.landing.stable_on_deck.sum()), step)
                    writer.add_scalar("V100/safe_touchdown_count", float(env.succeeded.sum()), step)
                if env.finished.all() and args.mode != "collect":
                    break
        if not traces:
            raise ValueError("Simulation ended before the first policy step")
        torch.save(torch.stack(traces), args.output/"trace.pt")
        receipt["trace_columns"] = ["lens_distance_truth_m", "base_height_truth_m", "base_vx_truth_m_s",
                                    "max_bilateral_clearance_m", "requested", "entered_air", "success",
                                    "body_strike", "wheel_strike"]
        if env.perception is not None:
            auxiliary = "predicted_rise_m" if tof is not None else "request_probability"
            receipt["trace_columns"] += ["step_probability", "predicted_distance_m", auxiliary]
        receipt.update(status="complete", elapsed_s=time.monotonic()-started, simulated_steps=len(traces),
                       actor_input_dim=175, rows=results(env, cases),
                       sensor_exposures=0 if env.sensor is None else env.sensor.captures,
                       max_constraint_gap_m=float(env.port_constraint_gap_peak))
        if tof is None:
            receipt["camera_frames"] = receipt["sensor_exposures"]
        if trigger is not None:
            receipt["trigger_sha256"] = hashlib.sha256(args.trigger.read_bytes()).hexdigest()
        if args.mode == "collect":
            images, state, truth, ready = (torch.stack(values) for values in zip(*env.samples))
            torch.save(dict(images=images, state=state, truth_m=truth, ready=ready,
                            cases=[asdict(c) for c in cases], seed=args.seed, domain=args.domain,
                            sensor=args.sensor, sensor_config=receipt.get("sensor_config"),
                            contract_sha256=contract_hash), args.output/"dataset.pt")
        if viewer is not None:
            viewer.save()
            receipt["video_frames"] = viewer.frames
            viewer.close()
            viewer = None
    except BaseException as error:
        receipt.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        (args.output/"receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False)+"\n")
        if viewer is not None:
            viewer.close()
        if writer is not None:
            writer.close()
        if env is not None:
            env.close()
    rows = receipt["rows"]
    print(json.dumps(dict(output=str(args.output), successful=sum(r["success"] for r in rows),
                          stable_on_deck=sum(r["stable_on_deck"] for r in rows),
                          up_cases=sum(r["surface"] == "up" for r in rows),
                          false_requests=sum(r["requests"] for r in rows if r["surface"] != "up"))), flush=True)


def main():
    # Start Kit before importing Torch and NumPy. The GUI loads its bundled
    # native extensions during startup and must initialize NumPy as one package.
    contract = json.loads(CONTRACT_FILE.read_text())
    tof_defaults = json.loads(TOF_FILE.read_text())

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("oracle", "collect", "auto"), required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--trigger", type=Path)
    p.add_argument("--sensor", choices=("tof", "depth"), default="tof",
                   help="8x8 ToF by default. Select depth to replay legacy camera records.")
    p.add_argument("--tof-pitch", type=float, default=tof_defaults["pitch_down_deg"],
                   help="ToF tilt below the horizontal in degrees")
    p.add_argument("--oracle-sensor", action="store_true", help="Record sensor data in the truth-only oracle run")
    p.add_argument("--cases", type=Path, help="JSON array of approaches instead of the Cartesian CLI sweep")
    p.add_argument("--surfaces", nargs="+", choices=("up", "flat", "down", "wall", "tall", "bump"), default=["up"])
    p.add_argument("--speeds", nargs="+", type=float)
    heights = p.add_mutually_exclusive_group()
    heights.add_argument("--rises", nargs="+", type=float, default=[contract["test_step_m"]])
    heights.add_argument("--rise-range", nargs=2, type=float, metavar=("MIN_M", "MAX_M"))
    p.add_argument("--distances", nargs="+", type=float, default=[.27])
    p.add_argument("--starts", nargs="+", type=float, default=[.85])
    p.add_argument("--apexes", nargs="+", type=float, default=[contract["requested_apex_m"]])
    p.add_argument("--crossing-speeds", nargs="+", type=float, default=[None])
    p.add_argument("--crossing-start", type=float, default=.28)
    p.add_argument("--yaw", type=float, default=0.)
    p.add_argument("--lateral", type=float, default=0.)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--seed", type=int, default=173)
    p.add_argument("--seconds", type=float, default=4.5)
    p.add_argument("--device", default="cuda:0")
    domains = json.loads((ROOT/"contracts/wheel_leg_randomization_study_v2.json").read_text())["profiles"]
    p.add_argument("--domain", choices=tuple(domains), default="nominal")
    p.add_argument("--physics-hz", type=int, choices=(contract["physics_hz"],), default=contract["physics_hz"])
    p.add_argument("--policy-hz", type=int, choices=(contract["policy_hz"],), default=contract["policy_hz"])
    p.add_argument("--sensor-dropout", "--depth-dropout", dest="depth_dropout", type=float, default=0.,
                   help="Independent probability of losing a frame")
    p.add_argument("--gui", action="store_true")
    p.add_argument("--record", action="store_true", help="Save the GUI viewport as a 25 FPS MP4")
    p.add_argument("--python", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.speeds is None:
        args.speeds = [.96] if args.mode == "auto" else [.5]
    if args.output.exists() or not args.checkpoint.is_file() or (args.mode == "auto" and
            (args.trigger is None or not args.trigger.is_file())):
        p.error("Use a new output directory and existing versions of the required weights")
    if not 1. <= args.seconds <= 8. or not 0. <= args.depth_dropout <= 1. or (args.record and not args.gui):
        p.error("Require 1–8 seconds and GUI for video recording")
    if args.rise_range and (args.cases or not .10 <= args.rise_range[0] <= args.rise_range[1] <= .25):
        p.error("Random height requires an ordered range in [0.10, 0.25] m and no explicit --cases")
    if not -10. <= args.tof_pitch <= 50. or (args.oracle_sensor and args.mode != "oracle"):
        p.error("Use ToF pitch in [-10°, 50°] and --oracle-sensor only in oracle mode")
    if not importlib.metadata.version("isaacsim").startswith("5.1."):
        p.error("Use the Isaac Sim 5.1 V24 interpreter")
    args.checkpoint_digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if args.checkpoint_digest != contract["locomotion_checkpoint_sha256"]:
        p.error("Select the authenticated V24 model_19999.pt checkpoint")
    from wheeled_tasks.wheelbipe_port.model import expose_source
    expose_source()
    from isaaclab.app import AppLauncher
    app = AppLauncher(dict(headless=not args.gui, device=args.device, enable_cameras=False)).app
    try:
        from wheeled_tasks.wheelbipe_port.auto_jump import Approach

        cases = approaches(args, Approach)
        if not 1 <= len(cases) <= 128 or (args.gui and len(cases) != 1):
            p.error("Require 1–128 approaches and exactly one for GUI")
        for case in cases:
            if (case.surface not in ("up", "flat", "down", "wall", "tall", "bump")
                    or not 0. <= case.speed <= 2.7 or not .07 <= case.request_distance <= 1.8
                    or not .25 <= case.start_distance <= 3.4 or not .10 <= case.rise <= .25
                    or not abs(case.yaw_deg) <= 15. or not abs(case.lateral_m) <= .25
                    or not .42 <= case.apex <= (.65 if args.mode == "oracle" else .50)
                    or (case.crossing_speed is not None and not 0. <= case.crossing_speed <= 2.7)
                    or not 0. <= case.crossing_start_s <= .5
                    or not .25 <= case.approach_height <= .42 or not 0. <= case.jump_clock_lead_s <= .34
                    or (args.mode != "oracle" and (case.approach_height != contract["standing_height_m"]
                                                   or case.jump_clock_lead_s != 0.))):
                p.error(f"Unsupported approach: {case}")
        simulate(args, cases, app)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        app.close(skip_cleanup=True)


if __name__ == "__main__":
    main()
