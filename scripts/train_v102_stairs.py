#!/usr/bin/env python3
"""V102 depth-camera (640x480 @ 30 Hz -> 64x48) stair locomotion on V31 identified/delayed model."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import traceback


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
CONTRACT = ROOT / "contracts/wheelbipe_stair_v102.json"


def _build_depth_config(args):
    from wheeled_tasks.wheelbipe_port.perceptive_depth import PerceptiveDepthConfig, depth_realism_preset

    base = PerceptiveDepthConfig()
    cfg = depth_realism_preset(args.sensor_stage, base)
    data = {f.name: getattr(cfg, f.name) for f in PerceptiveDepthConfig.__dataclass_fields__.values()}
    if args.cam_pitch is not None:
        data["pitch_down_deg"] = args.cam_pitch
    if args.cam_rate_hz is not None:
        data["rate_hz"] = args.cam_rate_hz
    if args.cam_delay_s is not None:
        data["delay_s"] = args.cam_delay_s
    if args.cam_position is not None:
        data["position_m"] = tuple(args.cam_position)
    if args.cam_size is not None:
        data["rows"], data["columns"] = args.cam_size
    return PerceptiveDepthConfig(**data)


def run(args, spec):
    import torch
    from torch.utils.tensorboard import SummaryWriter
    from wheeled_tasks.wheelbipe_port.config import WheelbipePortFlatCfg
    from wheeled_tasks.wheelbipe_port.depth_stair_net import DepthStairObsLayout, StairDepthActorCritic
    from wheeled_tasks.wheelbipe_port.perceptive_networks import build_perceptive_ppo
    from wheeled_tasks.wheelbipe_port.stair_env import StairPerceptiveEnv
    from wheeled_tasks.wheelbipe_port.stair_terrain import V102_TERRAIN_KINDS
    from wheeled_tasks.wheelbipe_port.training_profile import apply_simulation_clock, configure_profile, solver_settings

    depth_cfg = _build_depth_config(args)
    arch = "depth_stair_cnn_gru"
    if args.memory_geometry:
        from dataclasses import replace
        from wheeled_tasks.wheelbipe_port.model import BUNDLE, digest
        from wheeled_tasks.wheelbipe_port.terrain_memory import MemoryActor, MemoryLayout
        from wheeled_tasks.wheelbipe_port.terrain_memory_env import MemoryEnv
        if args.cam_size or args.cam_pitch is not None or args.cam_position is not None:
            raise ValueError("Geometry mask requires nominal 64x48 calibration")
        memory = json.loads((ROOT / "contracts/wheelbipe_terrain_memory.json").read_text())
        geom = json.loads((args.memory_geometry / "geometry.json").read_text())
        usd = args.memory_geometry.resolve() / "robot.usda"
        if digest(usd) != geom["usd_sha256"] or digest(BUNDLE / "robot.usda") != geom["v31_sha256"]:
            raise ValueError("Unexpected collision asset or plant")
        if len(geom["bodies"]) != 19 or geom["hulls"] <= 78 or memory["profile"] != spec["plant_profile"]:
            raise ValueError("Expected detailed V3.2 geometry and V31 mechanics")
        spec.update(memory=memory, geometry=geom, terrain_width_m=memory["width_m"])
        spec["course"]["no_permit_step_fraction"] = 0.
        for kind in ("step_up", "step_down"):
            spec["terrain"][kind] = memory["step_m"]
        spec["stairs"]["step_height_m"] = memory["step_m"]
        depth_cfg = replace(depth_cfg, near_m=memory["depth_range_m"][0], far_m=memory["depth_range_m"][1],
                            horizontal_fov_deg=memory["horizontal_fov_deg"], vertical_fov_deg=memory["vertical_fov_deg"])
        args.proprio_frames = memory["policy_frames"]
        DepthStairObsLayout, StairDepthActorCritic, StairPerceptiveEnv = MemoryLayout, MemoryActor, MemoryEnv
        arch = "wheel_track_memory_v1"
        if args.balance_memory:
            from wheeled_tasks.wheelbipe_port.terrain_memory import BalancedMemoryActor
            spec["balance"] = json.loads((ROOT / "contracts/wheelbipe_memory_balance.json").read_text())
            for key in ("ppo", "reward_weights"):
                spec[key].update(spec["balance"][key])
            StairDepthActorCritic = BalancedMemoryActor
            arch = "wheel_track_balance_v2"
    dp = spec["depth_profile"]
    layout = DepthStairObsLayout(
        proprio_frame_dim=int(spec["proprio_frame_dim"]),
        proprio_frames=args.proprio_frames,
        depth_rows=depth_cfg.rows,
        depth_cols=depth_cfg.columns,
        aux_profile_points=int(dp["points"]),
        num_terrains=len(V102_TERRAIN_KINDS),
        height_scale_m=float(dp.get("height_scale_m", 0.5)),
    )
    active_kinds = tuple(args.terrain or V102_TERRAIN_KINDS)

    cfg = WheelbipePortFlatCfg()
    cfg.scene.num_envs, cfg.scene.env_spacing, cfg.seed = args.num_envs, 4.0, args.seed
    cfg.sim.device = args.device
    if args.num_envs >= 512:
        cfg.sim.physx.gpu_found_lost_aggregate_pairs_capacity = max(
            int(getattr(cfg.sim.physx, "gpu_found_lost_aggregate_pairs_capacity", 0)),
            2**28,
        )
    cfg.episode_length_s = float(spec["course"]["episode_seconds"])
    configure_profile(cfg, spec["plant_profile"])
    if args.memory_geometry:
        cfg.robot_cfg.spawn.usd_path = str(usd)
    solver = solver_settings(cfg.port_mixed_spec)
    cfg.robot_cfg.spawn.articulation_props.solver_position_iteration_count = solver["position_iterations"]
    cfg.robot_cfg.spawn.articulation_props.solver_velocity_iteration_count = solver["velocity_iterations"]
    cfg.robot_cfg.actuators["legs_act"].armature = 0.015795
    apply_simulation_clock(cfg, args.physics_hz)
    cfg.observation_space = layout.actor_dim
    cfg.commands.special_modes = {}
    cfg.use_leg_random_start = cfg.use_predefined_leg_random_start = False
    cfg.port_randomization_profile = args.randomization
    cfg.port_randomization_strength = float(args.randomization != "nominal")
    cfg.training_progress_steps_per_iteration = int(spec["ppo"]["steps_per_env"])
    cfg.rewards = dict(spec["reward_weights"])
    if args.gui:
        cfg.viewer.eye = (1.8, -2.8, 1.6)
        cfg.viewer.lookat = (0.4, 0.0, 0.35)

    args.output.mkdir(parents=True, exist_ok=False)
    env = StairPerceptiveEnv(
        cfg, spec, depth_cfg, layout, active_kinds,
        allow_leg_support=args.allow_leg_support,
        max_double_flight_s=args.max_double_flight_s,
        fixed_level=args.fixed_level,
        blind=args.blind,
        flatten_depth=args.flatten_depth,
        use_soft_scuff_curriculum=(args.mode == "train" and not args.no_scuff_curriculum),
        record_episodes=(args.mode == "evaluate"),
        train_balance=args.balance_memory and args.mode == "train",
        render_mode="human" if args.gui else None,
    )
    runner = writer = None
    try:
        obs, _ = env.reset()
        expected = {"policy": (args.num_envs, layout.actor_dim), "critic": (args.num_envs, layout.critic_dim)}
        for key, shape in expected.items():
            if obs[key].shape != shape or not obs[key].isfinite().all():
                raise ValueError(f"Invalid {key} observation: expected {shape}, got {obs[key].shape}")

        hashes = dict(
            course_sha256=hashlib.sha256(CONTRACT.read_bytes()).hexdigest(),
            depth_sha256=depth_cfg.sha256,
            plant_profile=spec["plant_profile"],
            arch=arch,
            actor_dim=layout.actor_dim,
            critic_dim=layout.critic_dim,
            allow_leg_support=bool(args.allow_leg_support),
        )
        if args.memory_geometry:
            hashes["geometry_sha256"] = geom["usd_sha256"]
            hashes["effective_sha256"] = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        receipt = dict(
            contract=hashes, mode=args.mode, ppo_updates=0, observation_shapes=expected,
            arguments=vars(args), depth_camera=vars(depth_cfg), active_kinds=list(active_kinds),
        )
        receipt_file = args.output / "receipt.json"
        receipt_file.write_text(json.dumps(dict(receipt, status="running"), indent=2, default=str) + "\n")

        ppo_spec = dict(spec["ppo"])
        if args.no_aux:
            ppo_spec["aux_loss_coef"] = 0.0
        policy = StairDepthActorCritic(
            layout,
            num_actions=6,
            init_noise_std=float(ppo_spec["initial_std"]),
            min_std=float(ppo_spec["min_std"]),
            max_std=float(ppo_spec["max_std"]),
            normalize_proprio=not args.no_proprio_norm,
            use_aux_head=not args.no_aux,
            use_gate=not args.no_gate,
            **({"feedback": spec["balance"]["feedback"]} if args.balance_memory else {}),
        ).to(args.device)

        if args.mode == "train":
            from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
            from rsl_rl.runners import OnPolicyRunner
            from agent_tasks.direct.wheelbipe.agents.rsl_rl_ppo_cfg import WheelbipeV14FlatPPORunnerCfg
            from wheeled_algo.training_control import learn
            from wheeled_tasks.wheelbipe_port.rsl_compat import WheelbipeRsl233Env

            agent = WheelbipeV14FlatPPORunnerCfg().to_dict()
            agent.update(
                num_steps_per_env=int(ppo_spec["steps_per_env"]),
                save_interval=args.save_interval,
                empirical_normalization=False,
                logger="tensorboard",
            )
            agent["policy"] = dict(
                class_name="ActorCritic", actor_hidden_dims=[256, 128], critic_hidden_dims=[256, 128],
                init_noise_std=float(ppo_spec["initial_std"]), noise_std_type="log",
            )
            agent["algorithm"].update(
                num_learning_epochs=int(ppo_spec["epochs"]),
                num_mini_batches=int(ppo_spec["mini_batches"]),
                learning_rate=float(ppo_spec["learning_rate"]),
            )
            rsl_ver = importlib.metadata.version("rsl-rl-lib")
            wrapped_env = RslRlVecEnvWrapper(env)
            if rsl_ver.startswith("2."):
                rsl_env = WheelbipeRsl233Env(wrapped_env)
            else:
                rsl_env = wrapped_env
                agent["obs_groups"] = {"policy": ["policy"], "critic": ["critic"]}
            runner = OnPolicyRunner(rsl_env, deepcopy(agent), log_dir=str(args.output), device=args.device)
            if runner.is_distributed:
                raise ValueError("V102 requires a single-process learner (trainctl contract)")

            alg = build_perceptive_ppo(policy, ppo_spec, args.device, args.iterations)
            if rsl_ver.startswith("2."):
                alg.init_storage(
                    "rl", args.num_envs, int(ppo_spec["steps_per_env"]),
                    [layout.actor_dim], [layout.critic_dim], [6],
                )
            else:
                alg.init_storage(
                    "rl", args.num_envs, int(ppo_spec["steps_per_env"]),
                    rsl_env.get_observations(), [6],
                )
            runner.alg = alg

            original_save = runner.save
            original_log = runner.log

            def save(path, infos=None):
                original_save(path, {**(infos or {}), **hashes})

            def log(values):
                infos = [dict(item) for item in values["ep_infos"]]
                for item in infos:
                    for tag in [k for k in item if k.startswith("V102/")]:
                        del item[tag]
                original_log({**values, "ep_infos": infos})
                by_tag: dict[str, list[torch.Tensor]] = {}
                for item in values["ep_infos"]:
                    for tag, val in item.items():
                        if tag.startswith("V102/"):
                            by_tag.setdefault(tag, []).append(torch.as_tensor(val, device=args.device, dtype=torch.float32))
                step = values["it"] + 1
                for tag, samples in by_tag.items():
                    runner.writer.add_scalar(tag, torch.stack(samples).mean(), step)
                for tag, val in getattr(runner.alg, "last_aux_metrics", {}).items():
                    runner.writer.add_scalar(tag, val, step)

            runner.save = save
            runner.log = log
            runner.git_status_repos = [str(ROOT)]
            runner.logger_type = agent["logger"]
            (args.output / "agent.json").write_text(json.dumps(agent, indent=2) + "\n")
            save(str(args.output / "model_initial.pt"))
            learn(runner, num_learning_iterations=args.iterations, name="V102-balance" if args.balance_memory else "V102-memory" if args.memory_geometry else "V102-depth-v31")
            receipt["ppo_updates"] = runner.current_learning_iteration + 1
        else:
            policy.eval()
            if args.checkpoint:
                weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
                info = weights.get("infos", {})
                if args.memory_geometry and info.get("effective_sha256") != hashes["effective_sha256"]:
                    raise ValueError("Memory checkpoint mismatch")
                if info.get("arch") != arch or info.get("actor_dim") != layout.actor_dim:
                    raise ValueError("Checkpoint architecture/layout does not match depth_stair_cnn_gru")
                policy.load_state_dict(weights["model_state_dict"])
            writer = SummaryWriter(str(args.output))
            completed = torch.zeros(args.num_envs, dtype=torch.long, device=args.device)
            with torch.inference_mode():
                for tick in range(args.steps):
                    action = policy.act_inference(obs["policy"]) if args.checkpoint or args.balance_memory else torch.zeros((args.num_envs, 6), device=args.device)
                    obs, reward, terminated, truncated, extras = env.step(action)
                    dones = terminated | truncated
                    policy.reset(dones)
                    completed += dones.long()
                    if not (obs["policy"].isfinite().all() and obs["critic"].isfinite().all() and reward.isfinite().all()):
                        raise ValueError(f"Nonfinite output at policy tick {tick}")
                    for tag, val in extras.get("log", {}).items():
                        if tag.startswith("V102/"):
                            writer.add_scalar(tag, val, tick + 1)
            receipt.update(
                steps=args.steps,
                received_frames=env.transport.total_received.cpu().tolist(),
                completed_episodes=completed.cpu().tolist(),
                depth_valid_fraction=float(torch.isfinite(env.transport.latest_depth).float().mean().item()),
                explosion_resets=env.safety_guard.total_explosions,
            )
            if env.episodes is not None:
                (args.output / "episodes.json").write_text(json.dumps(env.episodes, indent=2, allow_nan=False) + "\n")
            if args.mode == "preflight" and args.steps >= 10:
                if env.transport.total_received.min().item() < 1:
                    raise RuntimeError("Preflight expected at least one delivered depth frame per env")
        receipt_file.write_text(json.dumps(dict(receipt, status="complete"), indent=2, default=str) + "\n")
        print(json.dumps(receipt, default=str), flush=True)
    finally:
        if runner is not None and runner.writer is not None:
            runner.writer.close()
        if writer is not None:
            writer.close()
        env.close()


def main():
    from wheeled_tasks.wheelbipe_port.stair_terrain import V102_TERRAIN_KINDS

    spec = json.loads(CONTRACT.read_text())
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--memory-geometry", type=Path, help="Enable the V3.2 wheel-track memory pilot with a generated asset directory")
    p.add_argument("--balance-memory", action="store_true", help="Enable the v2 feedback and terrain decoder")
    p.add_argument("--mode", choices=("preflight", "train", "evaluate"), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--num-envs", type=int, required=True)
    p.add_argument("--physics-hz", type=int, choices=(spec["physics_hz"],), required=True)
    p.add_argument("--policy-hz", type=int, choices=(spec["policy_hz"],), required=True)
    p.add_argument("--terrain", choices=V102_TERRAIN_KINDS, nargs="+")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--iterations", type=int)
    p.add_argument("--save-interval", type=int, default=250)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--sensor-stage", choices=("ideal", "noisy", "full"), default="noisy")
    p.add_argument("--cam-pitch", type=float, default=None, help="Depth camera pitch downward in deg (default 20.0)")
    p.add_argument("--cam-position", type=float, nargs=3, default=None, help="Optical center (x y z) in base_link m")
    p.add_argument("--cam-rate-hz", type=float, default=None)
    p.add_argument("--cam-delay-s", type=float, default=None)
    p.add_argument("--cam-size", type=int, nargs=2, default=None, help="Downsampled depth H W for CNN (default 64 48)")
    p.add_argument("--proprio-frames", type=int, default=int(spec["proprio_history_frames"]))
    p.add_argument("--fixed-level", type=int, default=None)
    p.add_argument("--allow-leg-support", action="store_true")
    p.add_argument("--no-scuff-curriculum", action="store_true")
    p.add_argument("--max-double-flight-s", type=float, default=None)
    p.add_argument("--blind", action="store_true", help="Zero entire depth observation (ablation)")
    p.add_argument("--flatten-depth", action="store_true", help="Zero depth pixels while keeping frame age (ablation)")
    p.add_argument("--no-aux", action="store_true")
    p.add_argument("--no-gate", action="store_true")
    p.add_argument("--no-proprio-norm", action="store_true")
    p.add_argument("--randomization", choices=("nominal", "requested"), default="requested")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--gui", action="store_true")
    p.add_argument("--python", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.balance_memory and not args.memory_geometry:
        p.error("--balance-memory requires --memory-geometry")

    if (
        args.output.exists()
        or args.num_envs < len(args.terrain or V102_TERRAIN_KINDS)
        or args.steps < 1
        or args.save_interval < 1
        or (args.mode == "train" and (args.iterations is None or args.iterations <= 0))
        or (args.mode == "evaluate") != (args.checkpoint is not None)
        or (args.gui and (args.num_envs != 1 or args.mode == "train"))
    ):
        p.error("Use a new output dir, >=1 env per terrain, fresh training budget, and checkpoint only for evaluate")
    if not importlib.metadata.version("isaacsim").startswith("5.1."):
        p.error("V102 requires Isaac Sim 5.1")
    if args.mode == "train" and importlib.metadata.version("rsl-rl-lib") not in ("2.3.3", "3.0.1"):
        p.error("V102 training requires rsl-rl-lib 2.3.3 or 3.0.1")

    from wheeled_tasks.wheelbipe_port.model import expose_source
    expose_source()
    from isaaclab.app import AppLauncher
    app = AppLauncher(dict(headless=not args.gui, device=args.device, enable_cameras=False)).app
    try:
        run(args, spec)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        sys.stdout.flush()
        os._exit(1)
    app.close(skip_cleanup=True)


if __name__ == "__main__":
    main()
