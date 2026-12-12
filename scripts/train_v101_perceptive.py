#!/usr/bin/env python3
"""V101 unified perceptive locomotion: preflight, fresh PPO (trainctl), or read-only evaluation."""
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
CONTRACT = ROOT / "contracts/wheelbipe_perceptive_v101.json"


def _build_tof_config(args):
    from wheeled_tasks.wheelbipe_port.perceptive_tof import PerceptiveToFConfig, realism_preset

    base = PerceptiveToFConfig()
    cfg = realism_preset(args.sensor_stage, base) if args.sensor_stage != "contract" else base
    data = {f.name: getattr(cfg, f.name) for f in PerceptiveToFConfig.__dataclass_fields__.values()}
    if args.tof_pitch is not None:
        data["pitch_down_deg"] = args.tof_pitch
    if args.tof_rate_hz is not None:
        data["rate_hz"] = args.tof_rate_hz
    if args.tof_delay_s is not None:
        data["delay_s"] = args.tof_delay_s
    if args.tof_history_frames is not None:
        data["history_frames"] = args.tof_history_frames
    if args.sensor_dropout is not None:
        data["dropout"] = args.sensor_dropout
    if args.tof_position is not None:
        data["position_m"] = tuple(args.tof_position)
    return PerceptiveToFConfig(**data)


def run(args, spec):
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner
    from torch.utils.tensorboard import SummaryWriter
    from agent_tasks.direct.wheelbipe.agents.rsl_rl_ppo_cfg import WheelbipeV14FlatPPORunnerCfg
    from wheeled_algo.training_control import learn
    from wheeled_tasks.wheelbipe_port.config import WheelbipePortFlatCfg
    from wheeled_tasks.wheelbipe_port.elevation_map import ElevationMapConfig
    from wheeled_tasks.wheelbipe_port.perceptive_curriculum import TERRAIN_KINDS
    from wheeled_tasks.wheelbipe_port.perceptive_env import PerceptiveTerrainEnv
    from wheeled_tasks.wheelbipe_port.perceptive_networks import (
        PerceptiveActorCritic, PerceptiveObsLayout, build_perceptive_ppo,
    )
    from wheeled_tasks.wheelbipe_port.rsl_compat import WheelbipeRsl233Env
    from wheeled_tasks.wheelbipe_port.training_profile import apply_simulation_clock, configure_profile, solver_settings

    tof_cfg = _build_tof_config(args)
    map_cfg = ElevationMapConfig.from_contract(spec)
    layout = PerceptiveObsLayout(
        arch=args.arch,
        proprio_frame_dim=int(spec["proprio_frame_dim"]),
        proprio_frames=args.proprio_frames,
        map_cfg=map_cfg,
        tof_rows=tof_cfg.rows,
        tof_cols=tof_cfg.columns,
        tof_history_frames=tof_cfg.history_frames,
        num_terrains=len(TERRAIN_KINDS),
    )
    active_kinds = tuple(args.terrain or TERRAIN_KINDS)

    cfg = WheelbipePortFlatCfg()
    cfg.scene.num_envs, cfg.scene.env_spacing, cfg.seed = args.num_envs, 4.0, args.seed
    cfg.sim.device = args.device
    cfg.episode_length_s = float(spec["course"]["episode_seconds"])
    configure_profile(cfg, spec["plant_profile"])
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
    cfg.rewards = spec["continuous_weights"] | spec["event_weights"]
    if args.gui:
        cfg.viewer.eye = (1.8, -2.8, 1.6)
        cfg.viewer.lookat = (-0.65, 0.0, 0.15)

    args.output.mkdir(parents=True, exist_ok=False)
    env = PerceptiveTerrainEnv(
        cfg, spec, tof_cfg, layout, active_kinds,
        fixed_level=args.fixed_level,
        blind=args.blind,
        map_dropout_prob=args.map_dropout if args.mode == "train" else 0.0,
        map_shift_cells=args.map_shift if args.mode == "train" else 0,
        record_episodes=(args.mode == "evaluate"),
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
            tof_sha256=tof_cfg.sha256,
            arch=args.arch,
            actor_dim=layout.actor_dim,
            critic_dim=layout.critic_dim,
        )
        receipt = dict(
            contract=hashes, mode=args.mode, ppo_updates=0, observation_shapes=expected,
            arguments=vars(args), tof=vars(tof_cfg), active_kinds=list(active_kinds),
        )
        receipt_file = args.output / "receipt.json"
        receipt_file.write_text(json.dumps(dict(receipt, status="running"), indent=2, default=str) + "\n")

        ppo_spec = dict(spec["ppo"])
        if args.no_aux:
            ppo_spec["aux_loss_coef"] = 0.0
        policy = PerceptiveActorCritic(
            layout,
            num_actions=6,
            init_noise_std=float(ppo_spec["initial_std"]),
            min_std=float(ppo_spec["min_std"]),
            max_std=float(ppo_spec["max_std"]),
            normalize_proprio=not args.no_proprio_norm,
            use_aux_head=not args.no_aux,
            use_gate=not args.no_gate,
        ).to(args.device)

        if args.mode == "train":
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
            rsl_env = WheelbipeRsl233Env(RslRlVecEnvWrapper(env))
            runner = OnPolicyRunner(rsl_env, deepcopy(agent), log_dir=str(args.output), device=args.device)
            if runner.is_distributed:
                raise ValueError("V101 requires a single-process learner (trainctl contract)")

            # Swap in V101 PerceptiveActorCritic + PerceptivePPO before rollout storage initialization.
            alg = build_perceptive_ppo(policy, ppo_spec, args.device, args.iterations)
            alg.init_storage(
                "rl", args.num_envs, int(ppo_spec["steps_per_env"]),
                [layout.actor_dim], [layout.critic_dim], [6],
            )
            runner.alg = alg

            original_save = runner.save
            original_log = runner.log

            def save(path, infos=None):
                original_save(path, {**(infos or {}), **hashes})

            def log(values):
                infos = [dict(item) for item in values["ep_infos"]]
                for item in infos:
                    for tag in [k for k in item if k.startswith("V101/")]:
                        del item[tag]
                original_log({**values, "ep_infos": infos})
                by_tag: dict[str, list[torch.Tensor]] = {}
                for item in values["ep_infos"]:
                    for tag, val in item.items():
                        if tag.startswith("V101/"):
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
            learn(runner, num_learning_iterations=args.iterations, name=f"V101-{args.arch}")
            receipt["ppo_updates"] = runner.current_learning_iteration + 1
        else:
            policy.eval()
            if args.checkpoint:
                weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
                info = weights.get("infos", {})
                if info.get("arch") != args.arch or info.get("actor_dim") != layout.actor_dim:
                    raise ValueError("Checkpoint architecture/layout does not match evaluation flags")
                policy.load_state_dict(weights["model_state_dict"])
            writer = SummaryWriter(str(args.output))
            completed = torch.zeros(args.num_envs, dtype=torch.long, device=args.device)
            with torch.inference_mode():
                for tick in range(args.steps):
                    action = policy.act_inference(obs["policy"]) if args.checkpoint else torch.zeros((args.num_envs, 6), device=args.device)
                    obs, reward, terminated, truncated, extras = env.step(action)
                    dones = terminated | truncated
                    policy.reset(dones)
                    completed += dones.long()
                    if not (obs["policy"].isfinite().all() and obs["critic"].isfinite().all() and reward.isfinite().all()):
                        raise ValueError(f"Nonfinite output at policy tick {tick}")
                    for tag, val in extras.get("log", {}).items():
                        if tag.startswith("V101/"):
                            writer.add_scalar(tag, val, tick + 1)
            receipt.update(
                steps=args.steps,
                received_frames=env.transport.total_received.cpu().tolist(),
                completed_episodes=completed.cpu().tolist(),
                map_known_fraction=float((env.elevation_map.confidence > 0.05).float().mean().item()),
                explosion_resets=env.safety_guard.total_explosions,
            )
            if env.episodes is not None:
                (args.output / "episodes.json").write_text(json.dumps(env.episodes, indent=2, allow_nan=False) + "\n")
            if args.mode == "preflight" and args.steps >= 10:
                if env.transport.total_received.min().item() < 1:
                    raise RuntimeError("Preflight expected at least one delivered ToF frame per env")
        receipt_file.write_text(json.dumps(dict(receipt, status="complete"), indent=2, default=str) + "\n")
        print(json.dumps(receipt, default=str), flush=True)
    finally:
        if runner is not None and runner.writer is not None:
            runner.writer.close()
        if writer is not None:
            writer.close()
        env.close()


def main():
    from wheeled_tasks.wheelbipe_port.perceptive_networks import ARCH_NAMES

    spec = json.loads(CONTRACT.read_text())
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("preflight", "train", "evaluate"), required=True)
    p.add_argument("--arch", choices=ARCH_NAMES, default="dual_gru")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--num-envs", type=int, required=True)
    p.add_argument("--physics-hz", type=int, choices=(spec["physics_hz"],), required=True)
    p.add_argument("--policy-hz", type=int, choices=(spec["policy_hz"],), required=True)
    p.add_argument("--terrain", choices=("flat", "flat_jump", "slope_up", "slope_down", "step_down", "step_up"), nargs="+")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--iterations", type=int)
    p.add_argument("--save-interval", type=int, default=250)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--sensor-stage", choices=("contract", "ideal", "rate15", "noisy", "full", "fast4x4", "delayed300ms"), default="contract")
    p.add_argument("--tof-pitch", type=float, default=None, help="Pitch downward in deg (negative tilts upward)")
    p.add_argument("--tof-position", type=float, nargs=3, default=None, help="Optical center (x y z) in base_link m")
    p.add_argument("--tof-rate-hz", type=float, default=None)
    p.add_argument("--tof-delay-s", type=float, default=None)
    p.add_argument("--tof-history-frames", type=int, default=None)
    p.add_argument("--proprio-frames", type=int, default=int(spec["proprio_history_frames"]))
    p.add_argument("--sensor-dropout", type=float, default=None)
    p.add_argument("--fixed-level", type=int, default=None)
    p.add_argument("--blind", action="store_true", help="Zero exteroception channel (ablation test)")
    p.add_argument("--no-aux", action="store_true")
    p.add_argument("--no-gate", action="store_true")
    p.add_argument("--no-proprio-norm", action="store_true")
    p.add_argument("--map-dropout", type=float, default=0.05)
    p.add_argument("--map-shift", type=int, default=1)
    p.add_argument("--randomization", choices=("nominal", "requested"), default="nominal")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--gui", action="store_true")
    p.add_argument("--python", help=argparse.SUPPRESS)
    args = p.parse_args()

    if (
        args.output.exists()
        or args.num_envs < len(args.terrain or spec["terrain"])
        or args.steps < 1
        or args.save_interval < 1
        or (args.mode == "train" and (args.iterations is None or args.iterations <= 0))
        or (args.mode == "evaluate") != (args.checkpoint is not None)
        or (args.gui and (args.num_envs != 1 or args.mode == "train"))
    ):
        p.error("Use a new output dir, >=1 env per terrain, fresh training budget, and checkpoint only for evaluate")
    if (
        importlib.metadata.version("rsl-rl-lib") != "2.3.3"
        or not importlib.metadata.version("isaacsim").startswith("5.1.")
    ):
        p.error("V101 requires Isaac Sim 5.1 and rsl-rl-lib 2.3.3")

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
