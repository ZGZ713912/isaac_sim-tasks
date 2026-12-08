#!/usr/bin/env python3
"""V100 ToF locomotion. Preflight, fresh PPO, or read-only Isaac Sim evaluation."""
import argparse
from copy import deepcopy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
CONTRACT = ROOT/"contracts/wheelbipe_tof_locomotion_v100.json"


def run(args, spec):
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner
    from torch.utils.tensorboard import SummaryWriter
    from agent_tasks.direct.wheelbipe.agents.rsl_rl_ppo_cfg import WheelbipeV14FlatPPORunnerCfg
    from wheeled_algo.training_control import learn
    from wheeled_tasks.wheelbipe_port.config import WheelbipePortFlatCfg
    from wheeled_tasks.wheelbipe_port.rsl_compat import WheelbipeRsl233Env
    from wheeled_tasks.wheelbipe_port.terrain_perception import ACTOR_DIM, CRITIC_DIM, Surface, TerrainActor
    from wheeled_tasks.wheelbipe_port.terrain_perception_env import TerrainPerceptionEnv
    from wheeled_tasks.wheelbipe_port.training_profile import apply_simulation_clock, configure_profile, solver_settings

    kinds = args.terrain or tuple(spec["terrain"])
    rng = random.Random(args.seed)
    surfaces = [Surface(kind, rng.uniform(*spec["terrain"][kind]))
                for kind in (kinds[i % len(kinds)] for i in range(args.num_envs))]
    cfg = WheelbipePortFlatCfg()
    cfg.scene.num_envs, cfg.scene.env_spacing, cfg.seed = args.num_envs, 22., args.seed
    cfg.sim.device = args.device
    cfg.episode_length_s = spec["course"]["episode_seconds"]
    configure_profile(cfg, spec["plant_profile"])
    solver = solver_settings(cfg.port_mixed_spec)
    cfg.robot_cfg.spawn.articulation_props.solver_position_iteration_count = solver["position_iterations"]
    cfg.robot_cfg.spawn.articulation_props.solver_velocity_iteration_count = solver["velocity_iterations"]
    cfg.robot_cfg.actuators["legs_act"].armature = .015795
    apply_simulation_clock(cfg, args.physics_hz)
    cfg.observation_space = ACTOR_DIM
    cfg.commands.special_modes = {}
    cfg.use_leg_random_start = cfg.use_predefined_leg_random_start = False
    cfg.port_randomization_profile = args.randomization
    cfg.port_randomization_strength = float(args.randomization != "nominal")
    cfg.port_tof_dropout = args.sensor_dropout
    cfg.training_progress_steps_per_iteration = spec["ppo"]["steps_per_env"]
    cfg.rewards = spec["continuous_weights"] | spec["event_weights"]
    if args.gui:
        cfg.viewer.eye = (1.8, -2.8, 1.6)
        cfg.viewer.lookat = (-.65, 0., .15)
    args.output.mkdir(parents=True, exist_ok=False)
    env = TerrainPerceptionEnv(cfg, surfaces, args.iterations or 1, unlock_all=args.mode != "train",
                               record_episodes=args.mode == "evaluate",
                               render_mode="human" if args.gui else None)
    runner = writer = viewer = None
    try:
        obs, _ = env.reset()
        expected = {"policy": (args.num_envs, ACTOR_DIM), "critic": (args.num_envs, CRITIC_DIM)}
        for key, shape in expected.items():
            if obs[key].shape != shape or not obs[key].isfinite().all():
                raise ValueError(f"Invalid {key} observation: expected {shape}, got {obs[key].shape}")
        hashes = dict(course_sha256=hashlib.sha256(CONTRACT.read_bytes()).hexdigest(), tof_sha256=env.tof.sha256)
        receipt = dict(contract=hashes, mode=args.mode, ppo_updates=0, observation_shapes=expected,
                       arguments=vars(args), surfaces=[vars(s) for s in surfaces])
        receipt_file = args.output/"receipt.json"
        receipt_file.write_text(json.dumps(dict(receipt, status="running"), indent=2, default=str)+"\n")
        if args.mode == "train":
            agent = WheelbipeV14FlatPPORunnerCfg().to_dict()
            ppo = spec["ppo"]
            agent.update(num_steps_per_env=ppo["steps_per_env"], save_interval=args.save_interval,
                         empirical_normalization=False, logger="tensorboard")
            agent["policy"] = dict(class_name="ActorCritic", actor_hidden_dims=[256, 128],
                critic_hidden_dims=[256, 128], init_noise_std=ppo["initial_std"], noise_std_type="log")
            agent["algorithm"].update(num_learning_epochs=ppo["epochs"], num_mini_batches=ppo["mini_batches"])
            runner = OnPolicyRunner(WheelbipeRsl233Env(RslRlVecEnvWrapper(env)), deepcopy(agent),
                                    log_dir=str(args.output), device=args.device)
            if runner.is_distributed:
                raise ValueError("V100 requires a single-process learner")
            # RSL 2.3.3 resolves policy names inside the runner module. Replace only this
            # runner's untrained actor before building the optimizer and starting rollout.
            runner.alg.policy.actor = TerrainActor().to(args.device)
            runner.alg.optimizer = torch.optim.Adam(runner.alg.policy.parameters(), lr=runner.alg.learning_rate)
            original_save = runner.save
            original_log = runner.log

            def save(path, infos=None):
                original_save(path, {**(infos or {}), **hashes})

            def log(values):
                # The 2.3.3 logger only visits keys present on the first step.
                infos = [dict(item) for item in values["ep_infos"]]
                for item in infos:
                    for tag in [key for key in item if key.startswith("V100/")]:
                        del item[tag]
                original_log({**values, "ep_infos": infos})
                by_tag = {}
                for item in values["ep_infos"]:
                    for tag, value in item.items():
                        if tag.startswith("V100/"):
                            by_tag.setdefault(tag, []).append(torch.as_tensor(value, device=args.device))
                for tag, samples in by_tag.items():
                    runner.writer.add_scalar(tag, torch.stack(samples).mean(), values["it"]+1)

            runner.save = save
            runner.log = log
            runner.git_status_repos = [str(ROOT)]
            runner.logger_type = agent["logger"]
            (args.output/"agent.json").write_text(json.dumps(agent, indent=2)+"\n")
            save(str(args.output/"model_initial.pt"))
            learn(runner, num_learning_iterations=args.iterations, name="V100-ToF-locomotion")
            receipt["ppo_updates"] = runner.current_learning_iteration+1
        else:
            actor = TerrainActor().to(args.device).eval()
            if args.checkpoint:
                weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
                if any(weights.get("infos", {}).get(k) != v for k, v in hashes.items()):
                    raise ValueError("Checkpoint ToF and locomotion contracts must match")
                actor.load_state_dict({k.removeprefix("actor."): v for k, v in weights["model_state_dict"].items()
                                       if k.startswith("actor.")})
            writer = SummaryWriter(str(args.output))
            if args.gui:
                from wheeled_tasks.wheelbipe_port.auto_jump_view import JumpViewer
                viewer = JumpViewer(env, args.output, locomotion=True)
            first_age = None
            peak_zones = torch.zeros(args.num_envs, dtype=torch.long, device=args.device)
            completed = torch.zeros_like(peak_zones)
            with torch.inference_mode():
                for tick in range(args.steps):
                    action = actor(obs["policy"])
                    obs, reward, terminated, truncated, extras = env.step(action if args.checkpoint else torch.zeros_like(action))
                    completed += terminated | truncated
                    if not (obs["policy"].isfinite().all() and obs["critic"].isfinite().all() and reward.isfinite().all()):
                        raise ValueError(f"Nonfinite native output at policy tick {tick}")
                    for tag, value in extras.get("log", {}).items():
                        if tag.startswith("V100/"):
                            writer.add_scalar(tag, value, tick+1)
                    age = env.sensor.age(env.common_step_counter)
                    if first_age is None and age.isfinite().any():
                        first_age = float(age[age.isfinite()][0])
                    peak_zones = torch.maximum(peak_zones, env.sensor.transport.history[:, 0].isfinite().sum((1, 2)))
                    if viewer is not None:
                        viewer.update(tick)
            receipt.update(steps=args.steps, first_received_frame_age_s=first_age,
                           received_frames=env.sensor.transport.total_received.cpu().tolist(),
                           peak_valid_zones=peak_zones.cpu().tolist(), completed_episodes=completed.cpu().tolist())
            if env.episodes is not None:
                (args.output/"episodes.json").write_text(json.dumps(env.episodes, indent=2, allow_nan=False)+"\n")
            if viewer is not None:
                viewer.save()
            if args.mode == "preflight" and args.steps >= 25 and args.sensor_dropout == 0.:
                if first_age is None or abs(first_age-env.tof.delay_s) > 1e-5 or not peak_zones.all():
                    raise RuntimeError("Preflight expected delayed finite returns in all terrain lanes")
        receipt_file.write_text(json.dumps(dict(receipt, status="complete"), indent=2, default=str)+"\n")
        print(json.dumps(receipt, default=str), flush=True)
    finally:
        if viewer is not None:
            viewer.close()
        if runner is not None and runner.writer is not None:
            runner.writer.close()
        if writer is not None:
            writer.close()
        env.close()


def main():
    spec = json.loads(CONTRACT.read_text())
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("preflight", "train", "evaluate"), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--num-envs", type=int, required=True)
    p.add_argument("--physics-hz", type=int, choices=(spec["physics_hz"],), required=True)
    p.add_argument("--policy-hz", type=int, choices=(spec["policy_hz"],), required=True)
    p.add_argument("--terrain", choices=tuple(spec["terrain"]), nargs="+")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--iterations", type=int)
    p.add_argument("--save-interval", type=int, default=250)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--sensor-dropout", type=float, default=spec["sensor_dropout"])
    p.add_argument("--randomization", choices=("nominal", "requested"), default="nominal")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--gui", action="store_true")
    p.add_argument("--python", help=argparse.SUPPRESS)
    args = p.parse_args()
    if (args.output.exists() or args.num_envs < len(args.terrain or spec["terrain"]) or args.steps < 1
            or args.save_interval < 1 or not 0. <= args.sensor_dropout <= 1.
            or (args.mode == "train" and (args.iterations is None or args.iterations <= 0))
            or (args.mode == "evaluate") != (args.checkpoint is not None)
            or (args.gui and (args.num_envs != 1 or args.mode == "train"))):
        p.error("Use a new output, at least one lane per selected terrain, a fresh training budget, and a checkpoint only for evaluation")
    if (importlib.metadata.version("rsl-rl-lib") != "2.3.3"
            or not importlib.metadata.version("isaacsim").startswith("5.1.")):
        p.error("V100 requires Isaac Sim 5.1 and rsl-rl-lib 2.3.3")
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
        os._exit(1)  # Kit's immediate shutdown otherwise exits with code 0.
    app.close(skip_cleanup=True)


if __name__ == "__main__":
    main()
