"""RSL-RL adapter, learning progress and managed checkpoint boundaries."""

import json
import time

from wheelleg.config import check_constraint_gap
from wheelleg.paths import ROOT

from .receipts import save, sha


def agent_config(args, cfg):
    from agent_tasks.direct.wheelbipe.agents.rsl_rl_ppo_cfg import (
        WheelbipeV14FlatPPORunnerCfg,
        WheelbipeV14RoughPPORunnerCfg,
    )

    agent = (WheelbipeV14FlatPPORunnerCfg if args.task == "flat" else WheelbipeV14RoughPPORunnerCfg)()
    agent.seed, agent.device = args.seed, args.device
    agent.save_interval, agent.max_iterations = args.save_interval, args.iterations
    for key, value in cfg.port_ppo_overrides.items():
        setattr(agent.policy, key, value)
    agent_cfg = agent.to_dict()
    policy, algorithm = agent_cfg["policy"], agent_cfg["algorithm"]
    workload = dict(
        num_steps_per_env=agent_cfg["num_steps_per_env"],
        num_learning_epochs=algorithm["num_learning_epochs"],
        num_mini_batches=algorithm["num_mini_batches"],
        actor_hidden_dims=policy["actor_hidden_dims"],
        critic_hidden_dims=policy["critic_hidden_dims"],
    )
    if workload != cfg.port_mixed_spec["ppo_workload"] or agent_cfg["empirical_normalization"]:
        raise ValueError("The rigid profiles require the frozen PPO workload and unnormalized observations")
    for key in ("actor_obs_normalization", "critic_obs_normalization", "state_dependent_std"):
        if policy.pop(key, None) is True:
            raise ValueError(f"The rigid profiles do not use {key}")
    agent_cfg.pop("obs_groups", None)
    return agent_cfg


def train(args, runner, env, cfg, managed, receipt, path, started, gap_limit):
    import torch

    profile = cfg.port_mixed_spec
    env.port_sequence_metrics_in_runner = True
    recovery_mask = None
    if getattr(env, "step_up_observer", None) is not None:
        from wheelleg.rl.recovery_rollout import attach_recovery_rollout_mask

        recovery_mask = attach_recovery_rollout_mask(runner.alg, num_envs=env.num_envs, wheelbipe=True)
    task_advantage_metrics = {}
    if "advantage_normalization" in profile:
        from wheelleg.rl.advantage import attach_task_advantage_normalization

        task_advantage_metrics = attach_task_advantage_normalization(
            runner.alg, env.task_schedule.role, env.task_schedule.tasks, profile["advantage_normalization"]
        )
    roll_gain_metrics = {}
    if "roll_gain_regularization" in profile or "pitch_wheel_gain_regularization" in profile:
        from wheelleg.rewards.roll_gain_reg import attach_roll_gain_regularization

        roll_gain_metrics = attach_roll_gain_regularization(
            runner.alg,
            env.task_schedule.role,
            env.task_schedule.tasks,
            profile.get("roll_gain_regularization"),
            pitch_wheel_settings=profile.get("pitch_wheel_gain_regularization"),
        )
    jump_exploration_metrics = {}
    if "jump_exploration" in profile:
        from wheelleg.rl.jump_exploration import attach_jump_exploration

        jump_exploration_metrics = attach_jump_exploration(runner.alg, env, profile["jump_exploration"])
    if runner.alg.optimizer.state and args.resume is None:
        raise ValueError("A fresh experiment must start with empty Adam")
    # 2.3.3 creates the writer in learn(); the initial save needs the logger identity first.
    runner.logger_type = runner.cfg.get("logger", "tensorboard").lower()
    # Frozen runs already have a deployment manifest. A venv can live in a different checkout.
    runner.git_status_repos = [str(ROOT)] if (ROOT / ".git").exists() else []
    advantage_streak = {task: 0 for task in getattr(getattr(env, "task_schedule", None), "tasks", ())}
    if managed is not None:
        managed.attach(runner, env, args.resume)
    start_completed = managed.completed if managed is not None else 0
    receipt["started_from_completed_updates"] = start_completed
    receipt["cold_resume"] = args.resume is not None
    receipt["initial_optimizer_state_count"] = len(runner.alg.optimizer.state)
    receipt["initial_learning_rate"] = runner.alg.learning_rate
    receipt["physical_episode_restored"] = False
    initial = {k: v.detach().cpu().clone() for k, v in runner.alg.policy.state_dict().items()}
    runner.save(str(args.output / "model_initial.pt"))
    receipt["initial_checkpoint_sha256"] = sha(args.output / "model_initial.pt")
    original_log = runner.log
    max_iteration_time = 0.0

    def log_progress(values, *log_args, **log_kwargs):
        nonlocal max_iteration_time
        original_log(values, *log_args, **log_kwargs)
        for metrics in (task_advantage_metrics, roll_gain_metrics, jump_exploration_metrics):
            for tag, value in metrics.items():
                runner.writer.add_scalar(tag, value, values["it"])
        if getattr(getattr(env, "task_schedule", None), "mastery", None) is not None:
            for tag, value in env.task_schedule.mastery.metrics().items():
                runner.writer.add_scalar(tag, value, values["it"])
        if getattr(env, "task_schedule", None) is not None:
            from wheelleg.curriculum.mixed import rollout_metrics

            storage = runner.alg.storage
            rollout = rollout_metrics(
                env.task_schedule.role,
                storage.advantages,
                storage.rewards,
                storage.returns,
                env.task_schedule.tasks,
                learning=recovery_mask.learning if recovery_mask is not None else None,
            )
            for tag, value in rollout.items():
                runner.writer.add_scalar(tag, value, values["it"])
            if env.terrain_objectives is not None:
                rms = torch.stack(
                    [rollout["MixedRollout/" + task + "/advantage_rms"] for task in env.task_schedule.tasks]
                )
                median = rms.median().clamp_min(1e-8)
                for task, value in zip(env.task_schedule.tasks, rms):
                    ratio = float(value / median)
                    advantage_streak[task] = advantage_streak[task] + 1 if ratio > 3.0 else 0
                    runner.writer.add_scalar(
                        "Retention/" + task + "/advantage_ratio_to_median", ratio, values["it"]
                    )
                    runner.writer.add_scalar(
                        "Retention/" + task + "/advantage_warning",
                        int(advantage_streak[task] >= 500),
                        values["it"],
                    )
                    if advantage_streak[task] == 500:
                        print(
                            "RETENTION WARNING "
                            + json.dumps(dict(task=task, advantage_ratio=ratio, consecutive_updates=500)),
                            flush=True,
                        )
            if env.jump_observer.sequence is not None:
                for tag, value in env.jump_observer.sequence.metrics().items():
                    runner.writer.add_scalar(tag, value, values["it"])
            for key in ("oscillation", "body_ringing", "roll_damping", "wheel_stillness", "cornering"):
                observer = getattr(env, key, None)
                if observer is not None:
                    for tag, value in observer.take_metrics().items():
                        runner.writer.add_scalar(tag, value, values["it"])
            if env.terrain_objectives is not None:
                for tag, value in env.terrain_objectives.metrics().items():
                    runner.writer.add_scalar(tag, value, values["it"])
        # Keep timing in the same event stream as the original RSL
        # collection/learning metrics; setup/checkpoint IO is separate.
        iteration_time = values["collection_time"] + values["learn_time"]
        max_iteration_time = max(max_iteration_time, iteration_time)
        runner.writer.add_scalar("Perf/iteration_time_s", iteration_time, values["it"])
        if recovery_mask is not None:
            runner.writer.add_scalar(
                "StepUp/passive_excluded_rollout_samples",
                recovery_mask.metrics["script_or_blend_transitions"],
                values["it"],
            )
        runner.writer.add_scalar("Perf/physics_steps_per_update", 24 * cfg.decimation, values["it"])
        runner.writer.add_scalar(
            "Perf/feedback_steps_per_update", 24 * cfg.decimation // env.feedback_substeps, values["it"]
        )
        runner.writer.add_scalar(
            "Port/constraint_gap_hard_limit_enabled", int(gap_limit is not None), values["it"]
        )
        if gap_limit is not None:
            runner.writer.add_scalar("Port/constraint_gap_limit_m", gap_limit, values["it"])
        completed = int(values["it"]) + 1
        peak = float(env.port_constraint_gap_peak)
        receipt.update(
            status="training",
            completed_updates=completed,
            elapsed_s=time.monotonic() - started,
            max_constraint_gap_m=peak,
            physical_steps=env.port_physics_calls,
            joint_speed_running_peak_mixed_units=float(env.port_joint_speed_peak),
            rotary_joint_speed_running_peak_rad_s=float(env.port_rotary_speed_peak),
            spring_slider_speed_running_peak_m_s=float(env.port_slider_speed_peak),
            body_angular_speed_running_peak_rad_s=float(env.port_body_angular_speed_peak),
            peak_diagnostic=getattr(env, "port_peak_diagnostic", None),
            last_collection_time_s=values["collection_time"],
            last_learning_time_s=values["learn_time"],
            last_iteration_time_s=iteration_time,
            max_iteration_time_s=max_iteration_time,
        )
        if completed == start_completed + 1:
            updated = runner.alg.policy.state_dict()
            receipt["first_update_changed_policy_tensors"] = [
                k for k, v in initial.items() if not torch.equal(v, updated[k].detach().cpu())
            ]
            receipt["first_update_optimizer_state_count"] = len(runner.alg.optimizer.state)
        if completed == 1 or completed % 10 == 0:
            save(path, receipt)
        if not all(torch.isfinite(torch.as_tensor(v)).all() for v in values["loss_dict"].values()):
            raise ValueError("Nonfinite PPO losses")
        check_constraint_gap(peak, gap_limit, "PPO")
        if managed is not None:
            if args.iteration_time_limit_s is not None and iteration_time >= args.iteration_time_limit_s:
                receipt["iteration_time_limit_violation"] = dict(
                    update=completed, seconds=iteration_time, limit_s=args.iteration_time_limit_s
                )
                managed.stop.reason = "ppo_iteration_time_limit"
            managed.after_update(completed)
            retention_interval = (
                getattr(cfg, "port_mixed_spec", {}).get("retention", {}).get("every_updates", 0)
            )
            retention_due = retention_interval and completed % retention_interval == 0
            if (completed % args.save_interval == 0 or retention_due) and completed < args.iterations:
                receipt["latest_review_checkpoint"] = str(managed.review_checkpoint())
                save(path, receipt)
            active, paused = managed.control.elapsed()
            runner.writer.add_scalar(
                "TrainControl/pause_count", managed.control.state["pause_count"], completed
            )
            runner.writer.add_scalar("TrainControl/active_seconds", active, completed)
            runner.writer.add_scalar("TrainControl/paused_seconds", paused, completed)

    runner.log = log_progress
    original_save = runner.save

    def save_progress(filename, infos=None):
        original_save(filename, infos)
        receipt.update(
            status="training",
            completed_updates=runner.current_learning_iteration + 1,
            latest_checkpoint=str(filename),
            elapsed_s=time.monotonic() - started,
        )
        save(path, receipt)

    runner.save = save_progress
    if managed is None:
        env.set_training_progress(iteration=0)
    fresh = args.resume is None
    # The timed high-stance and forward inputs must start at episode zero.
    random_episode_age = fresh and getattr(env, "step_up_observer", None) is None
    receipt["initial_episode_age_randomized"] = random_episode_age
    runner.learn(
        num_learning_iterations=args.iterations - start_completed, init_at_random_ep_len=random_episode_age
    )
    final = runner.alg.policy.state_dict()
    changed = [k for k, v in initial.items() if not torch.equal(v, final[k].detach().cpu())]
    finite = all(torch.isfinite(v).all() for v in final.values())
    if (
        not finite
        or not any(k.startswith("actor.") for k in changed)
        or not any(k.startswith("critic.") for k in changed)
    ):
        raise ValueError("Fresh PPO did not produce finite actor and critic updates")
    last = args.output / f"model_{runner.current_learning_iteration}.pt"
    receipt.update(
        status="training_complete",
        completed_updates=args.iterations,
        latest_checkpoint=str(last),
        checkpoint_sha256=sha(last),
        fresh_initial_optimizer_state_count=0 if args.resume is None else None,
        final_optimizer_state_count=len(runner.alg.optimizer.state),
        changed_policy_tensors=changed,
        policy_tensors_finite=bool(finite),
        max_constraint_gap_m=float(env.port_constraint_gap_peak),
        physical_steps=env.port_physics_calls,
    )
