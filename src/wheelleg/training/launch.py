"""Coordinate a single simulation process. Keep native imports after AppLauncher."""

import json
import os
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from wheelleg.config import CONSTRAINT_DIAGNOSTIC_SCOPE, check_constraint_gap

from .arguments import parse_args
from .evaluation import evaluate
from .native import environment_config, inspect_environment
from .ppo import agent_config, train
from .preflight import preflight
from .receipts import record_runtime, save


def main(argv=None):
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    args, profile, solver, gap_limit = parse_args(argv)
    if args.sampling_backend == "gpu-compiled":
        # Bound cold-compile workers on shared training hosts; explicit user setting wins.
        os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")
    managed = None
    endpoint_phase = None
    if args.managed_control_dir is not None:
        from wheelleg.trainctl.managed_training import ManagedStop, ManagedWorker

        managed = ManagedWorker(args.managed_control_dir, args.output, args.resume)
    args.output.mkdir(parents=True, exist_ok=False)
    receipt = dict(
        status="preparing",
        started_at=datetime.now(timezone.utc).isoformat(),
        arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        hardware_io=False,
        behavior_qualified=False,
        completed_updates=0,
        constraint_gap_limit_m=gap_limit,
        automatic_behavior_stop_enabled=False,
        behavior_review_exit_updates=[],
        constraint_gap_hard_limit_enabled=gap_limit is not None,
        diagnostic_sampling_scope=CONSTRAINT_DIAGNOSTIC_SCOPE,
    )
    receipt["physics_solver"] = solver
    path = args.output / "receipt.json"
    save(path, receipt)
    app = None
    wrapped = None
    runner = None
    started = time.monotonic()
    try:
        record_runtime(args, receipt)
        from isaaclab.app import AppLauncher

        launcher = AppLauncher(dict(headless=args.headless, device=args.device, enable_cameras=False))
        app = launcher.app
        import torch

        torch.set_num_threads(4)
        from isaaclab.utils.io import dump_yaml
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from rsl_rl.runners import OnPolicyRunner

        from wheelleg.rl.rsl_compat import WheelbipeRsl233Env

        cfg = environment_config(args, profile, managed.completed if managed else 0)
        from wheelleg.tasks.direct.locomotion.mixed_env import WheelbipeMixedEnv

        env = WheelbipeMixedEnv(cfg)
        from wheelleg.sim.gpu_pipeline import install as install_gpu_pipeline

        receipt["sampling_pipeline"] = install_gpu_pipeline(env, args.sampling_backend)
        wrapped = RslRlVecEnvWrapper(env)
        native = inspect_environment(args, cfg, env, wrapped)
        receipt.update(status="native_started", native=native)
        save(path, receipt)
        agent_cfg = agent_config(args, cfg)
        dump_yaml(str(args.output / "params/env.yaml"), cfg)
        dump_yaml(str(args.output / "params/agent.yaml"), agent_cfg)
        if getattr(cfg, "port_mixed_spec", None) is not None:
            save(args.output / "params/course.json", cfg.port_mixed_spec)
            receipt["effective_course_sha256"] = cfg.port_profile_sha256
        if args.mode == "preflight":
            preflight(args, env, wrapped, cfg, receipt, gap_limit)
        else:
            log_dir = None if args.mode == "evaluate" else str(args.output)
            runner = OnPolicyRunner(
                WheelbipeRsl233Env(wrapped), agent_cfg, log_dir=log_dir, device=args.device
            )
            if args.mode == "evaluate":
                evaluate(args, runner, env, wrapped, receipt)
            else:
                train(args, runner, env, cfg, managed, receipt, path, started, gap_limit)
                if managed is not None:
                    endpoint_phase = "completed"
        receipt["elapsed_s"] = time.monotonic() - started
        receipt["max_constraint_gap_m"] = float(env.port_constraint_gap_peak)
        check_constraint_gap(receipt["max_constraint_gap_m"], gap_limit, args.mode)
        receipt["reset_initial_penetration_peak_m"] = float(env.reset_penetration_peak)
        receipt["peak_diagnostic"] = getattr(env, "port_peak_diagnostic", None)
        receipt["joint_speed_running_peak_mixed_units"] = float(env.port_joint_speed_peak)
        receipt["rotary_joint_speed_running_peak_rad_s"] = float(env.port_rotary_speed_peak)
        receipt["spring_slider_speed_running_peak_m_s"] = float(env.port_slider_speed_peak)
        receipt["body_angular_speed_running_peak_rad_s"] = float(env.port_body_angular_speed_peak)
        save(path, receipt)
        print(json.dumps({k: v for k, v in receipt.items() if k not in ("native", "arguments")}, indent=2))
    except BaseException as exc:
        if managed is not None and isinstance(exc, ManagedStop):
            endpoint_phase = "stopped"
            receipt.update(
                status="training_stopped",
                completed_updates=managed.completed,
                elapsed_s=time.monotonic() - started,
                cold_resume_available_after_parent_exit=True,
                physical_episode_restored=False,
            )
            save(path, receipt)
        else:
            if managed is not None:
                managed.control.fail(exc)
            receipt.update(
                status="failed",
                error=repr(exc),
                traceback=traceback.format_exc(),
                elapsed_s=time.monotonic() - started,
            )
            if wrapped is not None:
                receipt["peak_diagnostic"] = getattr(env, "port_peak_diagnostic", None)
                receipt["reset_initial_penetration_peak_m"] = float(env.reset_penetration_peak)
                receipt["joint_speed_running_peak_mixed_units"] = float(env.port_joint_speed_peak)
                receipt["body_angular_speed_running_peak_rad_s"] = float(env.port_body_angular_speed_peak)
            save(path, receipt)
            raise
    finally:
        if runner is not None and runner.writer is not None:
            runner.writer.flush()
            runner.writer.close()
        if managed is not None:
            if endpoint_phase is not None:
                checkpoint = managed.commit_endpoint(endpoint_phase)
                receipt["durable_checkpoint"] = str(checkpoint)
                save(path, receipt)
            managed.close()
        if wrapped is not None:
            wrapped.close()
        if app is not None:
            # The documented immediate headless shutdown avoids importing the
            # graphics-only Replicator path on WSL after all checkpoints,
            # receipts and event writers have already been flushed.
            app.close(skip_cleanup=args.headless)
