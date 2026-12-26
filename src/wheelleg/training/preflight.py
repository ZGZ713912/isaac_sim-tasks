"""Zero-PPO native sampling and physical consistency checks."""

import time

from wheelleg.config import check_constraint_gap


def preflight(args, env, wrapped, cfg, receipt, gap_limit):
    import torch

    peak_gap = 0.0
    peak_power_excess = peak_controllable = peak_penalty = 0.0
    minimum_spring = float("inf")
    maximum_spring = 0.0
    terminated = 0
    plant_calls_before = env.port_physics_calls
    control_calls_before = env.port_control_calls
    transmission = env.leg_transmission
    ascent = getattr(env, "step_up_observer", None)
    passive_frames = released = supported_releases = 0
    passive_effort_peak = 0.0
    # Report synchronized native sampling wall time separately from setup.
    if str(env.device).startswith("cuda"):
        torch.cuda.synchronize(env.device)
    sample_started = time.perf_counter()
    from contextlib import nullcontext

    if args.profile_sampling:
        from wheelleg.sim.gpu_pipeline import sampling_profiler

        profiler = sampling_profiler(env, args.output)
    else:
        profiler = nullcontext()
    with profiler:
        for step in range(args.steps):
            actions = torch.empty(args.num_envs, 6, device=env.device).uniform_(-0.2, 0.2)
            if args.wheel_power_stress:
                actions[:, 4:] = 2.0 if step % 10 < 5 else -2.0
                actions[::2, 5].neg_()
            ascent_lanes = ascent.lanes() if ascent is not None else None
            observations, reward, done, extras = wrapped.step(actions)
            parts = (
                env.robot.data.joint_pos,
                env.robot.data.joint_vel,
                env.robot.data.root_state_w,
                env.motor_effort,
                env.spring_force,
                env.applied_physical_effort,
            )
            if transmission is not None:
                parts += (transmission.position, transmission.velocity)
            state = torch.cat(parts, -1)
            if not torch.isfinite(state).all() or not torch.isfinite(reward).all():
                raise ValueError(f"Nonfinite native state/reward at policy step {step}")
            if not all(torch.isfinite(v).all() for v in observations.values()):
                raise ValueError("Nonfinite source observations")
            if env._obs_raw_policy_has_nonfinite.any() or env._obs_raw_critic_has_nonfinite.any():
                raise ValueError("Source observation sanitization hid a nonfinite raw input")
            if env.wheel_power is not None:
                power = env.wheel_power
                if power.samples != cfg.decimation // env.feedback_substeps:
                    raise ValueError("Missed wheel power control tick")
                penalty = env._last_reward_terms["wheel_power_excess"]
                peak_penalty = max(peak_penalty, float(-penalty.amin()))
                peak_power_excess = max(peak_power_excess, float(power.peak_excess))
                peak_controllable = max(peak_controllable, float(power.peak_controllable))
                if power.strength == 1.0 and peak_controllable > 1.0e-3:
                    raise ValueError("Exceeded shared wheel power budget")
            peak_gap = max(peak_gap, float(env.port_constraint_gap_peak))
            minimum_spring = min(minimum_spring, float(env.spring_force.min()))
            maximum_spring = max(maximum_spring, float(env.spring_force.max()))
            terminated += int(done.sum())
            if ascent is not None:
                passive = ~extras["policy_learning_mask"]
                passive_frames += int(passive.sum())
                passive_effort_peak = max(
                    passive_effort_peak,
                    float(env.motor_effort.masked_fill(~passive[:, None], 0.0).abs().amax()),
                )
                released += int(ascent.events["practice_handoff"].sum())
                supported_releases += int(ascent.events["practice_supported_handoff"].sum())
                if (env.reset_terminated & ascent_lanes).any():
                    raise ValueError("Step-up preflight had an immediate numerical reset")
            if (
                env.motor_effort[:, (0, 1, 3, 4)].abs().max() > 40.00001
                or env.motor_effort[:, (2, 5)].abs().max() > 4.50001
            ):
                raise ValueError("Electrical torque exceeded its delivered cap")
            if args.profile_sampling:
                profiler.step()
    if str(env.device).startswith("cuda"):
        torch.cuda.synchronize(env.device)
    sample_elapsed = time.perf_counter() - sample_started
    if args.wheel_power_stress and not peak_penalty > 0.0:
        raise ValueError("Wheel power stress did not exercise the excess penalty")
    if env.wheel_power is not None:
        receipt["wheel_power"] = dict(
            hard_fraction=env.wheel_power.strength,
            peak_excess_w=peak_power_excess,
            peak_controllable_excess_w=peak_controllable,
            peak_paid_penalty_per_step=peak_penalty,
            last_interval={k: float(v) for k, v in env.wheel_power.logs().items()},
        )
    receipt.update(
        status="preflight_complete",
        native_steps=args.steps,
        preflight_sample_wall_s=sample_elapsed,
        preflight_policy_steps_per_s=args.steps * args.num_envs / sample_elapsed,
        physical_steps=args.steps * cfg.decimation,
        max_constraint_gap_m=peak_gap,
        spring_force_range_N=[minimum_spring, maximum_spring],
        resets=terminated,
        all_state_reward_observation_finite=True,
    )
    if ascent is not None:
        if ascent.ground_sequence is not None:
            receipt["step_up_ground_wheel_friction"] = env.verify_ground_recovery_friction()
        receipt["step_up_passive_prelude"] = dict(
            policy_frames=passive_frames,
            passive_motor_effort_peak_nm=passive_effort_peak,
            handoff_count=released,
            supported_handoffs=supported_releases,
            exercises={
                name: int((env.task_schedule.step_up_practice == kind).sum())
                for kind, name in enumerate(("full_or_nonplatform", "deck_knee", "deck_hip", "floor"))
            },
        )
        if passive_effort_peak != 0.0:
            raise ValueError("Step-up passive prelude delivered active motor effort")
    receipt["peak_diagnostic"] = env.port_peak_diagnostic
    plant_calls = env.port_physics_calls - plant_calls_before
    control_calls = env.port_control_calls - control_calls_before
    receipt.update(measured_plant_calls=plant_calls, measured_controller_calls=control_calls)
    if env.feedback_substeps == 1:
        receipt["measured_controller_and_spring_calls"] = plant_calls
    if plant_calls != args.steps * cfg.decimation or control_calls * env.feedback_substeps != plant_calls:
        raise ValueError("Native plant or feedback controller missed its scheduled sample")
    check_constraint_gap(peak_gap, gap_limit, "Preflight")
    for key in ("oscillation", "body_ringing", "roll_damping", "wheel_stillness", "cornering"):
        observer = getattr(env, key, None)
        if observer is not None:
            receipt[f"{key}_metrics"] = {tag: float(value) for tag, value in observer.take_metrics().items()}
