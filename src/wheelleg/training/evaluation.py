"""Read-only cold command checks using an existing RSL-RL policy."""

from .receipts import sha


def evaluate(args, runner, env, wrapped, receipt):
    import torch

    runner.load(str(args.checkpoint), load_optimizer=False)
    actor = runner.get_inference_policy(device=args.device)
    # Cold command cases use the same source observation/reward path.
    cases = [
        ("stand_low", 0.0, 0.0, 0.23),
        ("stand_mid", 0.0, 0.0, 0.305),
        ("stand_high", 0.0, 0.0, 0.42),
        ("forward", 0.5, 0.0, 0.305),
        ("reverse", -0.5, 0.0, 0.305),
        ("spin_positive", 0.0, 100.0 * 2.0 * torch.pi / 60.0, 0.305),
        ("spin_negative", 0.0, -100.0 * 2.0 * torch.pi / 60.0, 0.305),
    ]
    rows = []
    for name, vx, wz, height in cases:
        env.eval_command = (vx, wz, height)
        with torch.inference_mode():
            wrapped.reset()
            observations = wrapped.get_observations()
        velocities, angular, heights, gaps = [], [], [], []
        reset_count = 0
        for step in range(args.steps):
            with torch.inference_mode():
                actor_input = observations["policy"]
                observations, reward, done, extras = wrapped.step(actor(actor_input))
            reset_count += int(done.sum())
            velocities.append(env.robot.data.root_lin_vel_b[:, 0].clone())
            angular.append(env.robot.data.root_ang_vel_b[:, 2].clone())
            heights.append(env.robot.data.root_pos_w[:, 2].clone())
            gaps.append(env.constraint_gaps().max())
        rows.append(
            dict(
                case=name,
                command=[vx, wz, height],
                duration_s=args.steps * env.step_dt,
                envs=args.num_envs,
                resets=reset_count,
                actual_vx_mean_m_s=float(torch.stack(velocities).mean()),
                actual_yaw_mean_rad_s=float(torch.stack(angular).mean()),
                actual_height_mean_m=float(torch.stack(heights).mean()),
                max_gap_m=float(torch.stack(gaps).max()),
            )
        )
    receipt.update(
        status="evaluation_complete",
        checkpoint_sha256=sha(args.checkpoint),
        cases=rows,
        acceptance="diagnostic cold command cases; complete acceptance suite remains separate",
    )
