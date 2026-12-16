"""PPO-side high-frequency roll-rate (omega_x), roll-gravity (gy), and L/R parity regularization.

Attaches directly to a native RSL-RL 2.3.3 ``PPO`` instance without subclassing
``PPO`` (preserving ``type(algorithm) is PPO`` compatibility with
``attach_task_advantage_normalization`` and ``durable_checkpoint``).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def validate_roll_gain_regularization(cfg, valid_tasks=None):
    if not isinstance(cfg, dict):
        raise ValueError("roll_gain_regularization must be a dict")
    for key in ("freq_hz_range", "amplitude_rad_s_range"):
        pair = cfg.get(key)
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in pair)):
            raise ValueError(f"Invalid roll_gain_regularization.{key}")
    f_lo, f_hi = float(cfg["freq_hz_range"][0]), float(cfg["freq_hz_range"][1])
    policy_hz = float(cfg.get("policy_hz", 50.0))
    if not math.isfinite(policy_hz) or policy_hz <= 0. or not 0. < f_lo < f_hi < 0.5 * policy_hz:
        raise ValueError("roll_gain_regularization.freq_hz_range must lie strictly within (0, Nyquist)")
    a_lo, a_hi = float(cfg["amplitude_rad_s_range"][0]), float(cfg["amplitude_rad_s_range"][1])
    if not 0. < a_lo <= a_hi:
        raise ValueError("Invalid roll_gain_regularization.amplitude_rad_s_range")
    for key in ("target_leg_gain", "target_wheel_gain", "weight"):
        val = float(cfg[key])
        if not math.isfinite(val) or val <= 0.:
            raise ValueError(f"Invalid roll_gain_regularization.{key}")
    for key, default in (
        ("wheel_loss_scale", 0.5),
        ("lr_parity_loss_scale", 0.0),
        ("gy_loss_scale", 0.0),
        ("static_asym_loss_scale", 0.0),
    ):
        val = float(cfg.get(key, default))
        if not math.isfinite(val) or val < 0.:
            raise ValueError(f"Invalid roll_gain_regularization.{key}")
    if "target_lr_diff_gain" in cfg:
        val = float(cfg["target_lr_diff_gain"])
        if not math.isfinite(val) or val < 0.:
            raise ValueError("Invalid roll_gain_regularization.target_lr_diff_gain")
    if "gy_amplitude_range" in cfg:
        pair = cfg["gy_amplitude_range"]
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in pair)
                or not 0. < float(pair[0]) <= float(pair[1])):
            raise ValueError("Invalid roll_gain_regularization.gy_amplitude_range")
    if "target_gy_leg_gain" in cfg:
        val = float(cfg["target_gy_leg_gain"])
        if not math.isfinite(val) or val <= 0.:
            raise ValueError("Invalid roll_gain_regularization.target_gy_leg_gain")
    if "target_static_lr_asym" in cfg:
        val = float(cfg["target_static_lr_asym"])
        if not math.isfinite(val) or val < 0.:
            raise ValueError("Invalid roll_gain_regularization.target_static_lr_asym")
    batch_size = cfg.get("batch_size")
    if type(batch_size) is not int or batch_size < 16:
        raise ValueError("roll_gain_regularization.batch_size must be an integer >= 16")
    max_tilt = float(cfg.get("max_tilt_deg", 20.0))
    if not math.isfinite(max_tilt) or not 0. < max_tilt <= 60.:
        raise ValueError("roll_gain_regularization.max_tilt_deg must lie within (0, 60]")
    ordinary = cfg.get("ordinary_tasks")
    if (not isinstance(ordinary, (list, tuple)) or not ordinary
            or any(not isinstance(t, str) for t in ordinary)):
        raise ValueError("roll_gain_regularization.ordinary_tasks must be a non-empty list of task names")
    if valid_tasks is not None and not set(ordinary).issubset(set(valid_tasks)):
        raise ValueError("roll_gain_regularization.ordinary_tasks contains unknown task names")
    return cfg


def _build_mirror_maps(history_frames: int, frame_dim: int, device: torch.device):
    """Build XZ-plane (Y -> -Y) mirror permutation and sign vectors for newest-first 35D frames.

    Right-side CAD joint axes (RH, RK, RW) point along -Y while left-side axes point along +Y,
    so mirroring swaps L/R pairs and negates joint coordinates, velocities, and raw actions.
    """
    if frame_dim != 35:
        raise ValueError(f"Static mirror symmetry requires 35D policy frames, got {frame_dim}")
    perm = list(range(frame_dim))
    sign = [1.0] * frame_dim
    for idx in (1, 2, 4, 6, 8):  # vy, wz_cmd, gyro_x, gyro_z, gravity_y
        sign[idx] = -1.0
    for off in (10, 16, 22):  # q, dq, prev_action in [LH, RH, LK, RK, LW, RW] order
        for pair in (0, 2, 4):
            a, b = off + pair, off + pair + 1
            perm[a], perm[b] = b, a
            sign[a] = sign[b] = -1.0
    full_perm = [k * frame_dim + p for k in range(history_frames) for p in perm]
    full_sign = sign * history_frames
    obs_perm = torch.tensor(full_perm, device=device, dtype=torch.long)
    obs_sign = torch.tensor(full_sign, device=device, dtype=torch.float32)
    act_perm = torch.tensor([1, 0, 3, 2, 5, 4], device=device, dtype=torch.long)
    act_sign = torch.tensor([-1.0] * 6, device=device, dtype=torch.float32)
    return obs_perm, obs_sign, act_perm, act_sign


def attach_roll_gain_regularization(algorithm, roles, tasks, settings):
    """Add actor-only roll gain and L/R parity hinges inside ``PPO.update()``.

    On eligible upright ordinary-mode transitions (``obs[..., ordinary_mode_index] > 0.5``
    and tilt ``<= max_tilt_deg``), runs one batched actor forward pass per minibatch step:
    1. **Per-axis quadrature ``omega_x`` gain hinge** (``[f_lo, f_hi] Hz``): adds cosine
       and sine perturbations across the newest-first 5-frame ``gyro_x`` slots and penalizes
       each axis's ``(|H_j(f)|^2 - target^2)_+`` so one aggressive leg cannot hide behind
       the 4-leg RMS.
    2. **High-frequency L/R amplitude & phase parity** (``lr_parity_loss_scale``): since
       left/right CAD axes are mirrored (``+Y`` vs ``-Y``), pure roll requires
       ``dLH == +dRH`` and ``dLK == +dRK``. Penalizes ``(|H_L - H_R|^2 - target^2)_+``
       strictly on AC deltas, eliminating L/R gain skew, phase skew, and common-mode
       leakage without restricting static DC trim for genuine L/R gas-spring/friction diffs.
    3. **Quasi-static roll-gravity ``gy`` gain hinge** (``gy_loss_scale``): caps
       per-axis leg sensitivity to constant ``gravity_y`` perturbations (preventing a
       policy from bypassing the ``omega_x`` cap via excessive ``gy`` feedback).
    4. **Deadbanded static mirror equivariance** (``static_asym_loss_scale``): penalizes
       ``(|mu(obs) - mirror(mu(mirror(obs)))| - target_static_lr_asym)_+^2`` on the 4 legs,
       leaving the deadband completely free for genuine 2026-12-14 plant asymmetry.
    """
    from rsl_rl.algorithms import PPO

    validate_roll_gain_regularization(settings, valid_tasks=tasks)
    if type(algorithm) is not PPO:
        raise TypeError("Roll gain regularization requires native RSL-RL PPO")
    if (algorithm.is_multi_gpu or algorithm.policy.is_recurrent
            or "update" in vars(algorithm)):
        raise ValueError("Roll gain regularization requires a single-GPU feed-forward PPO without an existing update hook")
    storage = algorithm.storage
    frame_dim = int(settings.get("frame_dim", 35))
    history_frames = int(settings.get("history_frames", 5))
    expected_dim = frame_dim * history_frames
    if storage.observations.shape[-1] != expected_dim:
        raise ValueError(f"Expected actor observation dim {expected_dim}, got {storage.observations.shape[-1]}")
    if roles.shape != (storage.num_envs,) or roles.dtype != torch.long or roles.device != storage.observations.device:
        raise ValueError("roles must match PPO storage num_envs and device")

    ordinary_ids = [i for i, name in enumerate(tasks) if name in settings["ordinary_tasks"]]
    device = storage.observations.device
    ordinary_env_mask = torch.zeros(storage.num_envs, dtype=torch.bool, device=device)
    for idx in ordinary_ids:
        ordinary_env_mask |= roles == idx

    policy_hz = float(settings.get("policy_hz", 50.0))
    gyro_x_scale = float(settings.get("gyro_x_scale", 0.5))
    gyro_x_index = int(settings.get("gyro_x_index", 4))
    gravity_y_index = int(settings.get("gravity_y_index", 8))
    gravity_z_index = int(settings.get("gravity_z_index", 9))
    ordinary_mode_index = int(settings.get("ordinary_mode_index", 28))
    cos_tilt = math.cos(math.radians(float(settings.get("max_tilt_deg", 20.0))))

    f_lo, f_hi = float(settings["freq_hz_range"][0]), float(settings["freq_hz_range"][1])
    a_lo, a_hi = float(settings["amplitude_rad_s_range"][0]), float(settings["amplitude_rad_s_range"][1])
    target_leg_sq = float(settings["target_leg_gain"]) ** 2
    target_wheel_sq = float(settings["target_wheel_gain"]) ** 2
    weight = float(settings["weight"])
    wheel_scale = float(settings.get("wheel_loss_scale", 0.5))

    lr_parity_scale = float(settings.get("lr_parity_loss_scale", 0.0))
    target_lr_diff_sq = float(settings.get("target_lr_diff_gain", 0.0)) ** 2

    gy_scale = float(settings.get("gy_loss_scale", 0.0))
    gy_range = settings.get("gy_amplitude_range", (0.02, 0.08))
    gy_lo, gy_hi = float(gy_range[0]), float(gy_range[1])
    target_gy_sq = float(settings.get("target_gy_leg_gain", 1.0)) ** 2

    static_asym_scale = float(settings.get("static_asym_loss_scale", 0.0))
    target_static_asym = float(settings.get("target_static_lr_asym", 0.08))
    batch_size = int(settings["batch_size"])

    frame_times = -torch.arange(history_frames, device=device, dtype=torch.float32) / policy_hz
    gyro_slots = torch.arange(history_frames, device=device, dtype=torch.long) * frame_dim + gyro_x_index
    gy_slots = torch.arange(history_frames, device=device, dtype=torch.long) * frame_dim + gravity_y_index
    if static_asym_scale > 0.0:
        obs_perm, obs_sign, act_perm, act_sign = _build_mirror_maps(history_frames, frame_dim, device)
    else:
        obs_perm = obs_sign = act_perm = act_sign = None

    actor_params = list(algorithm.policy.actor.parameters())
    native_update = algorithm.update
    metrics = {}

    def regularized_update():
        obs = storage.observations
        steps = int(storage.step) if int(storage.step) > 0 else obs.shape[0]
        obs_slice = obs[:steps]
        eligible_mask = (
            ordinary_env_mask[None, :]
            & (obs_slice[..., ordinary_mode_index] > 0.5)
            & (obs_slice[..., gravity_z_index] < -cos_tilt)
            & torch.isfinite(obs_slice).all(dim=-1)
        )
        eligible = obs_slice[eligible_mask].detach().clone()
        eligible_count = int(eligible.shape[0])

        leg_sq_sum = 0.0
        leg_max_sum = 0.0
        wheel_sq_sum = 0.0
        lr_diff_sq_sum = 0.0
        gy_sq_sum = 0.0
        static_asym_sq_sum = 0.0
        loss_sum = 0.0
        calls = 0

        optimizer = algorithm.optimizer
        native_step = optimizer.step

        def step_with_roll_gain(*args, **kwargs):
            nonlocal leg_sq_sum, leg_max_sum, wheel_sq_sum, lr_diff_sq_sum
            nonlocal gy_sq_sum, static_asym_sq_sum, loss_sum, calls
            if eligible_count > 0:
                m = min(batch_size, eligible_count)
                idx = torch.randint(0, eligible_count, (m,), device=device)
                obs_b = eligible.index_select(0, idx)
                freq = torch.empty((m, 1), device=device, dtype=obs_b.dtype).uniform_(f_lo, f_hi)
                phase = torch.empty((m, 1), device=device, dtype=obs_b.dtype).uniform_(0.0, 2.0 * math.pi)
                amp = torch.empty((m, 1), device=device, dtype=obs_b.dtype).uniform_(a_lo, a_hi)
                theta = phase + (2.0 * math.pi) * freq * frame_times.to(obs_b.dtype)[None, :]
                scaled_amp = gyro_x_scale * amp
                obs_c = obs_b.clone()
                obs_s = obs_b.clone()
                obs_c.index_add_(1, gyro_slots, scaled_amp * torch.cos(theta))
                obs_s.index_add_(1, gyro_slots, scaled_amp * torch.sin(theta))

                chunks = [obs_b, obs_c, obs_s]
                gy_signed = None
                if gy_scale > 0.0:
                    gy_mag = torch.empty((m, 1), device=device, dtype=obs_b.dtype).uniform_(gy_lo, gy_hi)
                    gy_sgn = torch.where(
                        torch.rand((m, 1), device=device) < 0.5,
                        -torch.ones_like(gy_mag), torch.ones_like(gy_mag),
                    )
                    gy_signed = gy_mag * gy_sgn
                    obs_gy = obs_b.clone()
                    obs_gy.index_add_(1, gy_slots, gy_signed.expand(m, history_frames))
                    chunks.append(obs_gy)
                if static_asym_scale > 0.0:
                    obs_m = obs_b.index_select(1, obs_perm) * obs_sign.to(obs_b.dtype)[None, :]
                    chunks.append(obs_m)

                outputs = algorithm.policy.actor(torch.cat(chunks, dim=0)).chunk(len(chunks), dim=0)
                mu, mu_c, mu_s = outputs[0], outputs[1], outputs[2]
                cursor = 3

                dc = mu_c - mu
                ds = mu_s - mu
                inv_amp_sq = 1.0 / amp.square()  # (m, 1)
                gain_leg_axis_sq = (dc[:, :4].square() + ds[:, :4].square()) * inv_amp_sq
                gain_wheel_axis_sq = (dc[:, 4:6].square() + ds[:, 4:6].square()) * inv_amp_sq
                excess_leg = (gain_leg_axis_sq - target_leg_sq).clamp_min(0.0).mean()
                excess_wheel = (gain_wheel_axis_sq - target_wheel_sq).clamp_min(0.0).mean()
                total_term = excess_leg + wheel_scale * excess_wheel

                # L/R AC parity: |H_LH - H_RH|^2 and |H_LK - H_RK|^2 (mirrored axes -> pure roll is L == +R).
                leak_hip_sq = (dc[:, 0] - dc[:, 1]).square() + (ds[:, 0] - ds[:, 1]).square()
                leak_knee_sq = (dc[:, 2] - dc[:, 3]).square() + (ds[:, 2] - ds[:, 3]).square()
                lr_diff_sq = torch.stack((leak_hip_sq, leak_knee_sq), dim=-1) * inv_amp_sq
                if lr_parity_scale > 0.0:
                    total_term = total_term + lr_parity_scale * (lr_diff_sq - target_lr_diff_sq).clamp_min(0.0).mean()

                if gy_scale > 0.0:
                    mu_gy = outputs[cursor]
                    cursor += 1
                    gy_axis_sq = (mu_gy[:, :4] - mu[:, :4]).square() / gy_signed.square()
                    total_term = total_term + gy_scale * (gy_axis_sq - target_gy_sq).clamp_min(0.0).mean()
                    gy_sq_sum += float(gy_axis_sq.detach().mean().item())

                if static_asym_scale > 0.0:
                    mu_m = outputs[cursor]
                    mu_m_ref = mu_m.index_select(1, act_perm) * act_sign.to(mu.dtype)[None, :]
                    asym_diff = (mu[:, :4] - mu_m_ref[:, :4]).abs()
                    excess_static = (asym_diff - target_static_asym).clamp_min(0.0).square().mean()
                    total_term = total_term + static_asym_scale * excess_static
                    static_asym_sq_sum += float(asym_diff.detach().square().mean().item())

                reg_loss = weight * total_term
                reg_val = float(reg_loss.detach().item())
                if reg_val > 0.0 and reg_loss.requires_grad:
                    reg_loss.backward()
                    nn.utils.clip_grad_norm_(actor_params, algorithm.max_grad_norm)

                leg_sq_sum += float(gain_leg_axis_sq.detach().mean().item())
                leg_max_sum += float(gain_leg_axis_sq.detach().mean(dim=0).amax().sqrt().item())
                wheel_sq_sum += float(gain_wheel_axis_sq.detach().mean().item())
                lr_diff_sq_sum += float(lr_diff_sq.detach().mean().item())
                loss_sum += reg_val
                calls += 1
            return native_step(*args, **kwargs)

        optimizer.step = step_with_roll_gain
        try:
            result = native_update()
        finally:
            optimizer.step = native_step

        denom = float(max(calls, 1))
        metrics["RollGainReg/eligible_samples"] = float(eligible_count)
        metrics["RollGainReg/leg_gain_rms"] = math.sqrt(max(leg_sq_sum / denom, 0.0))
        metrics["RollGainReg/leg_gain_max_axis"] = leg_max_sum / denom
        metrics["RollGainReg/wheel_gain_rms"] = math.sqrt(max(wheel_sq_sum / denom, 0.0))
        metrics["RollGainReg/lr_diff_gain_rms"] = math.sqrt(max(lr_diff_sq_sum / denom, 0.0))
        if gy_scale > 0.0:
            metrics["RollGainReg/gy_leg_gain_rms"] = math.sqrt(max(gy_sq_sum / denom, 0.0))
        if static_asym_scale > 0.0:
            metrics["RollGainReg/static_lr_asym_rms"] = math.sqrt(max(static_asym_sq_sum / denom, 0.0))
        metrics["RollGainReg/loss"] = loss_sum / denom
        return result

    algorithm.update = regularized_update
    return metrics
