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


def validate_pitch_wheel_gain_regularization(cfg, valid_tasks=None):
    if not isinstance(cfg, dict):
        raise ValueError("pitch_wheel_gain_regularization must be a dict")
    for key in (
        "freq_hz_range",
        "gyro_y_amplitude_rad_s_range",
        "prev_wheel_amplitude_range",
        "leg_vel_amplitude_rad_s_range",
    ):
        pair = cfg.get(key)
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                           and math.isfinite(v) for v in pair)):
            raise ValueError(f"Invalid pitch_wheel_gain_regularization.{key}")
    f_lo, f_hi = float(cfg["freq_hz_range"][0]), float(cfg["freq_hz_range"][1])
    policy_hz = float(cfg.get("policy_hz", 50.0))
    if not math.isfinite(policy_hz) or policy_hz <= 0. or not 0. < f_lo < f_hi < 0.5 * policy_hz:
        raise ValueError("pitch_wheel_gain_regularization.freq_hz_range must lie strictly within (0, Nyquist)")
    for key in ("gyro_y_amplitude_rad_s_range", "prev_wheel_amplitude_range", "leg_vel_amplitude_rad_s_range"):
        lo, hi = float(cfg[key][0]), float(cfg[key][1])
        if not 0. < lo <= hi:
            raise ValueError(f"Invalid pitch_wheel_gain_regularization.{key}")
    for key in (
        "target_wy_wheel_gain",
        "target_wy_leg_gain",
        "target_prev_wheel_gain",
        "target_hip_vel_wheel_gain",
        "target_knee_vel_wheel_gain",
        "weight",
    ):
        val = float(cfg[key])
        if not math.isfinite(val) or val <= 0.:
            raise ValueError(f"Invalid pitch_wheel_gain_regularization.{key}")
    for key, default in (
        ("wy_wheel_loss_scale", 1.0),
        ("wy_leg_loss_scale", 0.5),
        ("prev_wheel_loss_scale", 1.5),
        ("hip_vel_wheel_loss_scale", 1.0),
        ("knee_vel_wheel_loss_scale", 1.0),
        ("wheel_vel_wheel_loss_scale", 0.0),
    ):
        val = float(cfg.get(key, default))
        if not math.isfinite(val) or val < 0.:
            raise ValueError(f"Invalid pitch_wheel_gain_regularization.{key}")
    has_wheel_vel_scale = float(cfg.get("wheel_vel_wheel_loss_scale", 0.0)) > 0.0
    if "wheel_vel_amplitude_rad_s_range" in cfg or "target_wheel_vel_wheel_gain" in cfg or has_wheel_vel_scale:
        pair = cfg.get("wheel_vel_amplitude_rad_s_range")
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                           and math.isfinite(v) for v in pair)
                or not 0. < float(pair[0]) <= float(pair[1])):
            raise ValueError("Invalid pitch_wheel_gain_regularization.wheel_vel_amplitude_rad_s_range")
        val = float(cfg.get("target_wheel_vel_wheel_gain", 0.0))
        if not math.isfinite(val) or val <= 0.:
            raise ValueError("Invalid pitch_wheel_gain_regularization.target_wheel_vel_wheel_gain")
    batch_size = cfg.get("batch_size")
    if type(batch_size) is not int or batch_size < 16:
        raise ValueError("pitch_wheel_gain_regularization.batch_size must be an integer >= 16")
    max_tilt = float(cfg.get("max_tilt_deg", 20.0))
    if not math.isfinite(max_tilt) or not 0. < max_tilt <= 60.:
        raise ValueError("pitch_wheel_gain_regularization.max_tilt_deg must lie within (0, 60]")
    ordinary = cfg.get("ordinary_tasks")
    if (not isinstance(ordinary, (list, tuple)) or not ordinary
            or any(not isinstance(t, str) for t in ordinary)):
        raise ValueError("pitch_wheel_gain_regularization.ordinary_tasks must be a non-empty list of task names")
    if valid_tasks is not None and not set(ordinary).issubset(set(valid_tasks)):
        raise ValueError("pitch_wheel_gain_regularization.ordinary_tasks contains unknown task names")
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


def attach_roll_gain_regularization(algorithm, roles, tasks, settings, *, pitch_wheel_settings=None):
    """Add actor-only high-frequency roll and/or pitch-wheel gain hinges inside ``PPO.update()``.

    On eligible upright ordinary-mode transitions (``obs[..., ordinary_mode_index] > 0.5``
    and tilt ``<= max_tilt_deg``), runs one batched actor forward pass per minibatch step:
    - Roll regularization (when ``settings`` is provided):
      1. Per-axis quadrature ``omega_x`` gain hinge (``[f_lo, f_hi] Hz``).
      2. High-frequency L/R amplitude & phase parity (``lr_parity_loss_scale``).
      3. Quasi-static roll-gravity ``gy`` gain hinge (``gy_loss_scale``).
      4. Deadbanded static mirror equivariance (``static_asym_loss_scale``).
    - Pitch-wheel regularization (when ``pitch_wheel_settings`` is provided):
      Normalized quadrature gain hinges in the resonant band (e.g. ``9-18 Hz``) on
      pitch-rate ``omega_y -> wheel/leg``, symmetric wheel ``prev_action -> wheel``
      (autoregressive loop gain), and symmetric ``dq_hip / dq_knee -> wheel`` to preserve
      phase margin under real-robot CAN0/ESC wheel delay shifts.
    """
    from rsl_rl.algorithms import PPO

    if settings is None and pitch_wheel_settings is None:
        raise ValueError("At least one of roll or pitch_wheel gain regularization settings is required")
    if settings is not None:
        validate_roll_gain_regularization(settings, valid_tasks=tasks)
    if pitch_wheel_settings is not None:
        validate_pitch_wheel_gain_regularization(pitch_wheel_settings, valid_tasks=tasks)
    if type(algorithm) is not PPO:
        raise TypeError("Roll gain regularization requires native RSL-RL PPO")
    if (algorithm.is_multi_gpu or algorithm.policy.is_recurrent
            or "update" in vars(algorithm)):
        raise ValueError("Roll gain regularization requires a single-GPU feed-forward PPO without an existing update hook")
    storage = algorithm.storage
    base_cfg = settings if settings is not None else pitch_wheel_settings
    frame_dim = int(base_cfg.get("frame_dim", 35))
    history_frames = int(base_cfg.get("history_frames", 5))
    expected_dim = frame_dim * history_frames
    if storage.observations.shape[-1] != expected_dim:
        raise ValueError(f"Expected actor observation dim {expected_dim}, got {storage.observations.shape[-1]}")
    if roles.shape != (storage.num_envs,) or roles.dtype != torch.long or roles.device != storage.observations.device:
        raise ValueError("roles must match PPO storage num_envs and device")

    device = storage.observations.device
    policy_hz = float(base_cfg.get("policy_hz", 50.0))
    frame_times = -torch.arange(history_frames, device=device, dtype=torch.float32) / policy_hz
    frame_offsets = torch.arange(history_frames, device=device, dtype=torch.long) * frame_dim

    def _task_mask(task_names):
        mask = torch.zeros(storage.num_envs, dtype=torch.bool, device=device)
        for i, name in enumerate(tasks):
            if name in task_names:
                mask |= roles == i
        return mask

    roll_enabled = settings is not None
    if roll_enabled:
        ordinary_env_mask = _task_mask(settings["ordinary_tasks"])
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

        gyro_slots = frame_offsets + gyro_x_index
        gy_slots = frame_offsets + gravity_y_index
        if static_asym_scale > 0.0:
            obs_perm, obs_sign, act_perm, act_sign = _build_mirror_maps(history_frames, frame_dim, device)
        else:
            obs_perm = obs_sign = act_perm = act_sign = None

    pw_enabled = pitch_wheel_settings is not None
    if pw_enabled:
        pw_ordinary_env_mask = _task_mask(pitch_wheel_settings["ordinary_tasks"])
        pw_gravity_z_index = int(pitch_wheel_settings.get("gravity_z_index", 9))
        pw_ordinary_mode_index = int(pitch_wheel_settings.get("ordinary_mode_index", 28))
        pw_cos_tilt = math.cos(math.radians(float(pitch_wheel_settings.get("max_tilt_deg", 20.0))))
        pw_batch_size = int(pitch_wheel_settings["batch_size"])
        pw_f_lo, pw_f_hi = float(pitch_wheel_settings["freq_hz_range"][0]), float(pitch_wheel_settings["freq_hz_range"][1])
        pw_wy_lo, pw_wy_hi = (float(pitch_wheel_settings["gyro_y_amplitude_rad_s_range"][0]),
                              float(pitch_wheel_settings["gyro_y_amplitude_rad_s_range"][1]))
        pw_pa_lo, pw_pa_hi = (float(pitch_wheel_settings["prev_wheel_amplitude_range"][0]),
                              float(pitch_wheel_settings["prev_wheel_amplitude_range"][1]))
        pw_dq_lo, pw_dq_hi = (float(pitch_wheel_settings["leg_vel_amplitude_rad_s_range"][0]),
                              float(pitch_wheel_settings["leg_vel_amplitude_rad_s_range"][1]))
        pw_gyro_y_scale = float(pitch_wheel_settings.get("gyro_y_scale", 0.5))
        pw_joint_vel_scale = float(pitch_wheel_settings.get("joint_vel_scale", 0.1))
        pw_gyro_y_slots = frame_offsets + int(pitch_wheel_settings.get("gyro_y_index", 5))
        pw_prev_lw_slots = frame_offsets + int(pitch_wheel_settings.get("prev_left_wheel_index", 26))
        pw_prev_rw_slots = frame_offsets + int(pitch_wheel_settings.get("prev_right_wheel_index", 27))
        pw_lh_vel_slots = frame_offsets + int(pitch_wheel_settings.get("left_hip_vel_index", 16))
        pw_rh_vel_slots = frame_offsets + int(pitch_wheel_settings.get("right_hip_vel_index", 17))
        pw_lk_vel_slots = frame_offsets + int(pitch_wheel_settings.get("left_knee_vel_index", 18))
        pw_rk_vel_slots = frame_offsets + int(pitch_wheel_settings.get("right_knee_vel_index", 19))
        pw_dqw_scale = float(pitch_wheel_settings.get("wheel_vel_wheel_loss_scale", 0.0))
        pw_dqw_enabled = pw_dqw_scale > 0.0
        if pw_dqw_enabled:
            pw_lw_vel_slots = frame_offsets + int(pitch_wheel_settings.get("left_wheel_vel_index", 20))
            pw_rw_vel_slots = frame_offsets + int(pitch_wheel_settings.get("right_wheel_vel_index", 21))
            pw_dqw_lo, pw_dqw_hi = (float(pitch_wheel_settings["wheel_vel_amplitude_rad_s_range"][0]),
                                    float(pitch_wheel_settings["wheel_vel_amplitude_rad_s_range"][1]))
            pw_target_dqw_sq = float(pitch_wheel_settings["target_wheel_vel_wheel_gain"]) ** 2

        pw_target_wy_wheel_sq = float(pitch_wheel_settings["target_wy_wheel_gain"]) ** 2
        pw_target_wy_leg_sq = float(pitch_wheel_settings["target_wy_leg_gain"]) ** 2
        pw_target_paw_sq = float(pitch_wheel_settings["target_prev_wheel_gain"]) ** 2
        pw_target_dqh_sq = float(pitch_wheel_settings["target_hip_vel_wheel_gain"]) ** 2
        pw_target_dqk_sq = float(pitch_wheel_settings["target_knee_vel_wheel_gain"]) ** 2
        pw_weight = float(pitch_wheel_settings["weight"])
        pw_wy_wheel_scale = float(pitch_wheel_settings.get("wy_wheel_loss_scale", 1.0))
        pw_wy_leg_scale = float(pitch_wheel_settings.get("wy_leg_loss_scale", 0.5))
        pw_paw_scale = float(pitch_wheel_settings.get("prev_wheel_loss_scale", 1.5))
        pw_dqh_scale = float(pitch_wheel_settings.get("hip_vel_wheel_loss_scale", 1.0))
        pw_dqk_scale = float(pitch_wheel_settings.get("knee_vel_wheel_loss_scale", 1.0))
        pw_shares_roll_batch = (
            roll_enabled
            and bool(torch.equal(pw_ordinary_env_mask, ordinary_env_mask))
            and pw_gravity_z_index == gravity_z_index
            and pw_ordinary_mode_index == ordinary_mode_index
            and math.isclose(pw_cos_tilt, cos_tilt, rel_tol=0.0, abs_tol=1e-9)
            and pw_batch_size == batch_size
        )

    actor_params = list(algorithm.policy.actor.parameters())
    native_update = algorithm.update
    metrics = {}

    def _add_quadrature_pair(obs_b, m, f_lo_c, f_hi_c, a_lo_c, a_hi_c, slot_scales):
        freq = torch.empty((m, 1), device=device, dtype=obs_b.dtype).uniform_(f_lo_c, f_hi_c)
        phase = torch.empty((m, 1), device=device, dtype=obs_b.dtype).uniform_(0.0, 2.0 * math.pi)
        amp = torch.empty((m, 1), device=device, dtype=obs_b.dtype).uniform_(a_lo_c, a_hi_c)
        theta = phase + (2.0 * math.pi) * freq * frame_times.to(obs_b.dtype)[None, :]
        cos_t = torch.cos(theta)
        sin_t = torch.sin(theta)
        obs_c = obs_b.clone()
        obs_s = obs_b.clone()
        for slots, scale in slot_scales:
            scaled = (scale * amp)
            obs_c.index_add_(1, slots, scaled * cos_t)
            obs_s.index_add_(1, slots, scaled * sin_t)
        return obs_c, obs_s, amp

    def regularized_update():
        obs = storage.observations
        steps = int(storage.step) if int(storage.step) > 0 else obs.shape[0]
        obs_slice = obs[:steps]
        finite_mask = torch.isfinite(obs_slice).all(dim=-1)

        eligible = None
        eligible_count = 0
        if roll_enabled:
            eligible_mask = (
                ordinary_env_mask[None, :]
                & (obs_slice[..., ordinary_mode_index] > 0.5)
                & (obs_slice[..., gravity_z_index] < -cos_tilt)
                & finite_mask
            )
            eligible = obs_slice[eligible_mask].detach().clone()
            eligible_count = int(eligible.shape[0])

        pw_eligible = None
        pw_eligible_count = 0
        if pw_enabled:
            if pw_shares_roll_batch:
                pw_eligible = eligible
                pw_eligible_count = eligible_count
            else:
                pw_mask = (
                    pw_ordinary_env_mask[None, :]
                    & (obs_slice[..., pw_ordinary_mode_index] > 0.5)
                    & (obs_slice[..., pw_gravity_z_index] < -pw_cos_tilt)
                    & finite_mask
                )
                pw_eligible = obs_slice[pw_mask].detach().clone()
                pw_eligible_count = int(pw_eligible.shape[0])

        leg_sq_sum = 0.0
        leg_max_sum = 0.0
        wheel_sq_sum = 0.0
        lr_diff_sq_sum = 0.0
        gy_sq_sum = 0.0
        static_asym_sq_sum = 0.0
        loss_sum = 0.0
        calls = 0

        pw_wy_wheel_sq_sum = 0.0
        pw_wy_leg_sq_sum = 0.0
        pw_paw_sq_sum = 0.0
        pw_dqh_sq_sum = 0.0
        pw_dqk_sq_sum = 0.0
        pw_dqw_sq_sum = 0.0
        pw_loss_sum = 0.0
        pw_calls = 0

        optimizer = algorithm.optimizer
        native_step = optimizer.step

        def step_with_roll_gain(*args, **kwargs):
            nonlocal leg_sq_sum, leg_max_sum, wheel_sq_sum, lr_diff_sq_sum
            nonlocal gy_sq_sum, static_asym_sq_sum, loss_sum, calls
            nonlocal pw_wy_wheel_sq_sum, pw_wy_leg_sq_sum, pw_paw_sq_sum
            nonlocal pw_dqh_sq_sum, pw_dqk_sq_sum, pw_dqw_sq_sum, pw_loss_sum, pw_calls

            run_roll = roll_enabled and eligible_count > 0
            run_pw = pw_enabled and pw_eligible_count > 0
            if run_roll or run_pw:
                chunks = []
                sizes = []

                if run_roll:
                    m = min(batch_size, eligible_count)
                    idx = torch.randint(0, eligible_count, (m,), device=device)
                    obs_b = eligible.index_select(0, idx)
                    obs_c, obs_s, amp = _add_quadrature_pair(
                        obs_b, m, f_lo, f_hi, a_lo, a_hi, ((gyro_slots, gyro_x_scale),))
                    chunks.extend((obs_b, obs_c, obs_s))
                    sizes.extend((m, m, m))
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
                        sizes.append(m)
                    if static_asym_scale > 0.0:
                        obs_m = obs_b.index_select(1, obs_perm) * obs_sign.to(obs_b.dtype)[None, :]
                        chunks.append(obs_m)
                        sizes.append(m)

                if run_pw:
                    if run_roll and pw_shares_roll_batch:
                        pw_m = m
                        pw_obs_b = obs_b
                        pw_own_base = False
                    else:
                        pw_m = min(pw_batch_size, pw_eligible_count)
                        pw_idx = torch.randint(0, pw_eligible_count, (pw_m,), device=device)
                        pw_obs_b = pw_eligible.index_select(0, pw_idx)
                        chunks.append(pw_obs_b)
                        sizes.append(pw_m)
                        pw_own_base = True
                    wy_c, wy_s, amp_wy = _add_quadrature_pair(
                        pw_obs_b, pw_m, pw_f_lo, pw_f_hi, pw_wy_lo, pw_wy_hi,
                        ((pw_gyro_y_slots, pw_gyro_y_scale),))
                    paw_c, paw_s, amp_paw = _add_quadrature_pair(
                        pw_obs_b, pw_m, pw_f_lo, pw_f_hi, pw_pa_lo, pw_pa_hi,
                        ((pw_prev_lw_slots, 1.0), (pw_prev_rw_slots, -1.0)))
                    dqh_c, dqh_s, amp_dqh = _add_quadrature_pair(
                        pw_obs_b, pw_m, pw_f_lo, pw_f_hi, pw_dq_lo, pw_dq_hi,
                        ((pw_lh_vel_slots, pw_joint_vel_scale), (pw_rh_vel_slots, -pw_joint_vel_scale)))
                    dqk_c, dqk_s, amp_dqk = _add_quadrature_pair(
                        pw_obs_b, pw_m, pw_f_lo, pw_f_hi, pw_dq_lo, pw_dq_hi,
                        ((pw_lk_vel_slots, pw_joint_vel_scale), (pw_rk_vel_slots, -pw_joint_vel_scale)))
                    chunks.extend((wy_c, wy_s, paw_c, paw_s, dqh_c, dqh_s, dqk_c, dqk_s))
                    sizes.extend((pw_m,) * 8)
                    if pw_dqw_enabled:
                        dqw_c, dqw_s, amp_dqw = _add_quadrature_pair(
                            pw_obs_b, pw_m, pw_f_lo, pw_f_hi, pw_dqw_lo, pw_dqw_hi,
                            ((pw_lw_vel_slots, pw_joint_vel_scale), (pw_rw_vel_slots, -pw_joint_vel_scale)))
                        chunks.extend((dqw_c, dqw_s))
                        sizes.extend((pw_m, pw_m))

                outputs = algorithm.policy.actor(torch.cat(chunks, dim=0)).split(sizes, dim=0)
                cursor = 0
                reg_loss = None

                if run_roll:
                    mu, mu_c, mu_s = outputs[cursor], outputs[cursor + 1], outputs[cursor + 2]
                    cursor += 3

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
                        cursor += 1
                        mu_m_ref = mu_m.index_select(1, act_perm) * act_sign.to(mu.dtype)[None, :]
                        asym_diff = (mu[:, :4] - mu_m_ref[:, :4]).abs()
                        excess_static = (asym_diff - target_static_asym).clamp_min(0.0).square().mean()
                        total_term = total_term + static_asym_scale * excess_static
                        static_asym_sq_sum += float(asym_diff.detach().square().mean().item())

                    roll_loss = weight * total_term
                    reg_loss = roll_loss
                    leg_sq_sum += float(gain_leg_axis_sq.detach().mean().item())
                    leg_max_sum += float(gain_leg_axis_sq.detach().mean(dim=0).amax().sqrt().item())
                    wheel_sq_sum += float(gain_wheel_axis_sq.detach().mean().item())
                    lr_diff_sq_sum += float(lr_diff_sq.detach().mean().item())
                    loss_sum += float(roll_loss.detach().item())
                    calls += 1

                if run_pw:
                    if pw_own_base:
                        pw_mu = outputs[cursor]
                        cursor += 1
                    else:
                        pw_mu = mu
                    mu_wy_c, mu_wy_s = outputs[cursor], outputs[cursor + 1]
                    mu_paw_c, mu_paw_s = outputs[cursor + 2], outputs[cursor + 3]
                    mu_dqh_c, mu_dqh_s = outputs[cursor + 4], outputs[cursor + 5]
                    mu_dqk_c, mu_dqk_s = outputs[cursor + 6], outputs[cursor + 7]
                    cursor += 8
                    if pw_dqw_enabled:
                        mu_dqw_c, mu_dqw_s = outputs[cursor], outputs[cursor + 1]
                        cursor += 2

                    dc_wy, ds_wy = mu_wy_c - pw_mu, mu_wy_s - pw_mu
                    inv_wy_sq = 1.0 / amp_wy.square()
                    wy_wheel_sq = (dc_wy[:, 4:6].square() + ds_wy[:, 4:6].square()) * inv_wy_sq
                    wy_leg_sq = (dc_wy[:, :4].square() + ds_wy[:, :4].square()) * inv_wy_sq

                    paw_sq = ((mu_paw_c[:, 4:6] - pw_mu[:, 4:6]).square()
                              + (mu_paw_s[:, 4:6] - pw_mu[:, 4:6]).square()) / amp_paw.square()
                    dqh_sq = ((mu_dqh_c[:, 4:6] - pw_mu[:, 4:6]).square()
                              + (mu_dqh_s[:, 4:6] - pw_mu[:, 4:6]).square()) / amp_dqh.square()
                    dqk_sq = ((mu_dqk_c[:, 4:6] - pw_mu[:, 4:6]).square()
                              + (mu_dqk_s[:, 4:6] - pw_mu[:, 4:6]).square()) / amp_dqk.square()

                    pw_term = (
                        pw_wy_wheel_scale * (wy_wheel_sq / pw_target_wy_wheel_sq - 1.0).clamp_min(0.0).mean()
                        + pw_wy_leg_scale * (wy_leg_sq / pw_target_wy_leg_sq - 1.0).clamp_min(0.0).mean()
                        + pw_paw_scale * (paw_sq / pw_target_paw_sq - 1.0).clamp_min(0.0).mean()
                        + pw_dqh_scale * (dqh_sq / pw_target_dqh_sq - 1.0).clamp_min(0.0).mean()
                        + pw_dqk_scale * (dqk_sq / pw_target_dqk_sq - 1.0).clamp_min(0.0).mean()
                    )
                    if pw_dqw_enabled:
                        dqw_sq = ((mu_dqw_c[:, 4:6] - pw_mu[:, 4:6]).square()
                                  + (mu_dqw_s[:, 4:6] - pw_mu[:, 4:6]).square()) / amp_dqw.square()
                        pw_term = pw_term + pw_dqw_scale * (dqw_sq / pw_target_dqw_sq - 1.0).clamp_min(0.0).mean()
                        pw_dqw_sq_sum += float(dqw_sq.detach().mean().item())
                    pw_loss = pw_weight * pw_term
                    reg_loss = pw_loss if reg_loss is None else reg_loss + pw_loss

                    pw_wy_wheel_sq_sum += float(wy_wheel_sq.detach().mean().item())
                    pw_wy_leg_sq_sum += float(wy_leg_sq.detach().mean().item())
                    pw_paw_sq_sum += float(paw_sq.detach().mean().item())
                    pw_dqh_sq_sum += float(dqh_sq.detach().mean().item())
                    pw_dqk_sq_sum += float(dqk_sq.detach().mean().item())
                    pw_loss_sum += float(pw_loss.detach().item())
                    pw_calls += 1

                if reg_loss is not None and float(reg_loss.detach().item()) > 0.0 and reg_loss.requires_grad:
                    reg_loss.backward()
                    nn.utils.clip_grad_norm_(actor_params, algorithm.max_grad_norm)

            return native_step(*args, **kwargs)

        optimizer.step = step_with_roll_gain
        try:
            result = native_update()
        finally:
            optimizer.step = native_step

        if roll_enabled:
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
        if pw_enabled:
            pw_denom = float(max(pw_calls, 1))
            metrics["PitchWheelGainReg/eligible_samples"] = float(pw_eligible_count)
            metrics["PitchWheelGainReg/wy_wheel_gain_rms"] = math.sqrt(max(pw_wy_wheel_sq_sum / pw_denom, 0.0))
            metrics["PitchWheelGainReg/wy_leg_gain_rms"] = math.sqrt(max(pw_wy_leg_sq_sum / pw_denom, 0.0))
            metrics["PitchWheelGainReg/prev_wheel_gain_rms"] = math.sqrt(max(pw_paw_sq_sum / pw_denom, 0.0))
            metrics["PitchWheelGainReg/hip_vel_wheel_gain_rms"] = math.sqrt(max(pw_dqh_sq_sum / pw_denom, 0.0))
            metrics["PitchWheelGainReg/knee_vel_wheel_gain_rms"] = math.sqrt(max(pw_dqk_sq_sum / pw_denom, 0.0))
            if pw_dqw_enabled:
                metrics["PitchWheelGainReg/wheel_vel_wheel_gain_rms"] = math.sqrt(max(pw_dqw_sq_sum / pw_denom, 0.0))
            metrics["PitchWheelGainReg/loss"] = pw_loss_sum / pw_denom
        return result

    algorithm.update = regularized_update
    return metrics
