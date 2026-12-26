"""Task-scoped stability and tracking shaping terms independent of Isaac Sim.

All terms are returned as reward densities; the caller's reward logger applies
the configured reward weights and policy_dt exactly once.
"""
from __future__ import annotations

import math

import torch


REWARD_NAMES = (
    "still_pitch_rate",
    "straight_yaw_hold",
    "spin_wide_tracking",
    "jump_pitch_rate",
)


def validate_stability_rewards(cfg):
    if not isinstance(cfg, dict):
        raise ValueError("stability_rewards must be a dict")
    if not math.isfinite(float(cfg["reset_grace_s"])) or float(cfg["reset_grace_s"]) < 0.:
        raise ValueError("Invalid stability_rewards.reset_grace_s")
    if not math.isfinite(float(cfg["still_pitch_rate_clamp"])) or float(cfg["still_pitch_rate_clamp"]) <= 0.:
        raise ValueError("Invalid stability_rewards.still_pitch_rate_clamp")
    if not math.isfinite(float(cfg["spin_wide_sigma_rad_s"])) or float(cfg["spin_wide_sigma_rad_s"]) <= 0.:
        raise ValueError("Invalid stability_rewards.spin_wide_sigma_rad_s")
    sy = cfg["straight_yaw"]
    if (not all(math.isfinite(float(sy[k])) and float(sy[k]) > 0.
                for k in ("min_vx_m_s", "full_vx_m_s", "min_speed_weight", "yaw_scale_rad_s", "clamp"))
            or float(sy["min_vx_m_s"]) >= float(sy["full_vx_m_s"])
            or not 0. < float(sy["min_speed_weight"]) <= 1.):
        raise ValueError("Invalid stability_rewards.straight_yaw bounds")
    jp = cfg["jump_pitch"]
    if (not all(math.isfinite(float(jp[k])) for k in (
                "backward_rate_multiplier", "backward_pitch_deadband_deg",
                "backward_pitch_scale_deg", "clamp"))
            or float(jp["backward_rate_multiplier"]) < 1.
            or float(jp["backward_pitch_deadband_deg"]) < 0.
            or float(jp["backward_pitch_scale_deg"]) <= 0.
            or float(jp["clamp"]) <= 0.):
        raise ValueError("Invalid stability_rewards.jump_pitch bounds")
    weights = cfg["reward_weights"]
    if set(weights) != set(REWARD_NAMES):
        raise ValueError("stability_rewards.reward_weights must define all four stability reward keys")
    if (any(not math.isfinite(float(weights[k])) or float(weights[k]) >= 0.
            for k in ("still_pitch_rate", "straight_yaw_hold", "jump_pitch_rate"))
            or not math.isfinite(float(weights["spin_wide_tracking"]))
            or float(weights["spin_wide_tracking"]) <= 0.):
        raise ValueError("Invalid signs on stability_rewards.reward_weights")
    return cfg


def stability_reward_terms(
    cfg,
    *,
    age,
    command,
    body_omega,
    pitch_deg,
    stand_or_height_mask,
    spin_mask,
    jump_push_flight_mask,
    jump_active_mask,
    step_down_window_mask=None,
):
    """Compute the four V28 stability/tracking reward densities.

    Sign convention (right-handed body frame +X forward, +Y left, +Z up):
    - ``pitch_deg = rad2deg(atan2(-gravity_x, -gravity_z))`` is positive when
      the nose pitches upward (backward tilt).
    - ``body_omega[:, 1]`` is negative when pitching backward (nose-up rate).
    """
    ready = age >= float(cfg["reset_grace_s"])
    ordinary = ready & ~jump_active_mask
    if step_down_window_mask is not None:
        ordinary = ordinary & ~step_down_window_mask

    vx_abs = command[:, 0].abs()
    wz_cmd = command[:, 2]
    wz_abs = wz_cmd.abs()

    # 1. Standstill low-frequency pitch-rate damping on stationary stand/height lanes.
    still = ordinary & stand_or_height_mask & (vx_abs < 1e-6) & (wz_abs < 1e-6)
    still_pitch_rate = still.float() * body_omega[:, 1].square().clamp_max(float(cfg["still_pitch_rate_clamp"]))

    # 2. High-speed straight-line zero-yaw lock.
    sy = cfg["straight_yaw"]
    straight = ordinary & (wz_abs < 1e-6) & (vx_abs >= float(sy["min_vx_m_s"]))
    speed_weight = (vx_abs / float(sy["full_vx_m_s"])).clamp(float(sy["min_speed_weight"]), 1.)
    yaw_err_sq = (body_omega[:, 2] / float(sy["yaw_scale_rad_s"])).square().clamp_max(float(sy["clamp"]))
    straight_yaw_hold = straight.float() * speed_weight * yaw_err_sq

    # 3. Wide-sigma spin tracking bonus (keeps positive gradient toward +/-100 rpm).
    spinning = ordinary & spin_mask & (wz_abs > 1e-6)
    sigma = float(cfg["spin_wide_sigma_rad_s"])
    spin_wide_tracking = spinning.float() * torch.exp(-((body_omega[:, 2] - wz_cmd) / sigma).square())

    # 4. Jump push + flight pitch-rate and backward-pitch deterrent.
    jp = cfg["jump_pitch"]
    wy = body_omega[:, 1]
    rate_mult = torch.where(wy < 0., float(jp["backward_rate_multiplier"]), 1.)
    rate_cost = wy.square() * rate_mult
    back_pitch = ((pitch_deg - float(jp["backward_pitch_deadband_deg"])).clamp_min(0.)
                  / float(jp["backward_pitch_scale_deg"])).square()
    jump_pitch_rate = jump_push_flight_mask.float() * (rate_cost + back_pitch).clamp_max(float(jp["clamp"]))

    return dict(
        still_pitch_rate=still_pitch_rate,
        straight_yaw_hold=straight_yaw_hold,
        spin_wide_tracking=spin_wide_tracking,
        jump_pitch_rate=jump_pitch_rate,
    )
