"""Wheel motor torque-speed capacity limit, independent of Isaac."""
from __future__ import annotations

import torch


def _like(values, reference):
    return torch.as_tensor(values, dtype=reference.dtype, device=reference.device)


def motor_torque_limit(joint_speed, wheel_config, *, async_finite_check=False):
    """Apply an explicitly wheel-side capacity cap, or convert a motor curve once.

    No extrapolation of positive torque beyond the supplied speed domain.
    """
    if not isinstance(joint_speed, torch.Tensor) or not joint_speed.is_floating_point():
        raise ValueError("joint_speed must be a finite floating tensor")
    finite = torch.isfinite(joint_speed).all()
    if async_finite_check and joint_speed.is_cuda:
        torch._assert_async(finite, "joint_speed must be a finite floating tensor")
    elif not bool(finite):
        raise ValueError("joint_speed must be a finite floating tensor")
    ratio = wheel_config["gear_ratio"]
    eta = wheel_config["gearbox_efficiency"]
    if wheel_config.get("curve_side") == "wheel_output":
        cap = wheel_config["effort_limit"]
        if (wheel_config.get("curve_kind") != "software_cap_only_not_identified"
                or wheel_config.get("scope") not in ("engineering_capacity_only", "simulation_research_prior",
                                                     "new_gearbox_airborne_identified_candidate")
                or wheel_config.get("torque_reference") != "wheel_output"
                or any(key in wheel_config for key in ("motor_torque_nm", "motor_speed_rad_s"))
                or not isinstance(cap, (float, int)) or isinstance(cap, bool)
                or not 0 < cap < float("inf")):
            raise ValueError("Ambiguous or invalid engineering wheel-output torque cap")
        if (wheel_config.get("scope") == "new_gearbox_airborne_identified_candidate"
                and (ratio != 15.62 or eta != 1. or cap != 4.5)):
            raise ValueError("New identified wheel software cap requires the declared 15.62 output contract")
        return torch.full_like(joint_speed, cap)
    if ratio <= 0 or not 0 < eta <= 1 or wheel_config["curve_side"] != "motor":
        raise ValueError("Invalid motor-side curve domain")
    speeds = _like(wheel_config["motor_speed_rad_s"], joint_speed)
    torques = _like(wheel_config["motor_torque_nm"], joint_speed)
    if (speeds.ndim != 1 or speeds.numel() < 2 or speeds.numel() != torques.numel()
            or not (speeds[1:] > speeds[:-1]).all() or not torch.isfinite(speeds).all()
            or not torch.isfinite(torques).all() or (torques < 0).any()):
        raise ValueError("Invalid torque-speed samples")
    query = joint_speed.abs().reshape(-1).contiguous() * ratio
    idx = torch.searchsorted(speeds, query).clamp(1, speeds.numel() - 1)
    low, high = idx - 1, idx
    weight = ((query - speeds[low]) / (speeds[high] - speeds[low])).clamp(0, 1)
    motor_torque = torques[low] + weight * (torques[high] - torques[low])
    motor_torque = torch.where(query > speeds[-1], torch.zeros_like(motor_torque), motor_torque)
    return (motor_torque * ratio * eta).clamp(max=wheel_config["effort_limit"]).reshape(joint_speed.shape)
