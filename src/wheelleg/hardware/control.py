"""Encoder-based, intent-gated spring cancellation; no simulator state inputs."""
from __future__ import annotations

import math
import torch

DEFAULT_TUCK_COMPENSATION = dict(mode="off", gain=.75, cap_nm=16.,
    error_on_rad=.02, error_full_rad=.10, inward_pd_full_nm=2.)


def validate_tuck_compensation(settings):
    if settings["mode"] not in ("off", "model"):
        raise ValueError("Tuck spring compensation must be off or model")
    for name, low, high in (("gain", 0., 1.), ("cap_nm", 0., 40.),
                            ("error_on_rad", 0., .35), ("error_full_rad", 0., 1.),
                            ("inward_pd_full_nm", 0., 40.)):
        value = float(settings[name])
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError("Invalid tuck spring compensation "+name)
    if (settings["error_full_rad"] <= settings["error_on_rad"]
            or settings["inward_pd_full_nm"] <= 0.):
        raise ValueError("Tuck compensation needs nonzero error and PD ramps")
    return settings


def smooth_ramp(value):
    value = value.clamp(0., 1.)
    return value.square()*(3.-2.*value)


def tuck_spring_effort(position, target, pd_effort, eligible, holding_effort, settings):
    """Four active axes in L hip/aux, R hip/aux order, motor-output units.

    Eligibility comes from the external jump request clock. Actual contact,
    root state, apex and the reward observer must never be passed here.
    Cancel only spring extension opposing a requested inward PD effort;
    common leg rotation and extension/braking commands receive zero help.
    """
    if (position.shape != target.shape or position.shape != pd_effort.shape
            or position.shape != holding_effort.shape or position.shape[-1] != 4
            or eligible.shape != position.shape[:-1]):
        raise ValueError("Tuck compensation requires aligned four-axis inputs and eligibility")
    def relative(value):
        return torch.stack((value[..., 1]-value[..., 0], value[..., 2]-value[..., 3]), dim=-1)
    error = relative(position)-relative(target)
    intent = smooth_ramp((error-settings["error_on_rad"])/
                         (settings["error_full_rad"]-settings["error_on_rad"]))
    inward_pd = -.5*relative(pd_effort)
    braking_gate = smooth_ramp(inward_pd/settings["inward_pd_full_nm"])
    gate = intent*braking_gate*eligible[...,None]
    if settings["mode"] == "off":
        gate = torch.zeros_like(gate)
    # The authenticated holding map is already zero outside its valid
    # mechanical branch. It is never evaluated at the virtual target.
    inward = (-.5*relative(holding_effort)).clamp_min(0.)
    magnitude = (inward*settings["gain"]).clamp_max(settings["cap_nm"])*gate
    left, right = magnitude.unbind(-1)
    effort = torch.stack((left, -left, -right, right), dim=-1)
    return effort, gate


def validate_jump_pd_schedule(schedule):
    """Validate optional jump-request smooth dual-gain PD schedule."""
    if not isinstance(schedule, dict):
        raise ValueError("jump_pd_schedule must be a dict")
    from wheelleg.config.contract import resolve_leg_pd_gains
    resolve_leg_pd_gains(schedule["leg_kp_nm_per_rad"], schedule["leg_kd_nm_s_per_rad"])
    for key in ("ramp_up_s", "ramp_down_s"):
        value = float(schedule[key])
        if not math.isfinite(value) or not 0. < value <= 2.:
            raise ValueError(f"Invalid jump_pd_schedule.{key}: {value}")
    return schedule


def _pair_gain_tensor(gain, device):
    if isinstance(gain, tuple):
        return torch.tensor([[[float(gain[0]), float(gain[1])]]], device=device, dtype=torch.float32)
    val = float(gain)
    return torch.tensor([[[val, val]]], device=device, dtype=torch.float32)


class JumpPdScheduler:
    """Smoothly blend ordinary and jump-request leg PD gains using external request timing only.

    Driven exclusively by the external jump-request active mask; contact, apex,
    and reward-observer states must never be passed here.
    """

    def __init__(self, base_kp, base_kd, schedule, count, device, dt):
        validate_jump_pd_schedule(schedule)
        from wheelleg.config.contract import resolve_leg_pd_gains
        jump_kp, jump_kd = resolve_leg_pd_gains(
            schedule["leg_kp_nm_per_rad"], schedule["leg_kd_nm_s_per_rad"])
        if not math.isfinite(float(dt)) or float(dt) <= 0.:
            raise ValueError("JumpPdScheduler requires positive feedback dt")
        self.base_kp = _pair_gain_tensor(base_kp, device)
        self.base_kd = _pair_gain_tensor(base_kd, device)
        self.jump_kp = _pair_gain_tensor(jump_kp, device)
        self.jump_kd = _pair_gain_tensor(jump_kd, device)
        self.ramp_up_s = float(schedule["ramp_up_s"])
        self.ramp_down_s = float(schedule["ramp_down_s"])
        self.step_up = float(dt) / self.ramp_up_s
        self.step_down = float(dt) / self.ramp_down_s
        self.blend = torch.zeros(count, device=device, dtype=torch.float32)

    def reset(self, env_ids):
        self.blend[env_ids] = 0.

    def step(self, jump_active):
        if jump_active.shape != self.blend.shape:
            raise ValueError("jump_active mask must match environment count")
        delta = torch.where(jump_active, self.step_up, -self.step_down)
        self.blend = (self.blend + delta).clamp(0., 1.)
        return self.current_gains()

    def current_gains(self):
        w = self.blend[:, None, None]
        return (self.base_kp + w * (self.jump_kp - self.base_kp),
                self.base_kd + w * (self.jump_kd - self.base_kd))

    def summary(self):
        return dict(
            base_kp=self.base_kp[0, 0].cpu().tolist(),
            base_kd=self.base_kd[0, 0].cpu().tolist(),
            jump_kp=self.jump_kp[0, 0].cpu().tolist(),
            jump_kd=self.jump_kd[0, 0].cpu().tolist(),
            ramp_up_s=self.ramp_up_s,
            ramp_down_s=self.ramp_down_s,
        )
