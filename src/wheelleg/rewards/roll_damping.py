"""Reward-only high-frequency roll-rate ringing and differential leg action rate."""
from __future__ import annotations

import math

import torch

from wheelleg.rewards.oscillation import band_coefficients

REWARD_NAMES = ("roll_rate_ringing", "leg_diff_action_rate")


def validate_roll_damping(settings, feedback_dt):
    if not isinstance(settings, dict):
        raise ValueError("roll_damping must be a dict")
    band = settings.get("band_hz")
    if not isinstance(band, (list, tuple)) or len(band) != 2:
        raise ValueError("roll_damping.band_hz must be a [low, high] pair")
    band_coefficients(float(band[0]), float(band[1]), feedback_dt)
    for key in (
        "roll_rate_deadband_rad_s",
        "roll_rate_scale_rad_s",
        "leg_diff_scale",
        "leg_diff_clamp",
        "command_grace_s",
        "support_grace_s",
        "support_memory_s",
        "min_wheel_force_n",
    ):
        value = float(settings[key])
        if not math.isfinite(value) or value <= 0.:
            raise ValueError(f"Invalid roll_damping.{key}")
    diff_db = float(settings["leg_diff_deadband"])
    if not math.isfinite(diff_db) or diff_db < 0.:
        raise ValueError("Invalid roll_damping.leg_diff_deadband")
    t_scale = float(settings["transition_scale"])
    if not math.isfinite(t_scale) or not 0. < t_scale <= 1.:
        raise ValueError("Invalid roll_damping.transition_scale")
    weights = settings["reward_weights"]
    if (set(weights) != set(REWARD_NAMES)
            or any(not math.isfinite(float(w)) or float(w) >= 0. for w in weights.values())):
        raise ValueError("roll_damping.reward_weights must be finite negative costs")
    return settings


class RollDampingObjectives:
    """Tracks 5.5-14 Hz body roll-rate (omega_x) ringing and anti-symmetric leg action rate.

    Left/right leg raw actions are converted to common body +Y rotation signs before
    differencing so symmetric squat, pitch, and jump extensions produce zero differential
    cost while roll-inducing anti-symmetric leg commands are penalized.
    """

    def __init__(self, settings, count, feedback_dt, policy_dt, device):
        validate_roll_damping(settings, feedback_dt)
        self.settings = settings
        self.feedback_per_step = round(policy_dt / feedback_dt)
        self.support_grace = math.ceil(float(settings["support_grace_s"]) / feedback_dt)
        self.support_memory = math.ceil(float(settings["support_memory_s"]) / feedback_dt)
        self.command_grace = math.ceil(float(settings["command_grace_s"]) / policy_dt)
        self.b, self.a1, self.a2 = band_coefficients(
            float(settings["band_hz"][0]), float(settings["band_hz"][1]), feedback_dt)
        self.roll_deadband = float(settings["roll_rate_deadband_rad_s"])
        self.roll_scale = float(settings["roll_rate_scale_rad_s"])
        self.diff_deadband = float(settings["leg_diff_deadband"])
        self.diff_scale = float(settings["leg_diff_scale"])
        self.diff_clamp = float(settings["leg_diff_clamp"])
        self.transition_scale = float(settings["transition_scale"])
        self.min_wheel_force_n = float(settings["min_wheel_force_n"])

        self.anchor = torch.zeros((count, 4), device=device)
        self.tolerance = self.anchor.new_tensor([.005, .005, .01, .003])
        self.command_ticks = torch.zeros(count, dtype=torch.int32, device=device)
        self.support_ticks = torch.zeros_like(self.command_ticks)
        self.contact_ticks_left = torch.zeros_like(self.command_ticks)
        self.support_acquired = torch.zeros(count, dtype=torch.bool, device=device)
        self.filter_ready = torch.zeros(count, dtype=torch.bool, device=device)
        self.z1 = torch.zeros(count, device=device)
        self.z2 = torch.zeros(count, device=device)
        self.cost = torch.zeros(count, device=device)
        self.squares = torch.zeros(count, device=device)
        self.samples = torch.zeros_like(self.command_ticks)

        self.prev_diff = torch.zeros((count, 2), device=device)
        self.prev_diff_ready = torch.zeros(count, dtype=torch.bool, device=device)
        self.diff_cost = torch.zeros(count, device=device)
        self.diff_delta_sq = torch.zeros(count, device=device)

        self.rollout_squares = torch.zeros((), device=device)
        self.rollout_samples = torch.zeros((), device=device)
        self.rollout_diff_sq = torch.zeros((), device=device)
        self.rollout_diff_steps = torch.zeros((), device=device)

    def reset(self, ids):
        self.command_ticks[ids] = 0
        self.support_ticks[ids] = 0
        self.contact_ticks_left[ids] = 0
        self.support_acquired[ids] = False
        self.filter_ready[ids] = False
        self.prev_diff_ready[ids] = False
        self.diff_cost[ids] = 0.
        self.diff_delta_sq[ids] = 0.

    def begin_interval(self, command, height, raw_leg_motor_order, side_y_signs):
        """Start one 50 Hz policy step.

        ``raw_leg_motor_order`` has columns ``[left_hip, left_knee, right_hip, right_knee]``
        and ``side_y_signs`` is ``[left_axis_y_sign, right_axis_y_sign]`` (typically ``[+1, -1]``).
        """
        reference = torch.cat((command, height[:, None]), dim=-1)
        same = (self.command_ticks > 0) & ((reference - self.anchor).abs() <= self.tolerance).all(-1)
        self.anchor.copy_(torch.where(same[:, None], self.anchor, reference))
        self.command_ticks.copy_(
            torch.where(same, (self.command_ticks + 1).clamp_max(self.command_grace + 1), 1))

        l_sign = side_y_signs[0]
        r_sign = side_y_signs[1]
        diff_hip = l_sign * raw_leg_motor_order[:, 0] - r_sign * raw_leg_motor_order[:, 2]
        diff_knee = l_sign * raw_leg_motor_order[:, 1] - r_sign * raw_leg_motor_order[:, 3]
        diff = torch.stack((diff_hip, diff_knee), dim=-1)
        finite_diff = torch.isfinite(diff).all(-1)
        safe_diff = torch.where(finite_diff[:, None], diff, self.prev_diff)
        delta = safe_diff - self.prev_diff
        valid_delta = self.prev_diff_ready & finite_diff
        excess = (delta.abs() - self.diff_deadband).clamp_min(0.) / self.diff_scale
        self.diff_cost.copy_(torch.where(valid_delta, excess.square().mean(-1).clamp_max(self.diff_clamp), 0.))
        self.diff_delta_sq.copy_(torch.where(valid_delta, delta.square().mean(-1), 0.))
        self.prev_diff.copy_(safe_diff)
        self.prev_diff_ready.copy_(finite_diff)

        self.cost.zero_()
        self.squares.zero_()
        self.samples.zero_()

    def observe(self, roll_rate, wheel_force_z, ready):
        usable = ready & torch.isfinite(roll_rate)
        contact = wheel_force_z >= self.min_wheel_force_n
        self.support_acquired.copy_(usable & (self.support_acquired | contact.all(-1)))
        contact_memory = torch.where(
            contact.any(-1), self.support_memory, (self.contact_ticks_left - 1).clamp_min(0))
        self.contact_ticks_left.copy_(torch.where(self.support_acquired, contact_memory, 0))
        recent_support = self.contact_ticks_left > 0
        self.support_ticks.copy_(
            torch.where(recent_support, (self.support_ticks + 1).clamp_max(self.support_grace), 0))
        paid = recent_support & (self.support_ticks >= self.support_grace)

        drive = self.b * torch.where(usable, roll_rate, 0.)
        initialized = self.filter_ready & usable
        output = torch.where(initialized, drive + self.z1, 0.)
        self.z1.copy_(torch.where(initialized, self.z2, -drive) - self.a1 * output)
        self.z2.copy_(-drive - self.a2 * output)
        self.filter_ready.copy_(usable)

        weight = torch.where(self.command_ticks > self.command_grace, 1., self.transition_scale)
        scaled = (output.abs() - self.roll_deadband).clamp_min(0.) / self.roll_scale
        cost = 1. - (1. + scaled.square()).reciprocal()
        self.cost.add_(cost * weight * paid)
        self.squares.add_(output.square() * paid)
        self.samples.add_(paid)

    def reward_terms(self):
        paid_frac = self.samples.float() / float(self.feedback_per_step)
        weight = torch.where(self.command_ticks > self.command_grace, 1., self.transition_scale)
        return dict(
            roll_rate_ringing=self.cost / float(self.feedback_per_step),
            leg_diff_action_rate=self.diff_cost * paid_frac * weight,
        )

    def record(self, valid):
        self.rollout_squares.add_(torch.where(valid, self.squares, 0.).sum())
        self.rollout_samples.add_(torch.where(valid, self.samples, 0).sum())
        step_eligible = valid & (self.samples == self.feedback_per_step)
        self.rollout_diff_sq.add_(torch.where(step_eligible, self.diff_delta_sq, 0.).sum())
        self.rollout_diff_steps.add_(step_eligible.sum())

    def take_metrics(self):
        count = self.rollout_samples.clone()
        rms = (self.rollout_squares / count.clamp_min(1.)).sqrt()
        diff_steps = self.rollout_diff_steps.clone()
        diff_rms = (self.rollout_diff_sq / diff_steps.clamp_min(1.)).sqrt()
        self.rollout_squares.zero_()
        self.rollout_samples.zero_()
        self.rollout_diff_sq.zero_()
        self.rollout_diff_steps.zero_()
        low, high = self.settings["band_hz"]
        band = f"{float(low):g}-{float(high):g}Hz"
        return {
            "RollDamping/eligible_feedback_samples": count,
            f"RollDamping/{band}/roll_rate_rms": rms,
            "RollDamping/leg_diff_delta_rms": diff_rms,
        }
