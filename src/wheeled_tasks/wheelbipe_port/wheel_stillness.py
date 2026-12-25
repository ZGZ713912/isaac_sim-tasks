"""Standstill and low-speed wheel action-rate and torque-smoothness objectives.

Targets 50 Hz policy Nyquist wheel chatter (18-25 Hz period-2 sign flipping)
during stationary standing and low-speed positioning without penalizing fast
driving, cornering, spinning, bumps, step-down, or jumping.
"""
from __future__ import annotations

import math

import torch

REWARD_NAMES = ("still_wheel_action_rate", "still_wheel_torque_smoothness")


def validate_wheel_stillness(settings):
    if not isinstance(settings, dict):
        raise ValueError("wheel_stillness must be a dict")
    for key in (
        "low_speed_vx_m_s",
        "low_speed_wz_rad_s",
        "command_grace_s",
        "support_grace_s",
        "support_memory_s",
        "min_wheel_force_n",
        "action_scale",
        "action_clamp",
        "torque_scale_nm",
        "torque_clamp",
    ):
        value = float(settings[key])
        if not math.isfinite(value) or value <= 0.:
            raise ValueError(f"Invalid wheel_stillness.{key}")
    for key in ("action_deadband", "torque_deadband_nm"):
        value = float(settings[key])
        if not math.isfinite(value) or value < 0.:
            raise ValueError(f"Invalid wheel_stillness.{key}")
    t_scale = float(settings["transition_scale"])
    if not math.isfinite(t_scale) or not 0. < t_scale <= 1.:
        raise ValueError("Invalid wheel_stillness.transition_scale")
    weights = settings["reward_weights"]
    if (set(weights) != set(REWARD_NAMES)
            or any(not math.isfinite(float(w)) or float(w) >= 0. for w in weights.values())):
        raise ValueError("wheel_stillness.reward_weights must be finite negative costs")
    return settings


class WheelStillnessObjectives:
    """Tracks low-speed wheel action rate and policy-step 2nd-difference wheel torque smoothness."""

    def __init__(self, settings, count, feedback_dt, policy_dt, device):
        validate_wheel_stillness(settings)
        self.settings = settings
        self.feedback_per_step = round(policy_dt / feedback_dt)
        self.support_grace = math.ceil(float(settings["support_grace_s"]) / feedback_dt)
        self.support_memory = math.ceil(float(settings["support_memory_s"]) / feedback_dt)
        self.command_grace = math.ceil(float(settings["command_grace_s"]) / policy_dt)
        self.low_speed_vx = float(settings["low_speed_vx_m_s"])
        self.low_speed_wz = float(settings["low_speed_wz_rad_s"])
        self.transition_scale = float(settings["transition_scale"])
        self.min_wheel_force_n = float(settings["min_wheel_force_n"])
        self.action_deadband = float(settings["action_deadband"])
        self.action_scale = float(settings["action_scale"])
        self.action_clamp = float(settings["action_clamp"])
        self.torque_deadband = float(settings["torque_deadband_nm"])
        self.torque_scale = float(settings["torque_scale_nm"])
        self.torque_clamp = float(settings["torque_clamp"])

        self.anchor = torch.zeros((count, 4), device=device)
        self.tolerance = self.anchor.new_tensor([.005, .005, .01, .003])
        self.command_ticks = torch.zeros(count, dtype=torch.int32, device=device)
        self.support_ticks = torch.zeros_like(self.command_ticks)
        self.contact_ticks_left = torch.zeros_like(self.command_ticks)
        self.support_acquired = torch.zeros(count, dtype=torch.bool, device=device)
        self.speed_weight = torch.zeros(count, device=device)

        self.prev_action = torch.zeros((count, 2), device=device)
        self.prev_action_ready = torch.zeros(count, dtype=torch.bool, device=device)
        self.action_cost = torch.zeros(count, device=device)
        self.action_delta_sq = torch.zeros(count, device=device)

        self.interval_torque_sum = torch.zeros((count, 2), device=device)
        self.interval_torque_samples = torch.zeros(count, dtype=torch.int32, device=device)
        self.prev_torque = torch.zeros((count, 2), device=device)
        self.prev2_torque = torch.zeros((count, 2), device=device)
        self.torque_history_depth = torch.zeros(count, dtype=torch.int32, device=device)
        self.torque_cost = torch.zeros(count, device=device)
        self.torque_d2_sq = torch.zeros(count, device=device)
        self.samples = torch.zeros(count, dtype=torch.int32, device=device)

        self.rollout_action_sq = torch.zeros((), device=device)
        self.rollout_torque_d2_sq = torch.zeros((), device=device)
        self.rollout_steps = torch.zeros((), device=device)

    def reset(self, ids):
        self.command_ticks[ids] = 0
        self.support_ticks[ids] = 0
        self.contact_ticks_left[ids] = 0
        self.support_acquired[ids] = False
        self.speed_weight[ids] = 0.
        self.prev_action_ready[ids] = False
        self.action_cost[ids] = 0.
        self.action_delta_sq[ids] = 0.
        self.interval_torque_sum[ids] = 0.
        self.interval_torque_samples[ids] = 0
        self.prev_torque[ids] = 0.
        self.prev2_torque[ids] = 0.
        self.torque_history_depth[ids] = 0
        self.torque_cost[ids] = 0.
        self.torque_d2_sq[ids] = 0.
        self.samples[ids] = 0

    def begin_interval(self, command, height, raw_wheel_actions):
        """Start one 50 Hz policy step with raw policy wheel actions (N, 2)."""
        reference = torch.cat((command, height[:, None]), dim=-1)
        same = (self.command_ticks > 0) & ((reference - self.anchor).abs() <= self.tolerance).all(-1)
        self.anchor.copy_(torch.where(same[:, None], self.anchor, reference))
        self.command_ticks.copy_(
            torch.where(same, (self.command_ticks + 1).clamp_max(self.command_grace + 1), 1))

        vx_w = (1. - command[:, 0].abs() / self.low_speed_vx).clamp(0., 1.)
        wz_w = (1. - command[:, 2].abs() / self.low_speed_wz).clamp(0., 1.)
        self.speed_weight.copy_(vx_w * wz_w)

        finite = torch.isfinite(raw_wheel_actions).all(-1)
        safe = torch.where(finite[:, None], raw_wheel_actions, self.prev_action)
        delta = safe - self.prev_action
        valid_delta = self.prev_action_ready & finite
        excess = (delta.abs() - self.action_deadband).clamp_min(0.) / self.action_scale
        self.action_cost.copy_(torch.where(valid_delta, excess.square().mean(-1).clamp_max(self.action_clamp), 0.))
        self.action_delta_sq.copy_(torch.where(valid_delta, delta.square().mean(-1), 0.))
        self.prev_action.copy_(safe)
        self.prev_action_ready.copy_(finite)

        self.interval_torque_sum.zero_()
        self.interval_torque_samples.zero_()
        self.torque_cost.zero_()
        self.torque_d2_sq.zero_()
        self.samples.zero_()

    def observe(self, wheel_torque, wheel_force_z, ready):
        """Observe delivered electrical wheel torque (N, 2) at each 200 Hz feedback tick."""
        usable = ready & torch.isfinite(wheel_torque).all(-1)
        contact = wheel_force_z >= self.min_wheel_force_n
        self.support_acquired.copy_(usable & (self.support_acquired | contact.all(-1)))
        contact_memory = torch.where(
            contact.any(-1), self.support_memory, (self.contact_ticks_left - 1).clamp_min(0))
        self.contact_ticks_left.copy_(torch.where(self.support_acquired, contact_memory, 0))
        recent_support = self.contact_ticks_left > 0
        self.support_ticks.copy_(
            torch.where(recent_support, (self.support_ticks + 1).clamp_max(self.support_grace), 0))
        paid = recent_support & (self.support_ticks >= self.support_grace)
        self.samples.add_(paid)
        self.interval_torque_sum.add_(torch.where(usable[:, None], wheel_torque, 0.))
        self.interval_torque_samples.add_(usable)

    def reward_terms(self):
        """Finalize policy-step torque 2nd-difference cost and return reward densities."""
        has_samples = self.interval_torque_samples > 0
        denom = self.interval_torque_samples.clamp_min(1).float()[:, None]
        mean_torque = self.interval_torque_sum / denom
        finite_torque = has_samples & torch.isfinite(mean_torque).all(-1)

        d2 = mean_torque - 2. * self.prev_torque + self.prev2_torque
        valid_d2 = finite_torque & (self.torque_history_depth >= 2)
        excess = (d2.abs() - self.torque_deadband).clamp_min(0.) / self.torque_scale
        self.torque_cost.copy_(torch.where(valid_d2, excess.square().mean(-1).clamp_max(self.torque_clamp), 0.))
        self.torque_d2_sq.copy_(torch.where(valid_d2, d2.square().mean(-1), 0.))

        self.prev2_torque.copy_(torch.where(finite_torque[:, None], self.prev_torque, self.prev2_torque))
        self.prev_torque.copy_(torch.where(finite_torque[:, None], mean_torque, self.prev_torque))
        self.torque_history_depth.copy_(
            torch.where(finite_torque, (self.torque_history_depth + 1).clamp_max(2), 0))

        paid_frac = self.samples.float() / float(self.feedback_per_step)
        grace_weight = torch.where(self.command_ticks > self.command_grace, 1., self.transition_scale)
        gate = paid_frac * grace_weight * self.speed_weight
        return dict(
            still_wheel_action_rate=self.action_cost * gate,
            still_wheel_torque_smoothness=self.torque_cost * gate,
        )

    def record(self, valid):
        step_eligible = (
            valid
            & (self.samples == self.feedback_per_step)
            & (self.speed_weight > 0.)
            & (self.command_ticks > self.command_grace)
        )
        self.rollout_action_sq.add_(torch.where(step_eligible, self.action_delta_sq, 0.).sum())
        self.rollout_torque_d2_sq.add_(torch.where(step_eligible, self.torque_d2_sq, 0.).sum())
        self.rollout_steps.add_(step_eligible.sum())

    def take_metrics(self):
        steps = self.rollout_steps.clone()
        action_rms = (self.rollout_action_sq / steps.clamp_min(1.)).sqrt()
        torque_d2_rms = (self.rollout_torque_d2_sq / steps.clamp_min(1.)).sqrt()
        self.rollout_action_sq.zero_()
        self.rollout_torque_d2_sq.zero_()
        self.rollout_steps.zero_()
        return {
            "WheelStillness/eligible_steps": steps,
            "WheelStillness/wheel_action_delta_rms": action_rms,
            "WheelStillness/wheel_torque_d2_rms_nm": torque_d2_rms,
        }
