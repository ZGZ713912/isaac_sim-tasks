"""Reward-only measurements of fast leg and wheel motion on flat ground."""
from __future__ import annotations

import math

import torch

FLAT_TASKS = ("stand", "forward", "reverse", "height", "turn", "dash", "spin")
REWARD_NAMES = ("leg_common_oscillation", "wheel_command_oscillation", "wheel_target_saturation")
STAT_NAMES = ("physics_samples", "leg_common_speed_square", "wheel_command_square",
              "wheel_near_cap", "policy_updates", "large_wheel_step", "new_target_saturation")


def band_coefficients(low, high, dt):
    """Unity-center-gain Butterworth band pass with prewarped -3 dB edges."""
    if not 0. < low < high < .5/dt:
        raise ValueError("Oscillation band must be inside the physics Nyquist range")
    lower, upper = math.tan(math.pi*low*dt), math.tan(math.pi*high*dt)
    width, center_squared = upper-lower, lower*upper
    denominator = 1.+width+center_squared
    return width/denominator, 2.*(center_squared-1.)/denominator, (1.-width+center_squared)/denominator


def validate_oscillation(settings):
    band = settings["band_hz"]
    band_coefficients(*band, .005)
    keys = ("settle_s", "height_step_m", "initial_support_force_n", "leg_speed_scale_rad_s", "cap_margin_nm")
    if any(not math.isfinite(settings[key]) or settings[key] <= 0. for key in keys):
        raise ValueError("Oscillation scales must be positive and finite")
    weights = settings["reward_weights"]
    if set(weights) != set(REWARD_NAMES) or any(not math.isfinite(w) or w >= 0. for w in weights.values()):
        raise ValueError("Oscillation reward weights must be finite costs")


def added_wheel_saturation(new_request, old_request, cap):
    """Increase in over-cap request in the new torque direction, per wheel."""
    excess = (new_request.abs()-cap).clamp_min(0.)
    previous_excess = (new_request.sign()*old_request-cap).clamp_min(0.)
    return ((excess-previous_excess)/cap).clamp(0., 1.)


def oscillation_statistics(sums):
    """Summarize pooled numerators. A zero denominator means no coverage."""
    physical, leg, wheel, cap, updates, step, onset = sums.unbind(-1)
    return dict(
        eligible_physics_samples=physical,
        eligible_policy_updates=updates,
        leg_common_band_rms_rad_s=(leg/physical.clamp_min(1.)).sqrt(),
        wheel_command_band_rms_nm=(wheel/physical.clamp_min(1.)).sqrt(),
        wheel_near_cap_fraction=cap/physical.clamp_min(1.),
        large_wheel_step_fraction=step/updates.clamp_min(1.),
        new_target_saturation_fraction=onset/updates.clamp_min(1.),
    )


class OscillationObjectives:
    """Observe every feedback tick and compare wheel targets once per policy tick."""

    def __init__(self, settings, flat_lanes, physics_dt, policy_dt, wheel_gain, wheel_cap):
        self.b, self.a1, self.a2 = band_coefficients(*settings["band_hz"], physics_dt)
        self.settings, self.flat_lanes = settings, flat_lanes
        self.decimation = round(policy_dt/physics_dt)
        self.command_grace = math.ceil(settings["settle_s"]/policy_dt-1.e-9)
        self.support_grace = math.ceil(settings["settle_s"]/physics_dt-1.e-9)
        self.wheel_gain, self.wheel_cap = wheel_gain, wheel_cap
        self.cap_threshold = wheel_cap-settings["cap_margin_nm"]
        if not 0. < self.cap_threshold < wheel_cap or wheel_gain <= 0.:
            raise ValueError("Oscillation objective requires a positive wheel gain and software cap")
        self.wheel_step_threshold = wheel_cap/wheel_gain
        self.power_scales = torch.tensor(
            [settings["leg_speed_scale_rad_s"]**2, wheel_cap**2], device=flat_lanes.device)
        count = len(flat_lanes)
        self.previous_command = self.power_scales.new_zeros((count, 4))
        self.command_ticks = torch.full_like(flat_lanes, -1, dtype=torch.int32)
        self.support_ticks = torch.zeros_like(self.command_ticks)
        self.filter_ready = torch.zeros_like(flat_lanes)
        self.target_ready = torch.zeros_like(flat_lanes)
        self.filter_z1 = torch.zeros_like(self.previous_command)
        self.filter_z2 = torch.zeros_like(self.previous_command)
        self.previous_target = self.power_scales.new_zeros((count, 2))
        self.band_cost_sum = torch.zeros_like(self.previous_target)
        self.target_cost = self.power_scales.new_zeros((count,))
        self.interval_sums = self.power_scales.new_zeros((count, len(STAT_NAMES)))
        self.rollout_sums = self.power_scales.new_zeros((2, len(STAT_NAMES)))
        self.command_settled = torch.zeros_like(flat_lanes)
        self.first_substep = False

    def reset(self, ids):
        self.command_ticks[ids] = -1
        self.support_ticks[ids] = 0
        self.filter_ready[ids] = False
        self.target_ready[ids] = False

    def begin_interval(self, command, height):
        current = torch.cat((command, height[:, None]), dim=-1)
        delta = (current-self.previous_command).abs()
        change = (delta[:, :3] > 1.e-6).any(-1) | (delta[:, 3] >= self.settings["height_step_m"])
        self.command_ticks.copy_(torch.where(change, 0, self.command_ticks+1))
        self.previous_command.copy_(current)
        self.command_settled.copy_(self.command_ticks >= self.command_grace)
        self.interval_sums.zero_()
        self.band_cost_sum.zero_()
        self.target_cost.zero_()
        self.first_substep = True

    def observe(self, leg_velocity, wheel_target, wheel_request, wheel_force_z, enabled):
        # Same-side equal rotation leaves the hip/knee included angle unchanged.
        common = leg_velocity.unflatten(-1, (2, 2)).mean(-1)
        # RMCS software command, upstream of the simulated motor strength,
        # torque-speed envelope, aggregate delay and passive losses.
        command = wheel_request.clamp(-self.wheel_cap, self.wheel_cap)
        signal = torch.cat((common, command), dim=-1)
        finite = torch.isfinite(signal).all(-1) & torch.isfinite(wheel_request).all(-1)
        usable = self.flat_lanes & enabled & finite
        bilateral = (wheel_force_z >= self.settings["initial_support_force_n"]).all(-1)
        # Latch once at first support so brief unloads cannot evade the cost.
        self.support_ticks += usable & (bilateral | (self.support_ticks > 0))
        running = usable & (self.support_ticks > 0)
        eligible = running & self.command_settled & (self.support_ticks > self.support_grace)

        # Transposed direct form II. Seed at the current signal's DC state,
        # avoiding a false frequency transient at reset or first support.
        drive = self.b*torch.where(running[:, None], signal, 0.)
        output = torch.where((self.filter_ready & running)[:, None], drive+self.filter_z1, 0.)
        z2 = torch.where(self.filter_ready[:, None], self.filter_z2, -drive)
        self.filter_z1.copy_(z2-self.a1*output)
        self.filter_z2.copy_(-drive-self.a2*output)
        self.filter_ready.copy_(running)
        paid_output = torch.where(eligible[:, None], output, 0.)
        power = paid_output.square().unflatten(-1, (2, 2)).mean(-1)
        self.band_cost_sum += 1.-(1.+power/self.power_scales).reciprocal()
        near_cap = (command.abs() >= self.cap_threshold).float().mean(-1)
        self.interval_sums[:, :4] += torch.stack((eligible.float(), power[:, 0], power[:, 1], near_cap*eligible), -1)

        if self.first_substep:
            self.first_substep = False
            compare = eligible & self.target_ready
            delta = wheel_target-self.previous_target
            # Hold this tick's measured/quantized wheel speed fixed.
            previous_request = wheel_request-self.wheel_gain*delta
            cost = added_wheel_saturation(wheel_request, previous_request, self.wheel_cap).mean(-1)
            self.target_cost.copy_(torch.where(compare, cost, 0.))
            step = (delta.abs() >= self.wheel_step_threshold).float().mean(-1)
            onset = ((wheel_request.abs() >= self.wheel_cap) &
                     (previous_request.abs() < self.wheel_cap)).float().mean(-1)
            self.interval_sums[:, 4:] = torch.stack((compare.float(), step*compare, onset*compare), -1)
            self.previous_target.copy_(wheel_target)
            self.target_ready.copy_(usable)

    def reward_terms(self):
        leg, wheel = (self.band_cost_sum/self.decimation).unbind(-1)
        return dict(zip(REWARD_NAMES, (leg, wheel, self.target_cost)))

    def record(self, valid, stand):
        for row, mask in enumerate((valid, valid & stand)):
            self.rollout_sums[row] += torch.where(mask[:, None], self.interval_sums, 0.).sum(0)

    def take_metrics(self):
        """Pool the physics and policy samples before calculating each metric."""
        sums = self.rollout_sums.clone()
        self.rollout_sums.zero_()
        return {"Port/oscillation/"+group+"/"+name: value
                for group, row in zip(("all", "stand"), sums)
                for name, value in oscillation_statistics(row).items()}
