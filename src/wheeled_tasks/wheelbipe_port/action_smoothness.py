"""Training-only eligibility and observation pairs for standing action smoothness."""
from __future__ import annotations

import math

import torch


STANDING_TASKS = ("stand", "forward", "reverse")
FRAME_SIZE = 35
HISTORY_LENGTH = 5
WHEEL_ACTIONS = slice(4, 6)


def validate_settings(settings, policy_hz):
    positive = ("settle_s", "spatial_max_command_m_s", "temporal_max_command_m_s",
                "max_command_yaw_rad_s", "max_body_planar_m_s", "max_body_vertical_m_s",
                "max_body_yaw_rad_s", "max_tilt_deg", "min_wheel_force_n",
                "pitch_rate_amplitude_rad_s", "leg_common_amplitude_rad_s")
    weights = ("spatial_weight", "temporal_weight")
    if any(not math.isfinite(settings[k]) or settings[k] <= 0 for k in positive):
        raise ValueError("CAPS eligibility and perturbation scales must be positive and finite")
    if any(not math.isfinite(settings[k]) or settings[k] < 0 for k in weights):
        raise ValueError("CAPS loss weights must be finite and nonnegative")
    lower, upper = settings["perturbation_band_hz"]
    tolerance = settings["command_tolerance"]
    sample_count = settings["max_samples_per_batch"]
    if (not 0 < lower < upper < policy_hz/2
            or not settings["temporal_max_command_m_s"] <= settings["spatial_max_command_m_s"]
            or not 0 < settings["max_tilt_deg"] < 90
            or len(tolerance) != 4 or any(not math.isfinite(v) or v <= 0 for v in tolerance)
            or type(sample_count) is not int or sample_count < 1):
        raise ValueError("Invalid CAPS band, command thresholds, or sample budget")


class StandstillGate:
    """Require uninterrupted quiet time after changes in command, support or motion."""

    def __init__(self, settings, flat_lanes, policy_dt):
        self.settings = settings
        self.flat_lanes = flat_lanes
        self.settle_steps = math.ceil(settings["settle_s"]/policy_dt-1.e-9)
        self.upright_limit = math.cos(math.radians(settings["max_tilt_deg"]))
        self.anchor = torch.zeros((len(flat_lanes), 4), device=flat_lanes.device)
        self.tolerance = self.anchor.new_tensor(settings["command_tolerance"])
        self.quiet_steps = torch.full_like(flat_lanes, -1, dtype=torch.long)

    def reset(self, dones):
        self.quiet_steps.masked_fill_(dones, -1)

    def sample(self, command, height, linear_velocity, yaw_rate, gravity_z, wheel_force_z):
        s = self.settings
        reference = torch.cat((command, height[:, None]), dim=1)
        command_speed = command[:, :2].norm(dim=1)
        steady = (self.flat_lanes
                  & (command_speed <= s["spatial_max_command_m_s"])
                  & (command[:, 2].abs() <= s["max_command_yaw_rad_s"])
                  & (linear_velocity[:, :2].norm(dim=1) <= s["max_body_planar_m_s"])
                  & (linear_velocity[:, 2].abs() <= s["max_body_vertical_m_s"])
                  & (yaw_rate.abs() <= s["max_body_yaw_rad_s"])
                  & (-gravity_z >= self.upright_limit)
                  & (wheel_force_z >= s["min_wheel_force_n"]).all(dim=1)
                  & torch.isfinite(height))
        same = (steady & (self.quiet_steps >= 0)
                & ((reference-self.anchor).abs() <= self.tolerance).all(dim=1))
        self.anchor.copy_(torch.where(same[:, None], self.anchor, reference))
        self.quiet_steps.copy_(torch.where(same, self.quiet_steps+1, steady.long()-1))
        spatial = self.quiet_steps >= self.settle_steps
        temporal = spatial & (command_speed <= s["temporal_max_command_m_s"])
        return torch.stack((spatial, temporal), dim=1)


class ObservationPerturbation:
    """Probe pitch gyro and same-side hip/knee velocity in the five-frame ABI."""

    def __init__(self, settings, policy_dt, device):
        self.history_time_s = -torch.arange(HISTORY_LENGTH, device=device)*policy_dt
        self.band_hz = settings["perturbation_band_hz"]
        self.scales = torch.zeros((3, FRAME_SIZE), device=device)
        # V14 actor scaling is 0.5 for gyro and 0.1 for joint velocity.
        self.scales[0, 5] = .5*settings["pitch_rate_amplitude_rad_s"]
        self.scales[1, [16, 18]] = .1*settings["leg_common_amplitude_rad_s"]
        self.scales[2, [17, 19]] = .1*settings["leg_common_amplitude_rad_s"]

    def __call__(self, obs):
        lower, upper = self.band_hz
        frequency = lower+(upper-lower)*torch.rand((len(obs), 1, 1), device=obs.device)
        phase = 2*math.pi*torch.rand((len(obs), 1, 3), device=obs.device)
        wave = torch.sin(phase+2*math.pi*frequency*self.history_time_s[None, :, None])
        return obs+(wave@self.scales).flatten(1)


def temporal_indices(mask, dones):
    """Return current-row indices whose predecessor is quiet and in the same episode."""
    pairs = mask[1:] & mask[:-1] & ~dones[:-1].reshape_as(mask[:-1]).bool()
    return pairs.flatten().nonzero().flatten()+mask.shape[1]
