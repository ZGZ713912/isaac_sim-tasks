"""Reward-only measurements of chassis ring-down and applied wheel effort."""
from __future__ import annotations

import math

import torch

from wheelleg.rewards.oscillation import band_coefficients

SIGNALS = ("pitch_rad_s", "roll_error_rad", "wheel_common_nm")
REWARD_NAMES = ("chassis_pitch_ringing", "chassis_roll_ringing", "wheel_common_ringing")


def validate_body_ringing(settings, feedback_dt):
    bands = settings["bands_hz"]
    if len(bands) != 2 or bands[0][1] != bands[1][0]:
        raise ValueError("Body ringing requires adjacent low and high bands")
    for lo, hi in bands:
        band_coefficients(lo, hi, feedback_dt)
    for key in ("normalization", "deadband"):
        values = settings[key]
        if len(values) != len(SIGNALS) or any(not math.isfinite(x) or x <= 0. for x in values):
            raise ValueError(f"Invalid body ringing {key}")
    if (not 0. < settings["transition_scale"] <= 1.
            or not all(math.isfinite(settings[k]) and settings[k] > 0.
                       for k in ("command_grace_s", "support_grace_s", "support_memory_s", "min_wheel_force_n"))):
        raise ValueError("Invalid body ringing phase settings")
    weights = settings["reward_weights"]
    if set(weights) != set(REWARD_NAMES) or any(not math.isfinite(w) or w >= 0. for w in weights.values()):
        raise ValueError("Body ringing reward weights must be finite costs")


class BodyRingingObjectives:
    def __init__(self, settings, count, feedback_dt, policy_dt, device):
        validate_body_ringing(settings, feedback_dt)
        self.settings = settings
        self.feedback_per_step = round(policy_dt/feedback_dt)
        self.support_grace = math.ceil(settings["support_grace_s"]/feedback_dt)
        self.support_memory = math.ceil(settings["support_memory_s"]/feedback_dt)
        self.command_grace = math.ceil(settings["command_grace_s"]/policy_dt)
        coefficients = [band_coefficients(lo, hi, feedback_dt) for lo, hi in settings["bands_hz"]]
        self.b, self.a1, self.a2 = torch.tensor(coefficients, device=device).T[:, None, :, None]
        self.normalization = torch.tensor(settings["normalization"], device=device)
        self.deadband = torch.tensor(settings["deadband"], device=device)
        self.anchor = torch.zeros((count, 4), device=device)
        self.tolerance = self.anchor.new_tensor([.005, .005, .01, .003])
        self.command_ticks = torch.zeros(count, dtype=torch.int32, device=device)
        self.support_ticks = torch.zeros_like(self.command_ticks)
        self.contact_ticks_left = torch.zeros_like(self.command_ticks)
        self.support_acquired = torch.zeros_like(self.command_ticks, dtype=torch.bool)
        self.filter_ready = torch.zeros_like(self.command_ticks, dtype=torch.bool)
        self.z1 = torch.zeros((count, len(coefficients), len(SIGNALS)), device=device)
        self.z2 = torch.zeros_like(self.z1)
        self.cost = torch.zeros((count, len(SIGNALS)), device=device)
        self.squares = torch.zeros_like(self.z1)
        self.samples = torch.zeros_like(self.command_ticks)
        self.rollout_squares = self.z1[0].clone()
        self.rollout_samples = torch.zeros((), device=device)

    def reset(self, ids):
        self.command_ticks[ids] = 0
        self.support_ticks[ids] = 0
        self.contact_ticks_left[ids] = 0
        self.support_acquired[ids] = False
        self.filter_ready[ids] = False

    def begin_interval(self, command, height):
        reference = torch.cat((command, height[:, None]), dim=-1)
        same = (self.command_ticks > 0) & ((reference-self.anchor).abs() <= self.tolerance).all(-1)
        self.anchor.copy_(torch.where(same[:, None], self.anchor, reference))
        self.command_ticks.copy_(torch.where(same, (self.command_ticks+1).clamp_max(self.command_grace+1), 1))
        self.cost.zero_()
        self.squares.zero_()
        self.samples.zero_()

    def observe(self, signal, wheel_force_z, ready):
        usable = ready & torch.isfinite(signal).all(-1)
        contact = wheel_force_z >= self.settings["min_wheel_force_n"]
        self.support_acquired.copy_(usable & (self.support_acquired | contact.all(-1)))
        contact_memory = torch.where(contact.any(-1), self.support_memory, (self.contact_ticks_left-1).clamp_min(0))
        self.contact_ticks_left.copy_(torch.where(self.support_acquired, contact_memory, 0))
        recent_support = self.contact_ticks_left > 0
        self.support_ticks.copy_(torch.where(recent_support, (self.support_ticks+1).clamp_max(self.support_grace), 0))
        paid = recent_support & (self.support_ticks >= self.support_grace)
        valid = usable[:, None, None]
        drive = self.b*torch.where(valid, signal[:, None, :], 0.)
        initialized = self.filter_ready[:, None, None] & valid
        output = torch.where(initialized, drive+self.z1, 0.)
        self.z1.copy_(torch.where(initialized, self.z2, -drive)-self.a1*output)
        self.z2.copy_(-drive-self.a2*output)
        self.filter_ready.copy_(usable)

        weight = torch.where(self.command_ticks > self.command_grace, 1., self.settings["transition_scale"])
        scaled = (output.abs()-self.deadband).clamp_min(0.)/self.normalization
        cost = 1.-(1.+scaled.square()).reciprocal()
        self.cost.add_(cost.mean(1)*(weight*paid)[:, None])
        self.squares.add_(output.square()*paid[:, None, None])
        self.samples.add_(paid)

    def reward_terms(self):
        return dict(zip(REWARD_NAMES, (self.cost/self.feedback_per_step).unbind(-1), strict=True))

    def record(self, valid):
        self.rollout_squares.add_(torch.where(valid[:, None, None], self.squares, 0.).sum(0))
        self.rollout_samples.add_(torch.where(valid, self.samples, 0).sum())

    def take_metrics(self):
        count = self.rollout_samples.clone()
        rms = (self.rollout_squares/count.clamp_min(1.)).sqrt()
        self.rollout_squares.zero_()
        self.rollout_samples.zero_()
        metrics = {"BodyRinging/eligible_feedback_samples": count}
        for (low, high), values in zip(self.settings["bands_hz"], rms, strict=True):
            band = f"{low:g}-{high:g}Hz"
            metrics.update({f"BodyRinging/{band}/{signal}_rms": value
                            for signal, value in zip(SIGNALS, values, strict=True)})
        return metrics
