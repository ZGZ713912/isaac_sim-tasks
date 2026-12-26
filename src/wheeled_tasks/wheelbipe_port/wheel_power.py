"""Shared wheel-side M3508 input power, independent of policy and task masks."""
from __future__ import annotations

import math

import torch


def validate_power(cfg):
    def finite(x):
        return type(x) in (int, float) and math.isfinite(x)

    for key in ("referee_w", "change_s", "boost_start_s", "boost_duration_s", "boost_voltage_v"):
        pair = cfg.get(key)
        if (not isinstance(pair, list) or len(pair) != 2 or not all(map(finite, pair))
                or not 0 <= pair[0] <= pair[1]):
            raise ValueError(f"Invalid wheel_power.{key}")
    for key in ("torque_loss", "speed_loss", "mechanical_factor", "idle_power", "budget_fraction", "penalty_scale_w",
                "boost_probability", "penalty_weight"):
        if not finite(cfg.get(key)):
            raise ValueError(f"Invalid wheel_power.{key}")
    if (cfg["referee_w"][0] <= 0 or cfg["torque_loss"] <= 0 or cfg["speed_loss"] < 0
            or cfg["mechanical_factor"] <= 0 or cfg["idle_power"] < 0 or not 0 < cfg["budget_fraction"] <= 1
            or not 0 <= cfg["boost_probability"] <= 1 or cfg["penalty_scale_w"] <= 0
            or cfg["penalty_weight"] >= 0):
        raise ValueError("Invalid wheel power model or penalty")
    ramp = cfg.get("hard_ramp_fraction")
    if (not isinstance(ramp, list) or len(ramp) != 2 or not all(map(finite, ramp))
            or not 0 <= ramp[0] < ramp[1] < 1):
        raise ValueError("Invalid wheel power curriculum")


def constrain(torque, speed, budget, cfg, strength):
    """Project both torques along their common ray. Inputs are [N,2], [N,2], [N]."""
    a = cfg["torque_loss"] * torque.square()
    b = cfg["mechanical_factor"] * torque * speed
    floor = cfg["idle_power"] + cfg["speed_loss"] * speed.square().sum(-1)
    available = (budget * cfg["budget_fraction"] - floor).clamp_min(0.)
    # No cross-wheel regeneration credit: max(0,L)+max(0,R) = max(0,L,R,L+R).
    # Intersect the three quadratic constraints, using stable roots for both signs of b.
    aa = torch.cat((a, a.sum(-1, keepdim=True)), dim=1)
    bb = torch.cat((b, b.sum(-1, keepdim=True)), dim=1)
    room = available[:, None]
    disc = (bb.square() + 4. * aa * room).sqrt()
    root = torch.where(bb >= 0., 2. * room / (bb + disc).clamp_min(1.e-12),
                       (disc - bb) / (2. * aa).clamp_min(1.e-12))
    hard = torch.where(aa + bb <= room, 1., root).amin(1).clamp(0., 1.)
    hard = torch.where(available > 0., hard, 0.)
    scale = hard + (1. - strength) * (1. - hard)
    requested = floor + (a+b).clamp_min(0.).sum(-1)
    valid = torch.isfinite(requested) & torch.isfinite(budget) & (budget >= 0.)
    scale = torch.where(valid, scale, 0.)
    result = torch.where(valid[:, None], torque * scale[:, None], 0.)
    power = floor + scale * (a*scale[:, None]+b).clamp_min(0.).sum(-1)
    return result, requested, power, floor, scale


class WheelPower:
    """Per-environment referee and temporary boost, sampled once per reset."""

    def __init__(self, spec, count, device, dt):
        self.cfg = cfg = spec["wheel_power"]
        validate_power(cfg)
        self.start, self.end = (x * spec["total_updates"] for x in cfg["hard_ramp_fraction"])
        self.dt = dt
        self.age = torch.zeros(count, device=device)
        self.blend = self.age.new_zeros(())
        self.project = self._project
        self.buffer = torch.full_like(self.age, 30.)
        self.referee = torch.empty(count, 2, device=device)
        self.change = torch.empty_like(self.age)
        self.boost_start = torch.empty_like(self.age)
        self.boost_end = torch.empty_like(self.age)
        self.boost_w = torch.empty_like(self.age)
        self.reset(torch.arange(count, device=device))
        self.begin_interval(0, training=False)

    def _project(self, torque, speed, limit, blend):
        return constrain(torque, speed, limit, self.cfg, blend)

    def reset(self, ids):
        cfg = self.cfg
        samples = torch.rand(len(ids), 7, device=self.age.device)

        def draw(key, col):
            lo, hi = cfg[key]
            return lo + (hi-lo)*samples[:, col]

        self.age[ids] = 0.
        self.buffer[ids] = 30.
        self.referee[ids] = draw("referee_w", slice(0, 2))
        self.change[ids] = draw("change_s", 2)
        start = draw("boost_start_s", 3)
        self.boost_start[ids] = start
        self.boost_end[ids] = start + draw("boost_duration_s", 4)
        voltage = draw("boost_voltage_v", 5)
        enabled = samples[:, 6] < cfg["boost_probability"]
        self.boost_w[ids] = 80. * ((voltage - 12.) / .5).clamp(0., 1.) * enabled

    def begin_interval(self, update, *, training):
        self.strength = min(1., max(0., (update-self.start)/(self.end-self.start))) if training else 1.
        self.blend.fill_(self.strength)
        self.cost = torch.zeros_like(self.age)
        self.samples = 0
        self.stats = {}
        self.peak_excess = self.age.new_zeros(())
        self.peak_controllable = self.age.new_zeros(())

    def command(self, torque, speed):
        """Before CAN delay, penalize the original request even under hard limiting."""
        base = torch.where(self.age < self.change, self.referee[:, 0], self.referee[:, 1])
        active = (self.age >= self.boost_start) & (self.age < self.boost_end)
        self.boost = self.boost_w * active
        self.expected = base + self.boost
        self.limit = (self.expected + 15.) * (self.buffer / 30.)
        result, requested, _, _, scale = self.project(torque, speed, self.limit, self.blend)
        self.requested = requested
        self.scale = scale
        excess = (requested - self.limit).clamp_min(0.)
        self.cost += (excess / self.cfg["penalty_scale_w"]).clamp_max(2.).square()
        self.samples += 1
        return result

    def delivered(self, torque, speed):
        """Recheck delayed motor output at current speed, before passive wheel forces."""
        result, _, power, floor, scale = self.project(torque, speed, self.limit, self.blend)
        self.buffer.add_(self.dt * (self.expected - power)).clamp_(0., 30.)
        self.age.add_(self.dt)
        excess = (power - self.limit).clamp_min(0.)
        self.peak_excess = torch.maximum(self.peak_excess, excess.amax())
        controllable = (power - torch.maximum(floor, self.limit)).clamp_min(0.)
        self.peak_controllable = torch.maximum(self.peak_controllable, controllable.amax())
        values = dict(limit_W=self.limit, requested_W=self.requested, delivered_W=power,
                      buffer_J=self.buffer, boost_W=self.boost, excess_W=excess,
                      limited_fraction=((self.scale < 1.) | (scale < 1.)).float(),
                      floor_over_limit_fraction=(floor > self.limit).float())
        for key, value in values.items():
            self.stats[key] = self.stats.get(key, 0.) + value.mean()
        return result

    def logs(self):
        return {"Port/wheel_power/" + key: value / max(1, self.samples)
                for key, value in self.stats.items()} | {
            "Port/wheel_power/hard_fraction": self.strength,
            "Port/wheel_power/peak_excess_W": self.peak_excess,
            "Port/wheel_power/peak_controllable_excess_W": self.peak_controllable,
        }
