"""Per-wheel touchdown and sustained deck support for V100 evaluation."""

import json
import math
from pathlib import Path

import torch

LANDING_FILE = Path(__file__).resolve().parents[3]/"contracts/wheelbipe_auto_jump_landing_v100.json"
LANDING = json.loads(LANDING_FILE.read_text())


def tread_margin(centers_xy, extents_xy, depth, width):
    """Minimum setback of each wheel's projected cylinder from the four deck edges."""
    x, y = centers_xy.unbind(-1)
    ex, ey = extents_xy.unbind(-1)
    return torch.minimum(torch.minimum(x-ex, depth-x-ex), width/2.-y.abs()-ey)


class LandingMonitor:
    def __init__(self, count, device, dt, depth, width, margin=None):
        self.depth, self.width = depth, width
        self.margin = LANDING["minimum_tire_to_edge_m"] if margin is None else margin
        self.hold_steps = math.ceil(LANDING["minimum_stable_support_s"]/dt)
        self.force_threshold = LANDING["minimum_wheel_force_z_n"]
        self.surface_tol = LANDING["touchdown_surface_tolerance_m"]
        self.crossing_clearance = LANDING["minimum_wheel_bottom_at_crossing_m"]
        shape = (count, 2)
        self.first_touchdown_s = torch.full(shape, torch.nan, device=device)
        self.first_touchdown_x = torch.full_like(self.first_touchdown_s, torch.nan)
        self.first_touchdown_y = torch.full_like(self.first_touchdown_s, torch.nan)
        self.first_touchdown_margin = torch.full_like(self.first_touchdown_s, torch.nan)
        self.first_touchdown_z_error = torch.full_like(self.first_touchdown_s, torch.nan)
        self.first_touchdown_deck = torch.zeros(shape, dtype=torch.bool, device=device)
        self.clearance = torch.full_like(self.first_touchdown_s, torch.nan)
        self.prev_x = torch.full_like(self.clearance, torch.nan)
        self.prev_z = torch.zeros_like(self.clearance)
        self.hold = torch.zeros(count, dtype=torch.int32, device=device)
        self.stable_s = torch.full((count,), torch.nan, device=device)
        self.stable_x = torch.full_like(self.stable_s, torch.nan)
        self.stable_on_deck = torch.zeros(count, dtype=torch.bool, device=device)
        self.interior_hold = torch.zeros_like(self.hold)
        self.stable_inside = torch.zeros_like(self.stable_on_deck)

    def reset(self, ids):
        for name in ("first_touchdown_s", "first_touchdown_x", "first_touchdown_y", "first_touchdown_margin",
                     "first_touchdown_z_error", "clearance", "prev_x", "stable_s", "stable_x"):
            getattr(self, name)[ids] = torch.nan
        for name in ("first_touchdown_deck", "prev_z", "hold", "stable_on_deck", "interior_hold", "stable_inside"):
            getattr(self, name)[ids] = 0

    def observe(self, *, age, active, airborne, wheel_xy, extent_xy, height_error, force_z, calm):
        x = wheel_xy[..., 0]
        active_wheels = active[:, None]
        crossing = (active_wheels & torch.isnan(self.clearance) & (self.prev_x < 0.) & (x >= 0.))
        interpolation = (-self.prev_x/(x-self.prev_x).clamp_min(1e-6)).clamp(0., 1.)
        self.clearance = torch.where(crossing, torch.lerp(self.prev_z, height_error, interpolation), self.clearance)
        self.prev_x = torch.where(active_wheels, x, self.prev_x)
        self.prev_z = torch.where(active_wheels, height_error, self.prev_z)

        margin = tread_margin(wheel_xy, extent_xy, self.depth, self.width)
        supported = (active & airborne)[:, None] & (force_z > self.force_threshold)
        on_deck = (height_error.abs() < self.surface_tol) & (x >= 0.) & (x <= self.depth)
        on_deck &= wheel_xy[..., 1].abs() <= self.width/2.
        first = supported & torch.isnan(self.first_touchdown_s)
        self.first_touchdown_s = torch.where(first, age[:, None], self.first_touchdown_s)
        self.first_touchdown_x = torch.where(first, x, self.first_touchdown_x)
        self.first_touchdown_y = torch.where(first, wheel_xy[..., 1], self.first_touchdown_y)
        self.first_touchdown_margin = torch.where(first, margin, self.first_touchdown_margin)
        self.first_touchdown_z_error = torch.where(first, height_error, self.first_touchdown_z_error)
        self.first_touchdown_deck |= first & on_deck

        # Legacy-style stable support remains a diagnostic. The touchdown
        # margin is latched independently so rolling forward cannot repair it.
        in_bounds = ((x >= .015) & (x < self.depth-.03)
                     & (wheel_xy[..., 1].abs() < self.width/2.-.035))
        stable = (supported & on_deck & in_bounds).all(-1) & calm
        new_stable = stable & torch.isnan(self.stable_s)
        self.stable_s = torch.where(new_stable, age, self.stable_s)
        self.stable_x = torch.where(new_stable, x.mean(-1), self.stable_x)
        self.hold = torch.where(stable, self.hold+1, 0)
        self.stable_on_deck |= self.hold >= self.hold_steps
        interior = stable & (margin >= self.margin).all(-1)
        self.interior_hold = torch.where(interior, self.interior_hold+1, 0)
        self.stable_inside |= self.interior_hold >= self.hold_steps

    @property
    def safe_touchdown(self):
        return (self.first_touchdown_deck & (self.first_touchdown_margin >= self.margin)).all(-1)

    @property
    def clears_edge(self):
        return (self.clearance >= self.crossing_clearance).all(-1)
