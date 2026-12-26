"""Terrain geometry helpers, position hold, balls, and low-crouch standup observers."""
from __future__ import annotations

import math

import torch


STEP_DOWN_SUPPORT_TERMS = ("step_down_body_height", "step_down_leg_reach", "step_down_vertical_speed")


def roll_pitch_deg(gravity):
    return (torch.rad2deg(torch.atan2(gravity[:, 1], -gravity[:, 2])),
            torch.rad2deg(torch.atan2(-gravity[:, 0], -gravity[:, 2])))


def deadband_square(angle, deadband, scale, clamp):
    return ((angle.abs()-deadband).clamp_min(0.)/scale).square().clamp_max(clamp)


def level_costs(roll, pitch, settings, valid):
    return dict(level_roll=valid*deadband_square(
                    roll, settings["roll_deadband_deg"], settings["roll_scale_deg"], settings["clamp"]),
                level_pitch=valid*deadband_square(
                    pitch, settings["pitch_deadband_deg"], settings["pitch_scale_deg"], settings["clamp"]))


def slope_geometry(angle, yaw, cfg):
    """Top normal, scalar-first quaternion and centre, in the terrain frame."""
    st, ct, sy, cy = angle.sin(), angle.cos(), yaw.sin(), yaw.cos()
    normal = torch.stack((st*cy, st*sy, ct), -1)
    quat = torch.stack(((yaw/2).cos()*(angle/2).cos(), -(yaw/2).sin()*(angle/2).sin(),
                       (yaw/2).cos()*(angle/2).sin(), (yaw/2).sin()*(angle/2).cos()), -1)
    z0 = cfg["box_length_m"]/2*st+cfg["edge_clearance_m"]
    center = -normal*cfg["box_thickness_m"]/2
    center[..., 2] += z0
    return normal, quat, center


def slope_height(xy, angle, yaw, cfg):
    shape = (-1,)+(1,)*(xy.dim()-2)
    a, y = angle.reshape(shape), yaw.reshape(shape)
    u = xy[..., 0]*y.cos()+xy[..., 1]*y.sin()
    v = -xy[..., 0]*y.sin()+xy[..., 1]*y.cos()
    z0 = cfg["box_length_m"]/2*a.sin()+cfg["edge_clearance_m"]
    inside = (u.abs() <= cfg["box_length_m"]/2*a.cos()) & (v.abs() <= cfg["box_width_m"]/2)
    return torch.where(inside, z0-a.tan()*u, 0.)


def slope_leg_lengths(height, angle, slope_yaw, robot_yaw):
    side_y = torch.tensor([.218, -.219], device=height.device, dtype=height.dtype)
    side_h = -side_y*angle.tan()[:, None]*(slope_yaw-robot_yaw).sin()[:, None]
    return (height[:, None]-.06-side_h).clamp(.17, .37)


class PositionHold:
    def __init__(self, schedule):
        self.s, self.spec = schedule, schedule.spec["position_hold"]
        z = schedule.height
        self.anchor = torch.zeros(len(z), 2, device=z.device)
        self.jump_anchor = torch.zeros_like(self.anchor)
        for name in ("clock", "radius", "radius_max"):
            setattr(self, name, torch.zeros_like(z))
        for name in ("valid", "prev_zero", "jump_captured"):
            setattr(self, name, torch.zeros_like(z, dtype=torch.bool))
        self.scale = torch.zeros_like(z)
        for name in self.spec["lanes"]:
            self.scale[schedule.mask(name)] = self.spec["lane_scale"][name]

    def reset(self, ids):
        for name in ("anchor", "jump_anchor", "clock", "radius", "radius_max", "valid", "prev_zero", "jump_captured"):
            getattr(self, name)[ids] = 0

    def update(self, xy, command, dt, *, blocked=None, request=None, jump_return=None, immediate=None):
        empty = torch.zeros_like(self.valid)
        blocked = empty if blocked is None else blocked
        request = empty if request is None else request
        jump_return = empty if jump_return is None else jump_return
        immediate = empty if immediate is None else immediate
        capture = request & ~self.jump_captured
        self.jump_anchor.copy_(torch.where(capture[:, None], xy, self.jump_anchor))
        self.jump_captured |= request
        zero = (command[:, :2].abs().amax(-1) < 1e-6) & (self.scale > 0.) & ~blocked
        new = zero & ~self.prev_zero
        self.valid &= zero & ~new
        self.clock = torch.where(zero, torch.where(new, 0., self.clock)+dt, 0.)
        ready = zero & ~self.valid & ((self.clock >= self.spec["settle_s"]-1e-7) | immediate)
        # A settled in-place jump is measured against its request location,
        # rather than silently accepting the new landing location as zero drift.
        ready |= zero & jump_return & self.jump_captured & ~self.valid
        target = torch.where((jump_return & self.jump_captured)[:, None], self.jump_anchor, xy)
        self.anchor.copy_(torch.where(ready[:, None], target, self.anchor))
        self.valid |= ready
        self.prev_zero = zero
        self.radius = torch.where(self.valid, (xy-self.anchor).norm(dim=-1), 0.)
        self.radius_max = torch.maximum(self.radius_max, self.radius)

    def reward_terms(self):
        c, d = self.spec, self.radius
        return dict(position_hold=self.scale*self.valid*torch.exp(-(d/c["hold_sigma_m"]).square()),
            position_drift=self.scale*self.valid*deadband_square(d, c["drift_deadband_m"], c["drift_scale_m"], c["drift_clamp"]))



class BallsObserver:
    def __init__(self, schedule):
        self.s, self.cfg = schedule, schedule.spec["balls"]
        z = schedule.height
        for name in ("max_tilt", "max_radius", "slip_sum", "samples"):
            setattr(self, name, torch.zeros_like(z))
        self.anchor = torch.zeros(len(z), 2, device=z.device)
        self.anchor_valid = torch.zeros_like(z, dtype=torch.bool)
        self.success_event = torch.zeros_like(self.anchor_valid)

    def reset(self, ids):
        for value in vars(self).values():
            if isinstance(value, torch.Tensor):
                value[ids] = 0

    def begin_interval(self):
        self.success_event.zero_()

    def observe(self, xy, roll, pitch, slip, *, hold_radius=None):
        lane = self.s.mask("balls") & self.s.terrain.active
        first = lane & ~self.anchor_valid
        self.anchor.copy_(torch.where(first[:, None], xy, self.anchor))
        self.anchor_valid |= lane
        self.max_tilt = torch.maximum(self.max_tilt, torch.maximum(roll.abs(), pitch.abs())*lane)
        radius = (xy-self.anchor).norm(dim=-1) if hold_radius is None else hold_radius
        self.max_radius = torch.maximum(self.max_radius,radius*lane)
        self.slip_sum += slip*lane
        self.samples += lane

    def finish(self, timeout, terminated):
        from wheelleg.curriculum.terrain import STAND, SPIN
        lane, c = self.s.mask("balls") & self.s.terrain.active, self.cfg["success"]
        radius = torch.where(self.s.terrain.mode == STAND, c["stand_radius_m"],
                            torch.where(self.s.terrain.mode == SPIN, c["spin_radius_m"], float("inf")))
        self.success_event = lane & timeout & ~terminated & (self.max_tilt <= c["max_tilt_deg"]) & (self.max_radius <= radius)

    def reward_terms(self, roll, pitch, policy_dt):
        lane = self.s.mask("balls") & self.s.terrain.active
        return dict(balls_level=lane*(deadband_square(roll, 1.5, 2., 25.)+deadband_square(pitch, 1.5, 2., 25.)),
            balls_events=self.success_event*self.cfg["success"]["bonus"]/policy_dt)


class LowCrouchStandupObserver:
    """Episode-level diagnostics for low-crouch in-place stand-up resets."""
    def __init__(self, schedule):
        self.s = schedule
        z = schedule.height
        self.anchor = torch.zeros(len(z), 2, device=z.device)
        self.anchor_valid = torch.zeros(len(z), dtype=torch.bool, device=z.device)
        self.max_drift = torch.zeros_like(z)
        self.max_pitch = torch.zeros_like(z)
        self.settled_height_err = torch.full_like(z, float("inf"))
        self.totals = {
            key: torch.zeros((), device=z.device, dtype=torch.float64)
            for key in ("completed", "success", "terminated", "drift_max_sum", "pitch_max_sum")
        }

    def reset(self, ids):
        self.anchor[ids] = 0.
        self.anchor_valid[ids] = False
        self.max_drift[ids] = 0.
        self.max_pitch[ids] = 0.
        self.settled_height_err[ids] = float("inf")

    def observe(self, age, root_xy, height_err, pitch_deg):
        active = self.s.standup_active
        first = active & ~self.anchor_valid
        self.anchor.copy_(torch.where(first[:, None], root_xy, self.anchor))
        self.anchor_valid |= active
        drift = (root_xy - self.anchor).norm(dim=-1)
        self.max_drift = torch.maximum(self.max_drift, torch.where(active, drift, 0.))
        self.max_pitch = torch.maximum(self.max_pitch, torch.where(active, pitch_deg.abs(), 0.))
        late = active & (age >= 1.0)
        self.settled_height_err = torch.where(late, height_err.abs(), self.settled_height_err)

    def finish(self, timeout, terminated):
        done = (timeout | terminated) & self.s.standup_active
        passed = (done & ~terminated & (self.max_drift <= 0.08)
                  & (self.settled_height_err <= 0.03))
        self.totals["completed"] += done.sum()
        self.totals["success"] += passed.sum()
        self.totals["terminated"] += (done & terminated).sum()
        self.totals["drift_max_sum"] += (self.max_drift * done).sum()
        self.totals["pitch_max_sum"] += (self.max_pitch * done).sum()

    def metrics(self):
        t = self.totals
        denom = t["completed"].clamp_min(1.)
        return {
            "StandupReset/completed_episodes_total": t["completed"],
            "StandupReset/success_fraction": t["success"] / denom,
            "StandupReset/terminated_episodes_total": t["terminated"],
            "StandupReset/drift_max_mean_m": t["drift_max_sum"] / denom,
            "StandupReset/pitch_max_mean_deg": t["pitch_max_sum"] / denom,
        }


