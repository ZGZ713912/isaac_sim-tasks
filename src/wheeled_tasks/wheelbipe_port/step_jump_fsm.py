"""Infer a traversable leading edge and issue a single jump request from onboard measurements."""
import math

import torch

from .terrain_perception import SPEC


def estimate_step(xy, z, valid):
    """Fit x = distance + slope*y to riser echoes and reject taller planar faces."""
    x, y = xy.flatten(1, -2).unbind(-1)
    z, valid = z.flatten(1), valid.flatten(1)
    elevated = valid & (x > .04) & (x < 1.55) & (y.abs() < .55) & (z > .045) & (z < .29)
    nearest = x.masked_fill(~elevated, torch.inf).amin(-1, keepdim=True)
    face = elevated & (x < nearest+.33)
    for _ in range(2):
        count = face.sum(-1, keepdim=True).clamp_min(1)
        mx = x.masked_fill(~face, 0.).sum(-1, keepdim=True)/count
        my = y.masked_fill(~face, 0.).sum(-1, keepdim=True)/count
        dy = (y-my).masked_fill(~face, 0.)
        slope = (dy*(x-mx)).sum(-1, keepdim=True)/dy.square().sum(-1, keepdim=True).clamp_min(1e-5)
        distance = mx-slope*my
        residual = x-distance-slope*y
        face &= residual.abs() < .055
    bottom = z.masked_fill(~face, torch.inf).amin(-1)
    top = z.masked_fill(~face, -torch.inf).amax(-1)
    left = torch.where(face, y, -torch.inf).amax(-1)
    right = torch.where(face, y, torch.inf).amin(-1)
    tall_face = (valid & (residual.abs() < .055) & (y.abs() < .55) & (z > .26)).any(-1)
    # Adjacent zones can skip the top entirely at this resolution and mounting angle.
    # Require vertical spread on the same plane and lateral coverage instead.
    visible = ((face.sum(-1) >= 5) & (top-bottom > .055) & (top >= .12) & (top <= .255)
               & (left > .16) & (right < -.16) & ~tall_face & (slope[:, 0].abs() < .65))
    return visible, distance[:, 0], -slope[:, 0].atan(), top.masked_fill(~visible, 0.)


class StepJumpFSM:
    def __init__(self, count, device, dt):
        self.dt = dt
        self.cfg = SPEC["step_jump"]
        self.last_frame = torch.full((count,), -1, device=device, dtype=torch.long)
        self.confirmations = torch.zeros_like(self.last_frame)
        self.fired = torch.zeros_like(self.last_frame, dtype=torch.bool)
        self.request_age = torch.zeros(count, device=device)
        self.request_rise = torch.zeros_like(self.request_age)
        self.yaw = torch.zeros_like(self.request_age)
        self.speed_scale = torch.ones_like(self.yaw)
        self.slots = torch.zeros((count, 7), device=device)

    def reset(self, ids):
        self.last_frame[ids] = -1
        self.confirmations[ids] = 0
        self.fired[ids] = False
        self.request_age[ids] = 0.
        self.request_rise[ids] = 0.
        self.yaw[ids] = 0.
        self.speed_scale[ids] = 1.
        self.slots[ids] = 0.

    def update(self, *, visible, distance, angle, rise, frame, speed, gyro, command, upright):
        fresh = (frame >= 0) & (frame != self.last_frame)
        self.last_frame.copy_(frame)
        candidate = visible & upright & (command > 0.) & ~self.fired
        self.confirmations = torch.where(candidate, self.confirmations+fresh.long(), 0)
        align = candidate & (self.confirmations >= self.cfg["confirm_frames"])
        aligned = align & (angle.abs() <= math.radians(self.cfg["alignment_deg"]))
        aligned &= gyro.abs() < self.cfg["max_yaw_rate_rad_s"]
        speed_ok = (speed >= self.cfg["minimum_speed_m_s"]) & (speed <= self.cfg["maximum_speed_m_s"])
        target = self.cfg["request_offset_m"]+self.cfg["request_lead_s"]*speed
        fire = aligned & speed_ok & ((distance-target).abs() <= self.cfg["request_window_m"])
        self.request_age += self.fired.float()*self.dt
        self.request_rise.copy_(torch.where(fire, rise, self.request_rise))
        self.fired |= fire
        active = self.fired & (self.request_age < self.cfg["request_duration_s"])
        near = align & (distance < target-self.cfg["request_window_m"]) & ~self.fired
        turning = align & ~aligned & ~self.fired
        self.yaw.copy_(torch.where(align & ~self.fired, (2.*angle).clamp(-.6, .6), 0.))
        self.speed_scale.copy_(torch.where(near, 0., torch.where(turning, .65, 1.)))
        self.slots.copy_(torch.stack((~align & ~active, turning, aligned & ~self.fired,
            near, active, torch.where(active, self.request_rise, torch.where(align, rise, 0.)),
            torch.where(active, self.request_age, 0.)), -1))
        return fire
