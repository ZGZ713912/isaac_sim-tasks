"""V100 ToF zone geometry, transport latency and motion compensation."""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch


TOF_FILE = Path(__file__).resolve().parents[3]/"contracts/wheelbipe_tof_v100.json"
TOF = json.loads(TOF_FILE.read_text())
TOF_SHAPE = TOF["rows"], TOF["columns"]


@dataclass(frozen=True)
class ToFConfig:
    pitch_down_deg: float = TOF["pitch_down_deg"]
    position_m = tuple(TOF["position_m"])
    near_m, far_m = TOF["radial_range_m"]
    rate_hz = TOF["sample_hz"]
    delay_s = TOF["transport_delay_s"]
    max_age_s = delay_s+TOF["max_additional_frame_age_s"]
    noise_m = TOF["additive_uniform_error_m"]
    history_frames = TOF["history_frames"]
    height, width = TOF_SHAPE

    def __post_init__(self):
        if not -10. <= self.pitch_down_deg <= 50.:
            raise ValueError("ToF mounting tilt must be in [-10°, 50°]")

    @property
    def sha256(self):
        return hashlib.sha256(TOF_FILE.read_bytes()+repr(float(self.pitch_down_deg)).encode()).hexdigest()

    @property
    def pinhole_diagonal_fov_deg(self):
        return math.degrees(2.*math.atan(math.hypot(self.horizontal_tan, self.vertical_tan)))

    @property
    def horizontal_tan(self):
        return math.tan(math.radians(TOF["horizontal_fov_deg"]/2.))

    @property
    def vertical_tan(self):
        return math.tan(math.radians(TOF["vertical_fov_deg"]/2.))

    def rays(self):
        """One unit ray per zone, ordered top to bottom and left to right."""
        lateral = (1.-2.*(np.arange(self.width)+.5)/self.width)*self.horizontal_tan
        vertical = (1.-2.*(np.arange(self.height)+.5)/self.height)*self.vertical_tan
        y, z = np.meshgrid(lateral, vertical)
        pitch = math.radians(self.pitch_down_deg)
        aim = np.array([math.cos(pitch), 0., -math.sin(pitch)])
        up = np.array([math.sin(pitch), 0., math.cos(pitch)])
        rays = aim+y[..., None]*np.array([0., 1., 0.])+z[..., None]*up
        return (rays/np.linalg.norm(rays, axis=-1, keepdims=True)).astype(np.float32)


def measured_ranges(radial, cfg, generator):
    error = torch.empty_like(radial).uniform_(-cfg.noise_m, cfg.noise_m, generator=generator)
    noisy = radial+error
    in_range = ((radial >= cfg.near_m) & (radial <= cfg.far_m)
                & (noisy >= cfg.near_m) & (noisy <= cfg.far_m))
    return noisy.masked_fill(~in_range, torch.inf)


class ToFTransport:
    """Hold exposures until their delivery tick, then retain received history."""
    def __init__(self, count, device, policy_hz, cfg):
        delay = cfg.delay_s*policy_hz
        if policy_hz != cfg.rate_hz or not delay.is_integer():
            raise ValueError("The ToF transport needs integer delays at its 50 Hz sampling rate")
        self.delay = int(delay)
        self.capacity = self.delay+1
        self.period_s = 1./policy_hz
        shape = (count, cfg.height, cfg.width)
        self._depth = torch.full((self.capacity, *shape), torch.inf, device=device)
        # Pose stores encoder/IMU x, y, heading, support height and gravity.
        self._pose = torch.zeros((self.capacity, count, 7), device=device)
        # Simulator exposure pose is used exclusively for the viewport.
        self._view_pose = torch.zeros((self.capacity, count, 7), device=device)
        self._available = torch.zeros((self.capacity, count), dtype=torch.bool, device=device)
        self._stamps = [None]*self.capacity
        self.history = torch.full((count, cfg.history_frames, *shape[1:]), torch.inf, device=device)
        self.pose_history = torch.zeros((count, cfg.history_frames, 7), device=device)
        self.history_ticks = torch.full((count, cfg.history_frames), -1, dtype=torch.long, device=device)
        self.view_pose = torch.zeros((count, 7), device=device)
        self.newest = torch.full((count,), -1, dtype=torch.long, device=device)
        self.received = torch.zeros_like(self.newest)
        self.total_received = torch.zeros_like(self.received)
        self.first_delivery = self.newest.clone()
        self.last_tick = None

    def reset(self, ids):
        self._available[:, ids] = False
        self.history[ids] = torch.inf
        self.pose_history[ids] = 0.
        self.history_ticks[ids] = -1
        self.view_pose[ids] = 0.
        self.newest[ids] = -1
        self.received[ids] = 0

    def sample(self, tick, depth, pose, view_pose, available):
        if self.last_tick is not None and tick <= self.last_tick:
            raise ValueError("ToF exposures require strictly increasing policy ticks")
        self.last_tick = tick
        idx = tick % self.capacity
        self._depth[idx].copy_(depth)
        self._pose[idx].copy_(pose)
        self._view_pose[idx].copy_(view_pose)
        self._available[idx].copy_(available)
        self._stamps[idx] = tick

        due = tick-self.delay
        slot = due % self.capacity
        if self._stamps[slot] != due:
            return
        valid = self._available[slot]
        self.history = torch.where(valid[:, None, None, None],
                                   torch.cat((self._depth[slot, :, None], self.history[:, :-1]), 1),
                                   self.history)
        self.pose_history = torch.where(valid[:, None, None],
                                        torch.cat((self._pose[slot, :, None], self.pose_history[:, :-1]), 1),
                                        self.pose_history)
        self.view_pose = torch.where(valid[:, None], self._view_pose[slot], self.view_pose)
        self.history_ticks = torch.where(valid[:, None],
            torch.cat((torch.full_like(self.history_ticks[:, :1], due), self.history_ticks[:, :-1]), 1),
            self.history_ticks)
        self.newest = torch.where(valid, due, self.newest)
        self.first_delivery = torch.where(valid & (self.first_delivery < 0), tick, self.first_delivery)
        self.received += valid.long()
        self.total_received += valid.long()

    def age(self, tick):
        return torch.where(self.newest >= 0, (tick-self.newest).float()*self.period_s, torch.inf)


def leveled_axes(gravity):
    """Body-frame unit vectors for horizontal forward, left and vertical up."""
    up = -gravity/gravity.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    forward = gravity.new_tensor([1., 0., 0.])-up*up[..., :1]
    forward = forward/forward.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    left = torch.linalg.cross(up, forward)
    return torch.stack((forward, left, up), dim=-2)


def rolling_twist(geometry, gravity, gyro, hip_axes, wheel_axes, leg_rates, wheel_rates, radius):
    """Estimate planar body motion from the no-slip wheel contact equations."""
    centers = geometry["wheel_body_m"]
    center_rates = geometry["wheel_body_velocity_m_s"]
    down = gravity[:, None]-(gravity[:, None]*wheel_axes).sum(-1, keepdim=True)*wheel_axes
    contact = radius[None, :, None]*down/down.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    knee_rates = geometry["knee_rate_deg_s"].deg2rad()*leg_rates.new_tensor([1., -1.])
    spin = hip_axes*(leg_rates[:, (0, 2)]+knee_rates+wheel_rates)[..., None]
    velocity = (-torch.linalg.cross(gyro[:, None], centers+contact)-center_rates
                -torch.linalg.cross(spin, contact)).mean(dim=1)
    basis = leveled_axes(gravity)
    horizontal = (basis[:, :2]*velocity[:, None]).sum(-1)
    yaw_rate = (basis[:, 2]*gyro).sum(-1, keepdim=True)
    return torch.cat((horizontal, yaw_rate), dim=-1)


def rotate_planar(vector, angle):
    x, y = vector.unbind(-1)
    cosine = angle.cos()
    sine = angle.sin()
    return torch.stack((cosine*x-sine*y, sine*x+cosine*y), dim=-1)


def register_tof_points(history, rays, lens, exposure, odom, gravity):
    """Project received rays from exposure attitudes into the present heading frame."""
    valid = torch.isfinite(history)
    points = history.masked_fill(~valid, 0.)[..., None]*rays + lens
    basis = leveled_axes(exposure[..., 4:7])
    points = torch.einsum("bhij,bhrcj->bhrci", basis, points)
    xy_at_capture = rotate_planar(points[..., :2], exposure[..., 2, None, None])
    offset = (exposure[..., :2]-odom[:, None, :2])[:, :, None, None]
    xy = rotate_planar(xy_at_capture+offset, -odom[:, None, None, None, 2])
    lens_xy = (leveled_axes(gravity)[:, :2]*lens).sum(-1)
    xy = xy - lens_xy[:, None, None, None, :]
    z = points[..., 2]+exposure[..., 3, None, None]
    return xy, z, valid
