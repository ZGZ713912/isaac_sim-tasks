"""Independent V100 perception contract and one-shot request state."""
from dataclasses import dataclass
import json
import math
from pathlib import Path

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[3]
CONTRACT_FILE = ROOT / "contracts/wheelbipe_auto_jump_v100.json"
CONTRACT = json.loads(CONTRACT_FILE.read_text())
ROWS, COLS = CONTRACT["raster_rows"], CONTRACT["raster_columns"]
HISTORY = CONTRACT["depth_history_frames"]
FIELDS = CONTRACT["proprioception_fields"]
STANDING = CONTRACT["standing_height_m"]
MAX_DEPTH_AGE_S = .040


@dataclass(frozen=True)
class Approach:
    surface: str = "up"
    speed: float = .5
    request_distance: float = .27
    start_distance: float = .85
    rise: float = CONTRACT["test_step_m"]
    yaw_deg: float = 0.
    lateral_m: float = 0.
    apex: float = CONTRACT["requested_apex_m"]
    crossing_speed: float | None = None
    crossing_start_s: float = .28
    approach_height: float = STANDING
    jump_clock_lead_s: float = 0.

    @property
    def terrain_height(self):
        return {"up": self.rise, "flat": 0., "down": -self.rise,
                "wall": .65, "bump": .045, "tall": .32}[self.surface]


def obstacle(case):
    """Environment-local centre and extent shared by PhysX and the camera."""
    if case.surface == "flat":
        return None
    rise = abs(case.terrain_height)
    depth = {"down": 3.2, "wall": .12, "bump": .22}.get(case.surface, CONTRACT["platform_depth_m"])
    x = -depth/2. if case.surface == "down" else depth/2.
    return (x, 0., rise/2.), (depth, CONTRACT["platform_width_m"], rise)


def support_geometry(gravity, wheel_centers, wheel_velocity, gyro, wheel_radius):
    """Grounded estimate from IMU vertical and encoder-derived wheel centres."""
    gravity = gravity / gravity.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    heights = (gravity[:, None] * wheel_centers).sum(-1) + wheel_radius
    rates = wheel_velocity + torch.linalg.cross(gyro[:, None].expand_as(wheel_centers), wheel_centers)
    height_rate = (gravity[:, None] * rates).sum(-1).mean(-1)
    return gravity, heights, height_rate


def riser_coordinates(images, state):
    """Metric distance cue from the currently observed, raised centre pixels."""
    midpoint = COLS // 2
    middle = images[:, :, :, midpoint-6:midpoint+6]
    z = .25*middle[:, 3]
    x = .5*middle[:, 2]
    selected = (middle[:, 1] > .5) & (z >= .085) & (z <= .235) & (x >= .065)
    gravity = state[:, 4:7]
    lens_height = state[:, 2] - (gravity*gravity.new_tensor([.267, 0., -.123])).sum(-1)
    horizontal = (x + gravity[:, 0, None, None]*(z-lens_height[:, None, None])) / (
        1.-gravity[:, 0, None, None].square()).clamp_min(.01).sqrt()
    count = selected.sum((1, 2))
    mean = (horizontal*selected).sum((1, 2))/count.clamp_min(1)
    return mean, count


class TerrainTriggerNet(nn.Module):
    """Depth/mask images with point-grid features fused with encoder/IMU values."""
    def __init__(self):
        super().__init__()
        # Each frame carries radial depth, valid mask, forward X and support-relative Z.
        self.image = nn.Sequential(nn.Conv2d(4 * HISTORY, 16, 5, stride=2, padding=2), nn.SiLU(),
                                   nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.SiLU(),
                                   nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.SiLU(),
                                   nn.AdaptiveAvgPool2d((4, 3)), nn.Flatten())
        self.fusion = nn.Sequential(nn.Linear(32 * 4 * 3 + len(FIELDS)+2, 64), nn.SiLU(),
                                    nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 3))
        self.register_buffer("state_offset", torch.tensor([0., 0., STANDING, 0., 0., 0., -1.,
                                                           0., 0., 0., 0., 0., 0., 0., 0., 0.]))
        self.register_buffer("state_scale", torch.tensor([2., 2., 10., 3., 6., 6., 3.,
                                                          2., 2., 2., 10., 10., 15., 2., 2., 30.]))

    def forward(self, images, state):
        distance, count = riser_coordinates(images, state)
        state = (state - self.state_offset) * self.state_scale
        cue = torch.stack((distance*2., count.float()/240.), dim=-1)
        output = self.fusion(torch.cat((self.image(images), state, cue), dim=-1))
        corrected = distance + .025*output[:, 1].tanh()
        return output[:, 0], corrected, output[:, 2]


class JumpLatch:
    """A single request on a fresh, confident transition while the vehicle approaches."""
    def __init__(self, count, device):
        self.fired = torch.zeros(count, device=device, dtype=torch.bool)
        self.confirmations = torch.zeros(count, device=device, dtype=torch.int32)

    def reset(self, ids):
        self.fired[ids] = False
        self.confirmations[ids] = 0

    def update(self, probability, timing, distance, state, valid, ready, window):
        speed = state[:, :2].mean(-1)
        low, high = window["approach_speed_m_s"]
        allowed = (valid & ready & ~self.fired & torch.isfinite(state).all(-1)
                   & (state[:, -1] < MAX_DEPTH_AGE_S) & (speed > .12) & (state[:, 13] > .15)
                   & (state[:, 4:6].norm(dim=-1) < .18) & (state[:, 9].abs() < .6)
                   & (state[:, 2] >= .26) & (state[:, 2] <= .38)
                   & (state[:, 13] >= low-1e-5) & (state[:, 13] <= high+1e-5))
        target = timing_target(state[:, 13], window)
        distance = current_distance(distance, state)
        candidate = (allowed & (probability >= window["confidence"]) & (timing >= window["timing_probability"])
                     & (distance >= target-window["late_margin_m"])
                     & (distance <= target+window["early_margin_m"]))
        return self._confirm(candidate, window["consecutive_ticks"])

    def _confirm(self, candidate, consecutive_ticks):
        self.confirmations = torch.where(candidate, self.confirmations+1, 0)
        fire = candidate & (self.confirmations >= consecutive_ticks)
        self.fired |= fire
        return fire


def timing_target(command, window):
    origin, slope = window["target_distance_m"], window["distance_per_m_s"]
    return origin + slope*(command-window["reference_speed_m_s"])


def current_distance(distance, state):
    return distance-state[:, :2].mean(-1)*state[:, -1]


def advance_depth_history(history, sample, received):
    """Preserve the three most recent received frames across a transport loss."""
    next_frames = torch.cat((sample[:, None], history[:, :-1]), dim=1)
    return torch.where(received[:, None, None, None], next_frames, history)


def validate_window(window):
    low, high = window["approach_speed_m_s"]
    if not (0.2 <= low <= window["reference_speed_m_s"] <= high <= 2.
            and math.isfinite(window["distance_per_m_s"])
            and all(0.07 < timing_target(speed, window) < .50 for speed in (low, high))
            and all(0. < window[name] <= .08 for name in ("early_margin_m", "late_margin_m"))
            and all(0. < window[name] < 1. for name in ("confidence", "timing_probability"))
            and type(window["consecutive_ticks"]) is int and 1 <= window["consecutive_ticks"] <= 4):
        raise ValueError("Invalid V100 range and request timing window")
    crossing = window.get("crossing_speed_m_s")
    if crossing is not None and not (high <= crossing <= 2. and 0. <= window["crossing_start_s"] <= .5):
        raise ValueError("Invalid V100 crossing speed or start time")
    if not .42 <= window["requested_apex_m"] <= .50:
        raise ValueError("Invalid V24 apex request")
    return window
