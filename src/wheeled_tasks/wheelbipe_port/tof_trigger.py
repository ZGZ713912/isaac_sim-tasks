"""Terrain perception and bounded jump requests for the delayed ToF stream."""
import math

import torch
from torch import nn

from .auto_jump import FIELDS, STANDING, JumpLatch, timing_target
from .auto_jump_landing import LANDING
from .tof_array import TOF, TOF_SHAPE


CHANNELS = 5
NEAR, FAR = TOF["radial_range_m"]
MAX_FRAME_AGE = TOF["transport_delay_s"]+TOF["max_additional_frame_age_s"]


def tof_riser_coordinates(images):
    """Summarize measured raised points inside the two-wheel corridor."""
    x = images[:, 2::CHANNELS]*FAR
    y = images[:, 3::CHANNELS]*FAR
    z = images[:, 4::CHANNELS]*.25
    selected = (images[:, 1::CHANNELS] > .5) & (z >= .07) & (z <= .36) & (y.abs() <= .42)
    selected &= (x > .035) & (x < FAR)
    # The nearest cluster removes elevated deck samples behind the riser.
    nearest = x.masked_fill(~selected, FAR).amin((1, 2, 3))
    selected &= x <= nearest[:, None, None, None]+.065
    count = selected.sum((1, 2, 3))
    distance = (x*selected).sum((1, 2, 3))/count.clamp_min(1)
    height = z.masked_fill(~selected, 0.).amax((1, 2, 3))
    return distance, height, count


class ToFTerrainNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.image = nn.Sequential(
            nn.Conv2d(TOF["history_frames"]*CHANNELS, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.SiLU(), nn.Flatten())
        rows, cols = TOF_SHAPE
        inputs = 32*((rows+1)//2)*((cols+1)//2)+len(FIELDS)+3
        self.fusion = nn.Sequential(nn.Linear(inputs, 64), nn.SiLU(), nn.Linear(64, 32),
                                    nn.SiLU(), nn.Linear(32, 3))
        self.register_buffer("state_center", torch.tensor([0., 0., STANDING, 0., 0., 0., -1.,
                                                            0., 0., 0., 0., 0., 0., 0., 0., TOF["transport_delay_s"]]))
        self.register_buffer("state_scale", torch.tensor([.5, .5, 8., 2., 5., 5., 2.,
                                                           2., 2., 2., 8., 8., 12., .5, 2., 30.]))

    def forward(self, images, state):
        distance, height, count = tof_riser_coordinates(images)
        features = torch.stack((distance/FAR, height/.25, count.float()/48.), dim=-1)
        full = torch.cat((self.image(images), (state-self.state_center)*self.state_scale, features), -1)
        output = self.fusion(full)
        return output[:, 0], distance+.16*output[:, 1].tanh(), .4*output[:, 2].sigmoid()


def validate_tof_window(window):
    low, high = window["approach_speed_m_s"]
    minimum, maximum = LANDING["forward_speed_m_s"]
    crossing = window.get("crossing_speed_m_s")
    if not (minimum <= low <= window["reference_speed_m_s"] <= high <= maximum
            and math.isfinite(window["distance_per_m_s"])
            and all(.04 < timing_target(speed, window) < FAR for speed in (low, high))
            and all(0. < window[key] <= .10 for key in ("early_margin_m", "late_margin_m"))
            and 0. < window["confidence"] < 1.
            and 1 <= window["consecutive_ticks"] <= 3 and type(window["consecutive_ticks"]) is int
            and .42 <= window["requested_apex_m"] <= .65
            and (crossing is None or 0. <= crossing <= maximum)
            and 0. <= window.get("crossing_start_s", 0.) <= .5):
        raise ValueError("Invalid V100 ToF jump timing window")
    return window


class ToFJumpLatch(JumpLatch):
    def update(self, probability, distance, rise, state, valid, ready, window):
        low, high = window["approach_speed_m_s"]
        height_low, height_high = LANDING["step_height_m"]
        forward_command = state[:, 13]
        target = timing_target(forward_command, window)
        allowed = (valid & ready & ~self.fired & torch.isfinite(state).all(-1)
                   & (state[:, -1] < MAX_FRAME_AGE-1e-5) & (state[:, :2].mean(-1) > .12)
                   & (state[:, 4:6].norm(dim=-1) < .18) & (state[:, 9].abs() < .6)
                   & (state[:, 2] >= .26) & (state[:, 2] <= .38)
                   & (forward_command >= low-1e-5) & (forward_command <= high+1e-5))
        candidate = (allowed & (probability >= window["confidence"])
                     & (rise >= height_low-.01) & (rise <= height_high+.01)
                     & (distance >= target-window["late_margin_m"])
                     & (distance <= target+window["early_margin_m"]))
        return self._confirm(candidate, window["consecutive_ticks"])
