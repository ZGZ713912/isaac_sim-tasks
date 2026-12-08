"""V100 terrain geometry and feed-forward actor observation contract."""
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .tof_array import TOF_SHAPE


SPEC_FILE = Path(__file__).resolve().parents[3]/"contracts/wheelbipe_tof_locomotion_v100.json"
SPEC = json.loads(SPEC_FILE.read_text())
TERRAINS = tuple(SPEC["terrain"])
FRAMES = SPEC["history_frames"]
PROPRIO_DIM = 175
CHANNELS = 5  # Radial range, return validity, registered x/y and exposure-relative elevation.
FRAME_META = 2  # Age in seconds, usable slot mask.
TOF_FRAME_DIM = CHANNELS*math.prod(TOF_SHAPE)+FRAME_META
ACTOR_DIM = PROPRIO_DIM+FRAMES*TOF_FRAME_DIM
CRITIC_DIM = 78+len(TERRAINS)+9


@dataclass(frozen=True)
class Surface:
    kind: str
    difficulty: float

    @property
    def rise(self):
        if self.kind.startswith("slope_"):
            return SPEC["ramp_length_m"]*math.tan(math.radians(self.difficulty))
        return self.difficulty

    def profile(self):
        """Top outline in local x/z, including the two faces of a finite deck."""
        length, deck = SPEC["ramp_length_m"], SPEC["deck_depth_m"]
        h = self.rise
        return {
            "flat": ((-13., 0.), (4., 0.)),
            "slope_up": ((-13., 0.), (0., 0.), (length, h), (4., h)),
            "slope_down": ((-13., 0.), (-4., 0.), (-4., h), (0., h), (length, 0.), (4., 0.)),
            "step_down": ((-13., 0.), (-4., 0.), (-4., h), (0., h), (0., 0.), (4., 0.)),
            "step_up": ((-13., 0.), (0., 0.), (0., h), (deck, h), (deck, 0.), (4., 0.)),
        }[self.kind]


def surface_mesh(surface, *, include_floor=True):
    """Share the terrain outline between PhysX and ToF ray intersections."""
    half = SPEC["terrain_width_m"]/2.
    profile = surface.profile()
    vertices = [(x, y, z) for x, z in profile for y in (-half, half)]
    faces = []
    for i, ((x0, z0), (x1, z1)) in enumerate(zip(profile, profile[1:])):
        a, b = 2*i, 2*i+1
        if include_floor or z0 > 0. or z1 > 0.:
            faces.extend(((a, a+2, b), (a+2, b+2, b)))
        if x0 != x1 and (z0 > 0. or z1 > 0.):
            base = len(vertices)
            vertices.extend(((x0, -half, 0.), (x1, -half, 0.), (x0, half, 0.), (x1, half, 0.)))
            if z0 > 0.:
                faces.extend(((a, base, a+2), (b, b+2, base+2)))
            if z1 > 0.:
                faces.extend(((base, base+1, a+2), (base+2, b+2, base+3)))
    if include_floor:
        for lo, hi in ((-3., -half), (half, 3.)):
            a = len(vertices)
            vertices.extend(((-13., lo, 0.), (4., lo, 0.), (-13., hi, 0.), (4., hi, 0.)))
            faces.extend(((a, a+1, a+2), (a+1, a+3, a+2)))
    return np.asarray(vertices, dtype=np.float32), np.asarray(faces, dtype=np.int32).reshape(-1, 3)


def sensor_observation(ranges, xy, z, exposure_ticks, tick, cfg):
    age = (tick-exposure_ticks)* (1./cfg.rate_hz)
    age_limit = cfg.max_age_s+torch.arange(FRAMES, device=ranges.device)/cfg.rate_hz
    slot = (exposure_ticks >= 0) & (age < age_limit-1e-5)
    valid = ranges.isfinite() & slot[..., None, None]
    features = torch.stack((ranges/cfg.far_m, valid.float(), xy[..., 0]/cfg.far_m,
                            xy[..., 1]/cfg.far_m, z/.5), dim=2)
    features = features.masked_fill(~valid[:, :, None], 0.).clamp(-2., 2.)
    return torch.cat((features.flatten(2), age.masked_fill(~slot, 0.)[..., None],
                      slot.float()[..., None]), dim=-1).flatten(1)


class TerrainActor(nn.Module):
    def __init__(self, actions=6):
        super().__init__()
        self.spatial = nn.Sequential(nn.Conv2d(CHANNELS, 16, 3, padding=1), nn.SiLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.SiLU(), nn.Flatten(), nn.Linear(512, 64), nn.SiLU())
        self.temporal = nn.Sequential(nn.Conv1d(64+FRAME_META, 32, 3), nn.SiLU(),
            nn.Flatten(), nn.Linear(32*(FRAMES-2), 128), nn.SiLU())
        self.proprio = nn.Sequential(nn.Linear(PROPRIO_DIM, 256), nn.SiLU(), nn.Linear(256, 128), nn.SiLU())
        self.action = nn.Sequential(nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, actions))

    def forward(self, observation):
        frames = observation[:, PROPRIO_DIM:].reshape(-1, FRAMES, TOF_FRAME_DIM)
        grid = frames[..., :-FRAME_META].reshape(-1, CHANNELS, *TOF_SHAPE)
        meta = frames[..., -FRAME_META:]
        encoded = self.spatial(grid).reshape(-1, FRAMES, 64)*meta[..., -1:]
        terrain = self.temporal(torch.cat((encoded, meta), dim=-1).transpose(1, 2))
        return self.action(torch.cat((self.proprio(observation[:, :PROPRIO_DIM]), terrain), dim=-1))
