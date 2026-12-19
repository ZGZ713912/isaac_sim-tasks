"""Moving optical frame and a proprioceptive actor with a separately reset visual residual."""
from dataclasses import dataclass
import torch
from torch import nn

from .depth_stair_net import DepthStairObsLayout, StairDepthActorCritic
from .tof_array import rotate_planar, leveled_axes


def axis_rotation(q, xyz):
    x, y, z = xyz
    k = q.new_tensor([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    a = q[:, None, None]
    return torch.eye(3, device=q.device, dtype=q.dtype) + a.sin()*k + (1-a.cos())*(k@k)


def optical_pose(yaw, pitch, zero_lens):
    """V3.2 encoder convention, pitch up positive. Input lens is in B at q=0."""
    p1 = yaw.new_tensor([0., .000871120294, .081496878158])
    p2 = yaw.new_tensor([.000288507117, .000441707624, .096998994296])
    y = axis_rotation(yaw, (0., .0045560572, .9999896211))
    r = y @ axis_rotation(pitch, (0., -.9999896211, .0045560572))
    lens = p1 + y @ p2 + (r @ (zero_lens-p1-p2).unsqueeze(-1)).squeeze(-1)
    return r, lens


def register_frame(radial, rays, lens, exposure, now):
    """Use only estimated odometry, gravity and encoders sampled at exposure."""
    r, p = optical_pose(exposure[:, 7], exposure[:, 8], lens)
    valid = torch.isfinite(radial)
    b = len(radial)
    hits = rays*radial.masked_fill(~valid, 0).reshape(b, -1, 1)
    leveled = (hits @ r.transpose(1, 2) + p[:, None]) @ leveled_axes(exposure[:, 4:7]).transpose(1, 2)
    world = rotate_planar(leveled[..., :2], exposure[:, 2:3]) + exposure[:, None, :2]
    xy = rotate_planar(world - now[:, None, :2], -now[:, 2:3])
    return xy, leveled[..., 2] + exposure[:, 3:4], valid.flatten(1)


@dataclass(frozen=True)
class MemoryLayout(DepthStairObsLayout):
    @property
    def depth_dim(self):
        return super().depth_dim + 2*40*3 + 4  # wheel profiles, sin/cos yaw, pitch, health


class VisualGRU(nn.GRU):
    """Break the sequence during outages in both rollouts and padded PPO replay."""
    def forward(self, x, hx=None):
        out = []
        for step in x.unbind(0):
            _, hx = super().forward(step.unsqueeze(0), hx)
            hx = torch.where(step[None, :, -1:] > 0, hx, torch.zeros_like(hx))
            out.append(hx)
        return torch.cat(out), hx


class ResidualAction(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.base = nn.Sequential(nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 6))
        self.delta = nn.Sequential(nn.Linear(size, 128), nn.SiLU(), nn.Linear(128, 6), nn.Tanh())
        nn.init.zeros_(self.delta[-2].weight)
        nn.init.zeros_(self.delta[-2].bias)

    def forward(self, belief):
        action = self.base(belief[:, :64])
        health = belief[:, 191:192]
        return torch.where(health > 0, action + .45 * health * self.delta(belief), action)


class MemoryActor(StairDepthActorCritic):
    def __init__(self, layout, **kwargs):
        super().__init__(layout, **kwargs)
        self.tracks = nn.Sequential(nn.Linear(120, 64), nn.SiLU(), nn.Linear(64, 32))
        self.visual = nn.Sequential(nn.Linear(128+64+3, 127), nn.LayerNorm(127), nn.SiLU())
        self.gru = VisualGRU(192, self.gru_hidden_dim)
        self.actor_head = ResidualAction(192+self.gru_hidden_dim)

    def _encode_step(self, obs, *, update_norm):
        p_raw = obs[:, :self.layout.proprio_dim]
        p = self.proprio_norm(p_raw, update=update_norm) if self.normalize_proprio else p_raw
        state = self.proprio_enc(p)
        ext = obs[:, self.layout.proprio_dim:]
        ok = torch.isfinite(ext).all(1, keepdim=True) & (ext[:, -1:] > 0)
        ext = torch.where(ok, ext, torch.zeros_like(ext))
        depth = self.depth_cnn(ext[:, :-244])
        if self.gate is not None:
            depth, gate = self.gate(state, depth)
            self.last_gate_mean = float(gate.detach().mean())
        left, right = self.tracks(ext[:, -244:-4].reshape(-1, 2, 120)).unbind(1)
        visual = self.visual(torch.cat((depth, left+right, left-right, ext[:, -4:-1]), 1))
        return torch.cat((state, visual, ext[:, -1:].clamp(0, 1)), 1)


def tunnel_profile(spec, *, span_m, lip_start_m, lip_end_m, grade=0.):
    """Course geometry only. No guessed width or landing surface in training."""
    top = spec["base_m"] + spec["lip_m"]
    if abs(top - spec["top_m"]) > 1.e-7 or not 0 <= lip_start_m < lip_end_m <= span_m:
        raise ValueError("Check the tunnel lip and span")
    profile = [(0., 0.)]
    if lip_start_m > 0:
        profile.extend([(0., spec["base_m"]), (lip_start_m, spec["base_m"])])
    profile.extend([(lip_start_m, top), (lip_end_m, top)])
    if lip_end_m < span_m:
        profile.extend([(lip_end_m, spec["base_m"]), (span_m, spec["base_m"])])
    profile.append((span_m, 0.))
    return tuple((x, z + grade*x) for x, z in profile)
