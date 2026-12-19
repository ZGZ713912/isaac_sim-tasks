"""Stair-detection Depth CNN + Residual GRU Actor-Critic for V102 (640x480 @ 30 Hz downsampled)."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from .perceptive_networks import ProprioTCN, RunningNormalizer


@dataclass(frozen=True)
class DepthStairObsLayout:
    proprio_frame_dim: int = 35
    proprio_frames: int = 10
    depth_rows: int = 64
    depth_cols: int = 48
    aux_profile_points: int = 32
    aux_vel_dim: int = 3
    aux_edge_dim: int = 4
    aux_contact_dim: int = 2
    base_critic_dim: int = 78
    num_terrains: int = 8
    extra_priv_dim: int = 9
    height_scale_m: float = 0.5

    @property
    def is_recurrent(self) -> bool:
        return True

    @property
    def proprio_dim(self) -> int:
        return self.proprio_frame_dim * self.proprio_frames

    @property
    def depth_dim(self) -> int:
        return self.depth_rows * self.depth_cols + 1  # flattened depth_norm/valid + age_s

    @property
    def actor_dim(self) -> int:
        return self.proprio_dim + self.depth_dim

    @property
    def aux_profile_dim(self) -> int:
        return 2 * self.aux_profile_points

    @property
    def aux_dim(self) -> int:
        return self.aux_profile_dim + self.aux_vel_dim + self.aux_edge_dim + self.aux_contact_dim

    @property
    def critic_dim(self) -> int:
        return self.base_critic_dim + self.num_terrains + self.extra_priv_dim + self.aux_dim


class StairDepthCNN(nn.Module):
    """Multi-scale dilated depth CNN with vertical gradient & row-preserving stair readout.

    Input: flattened `[B, H*W + 1]` where `depth_norm` is in `[0, 1]` (0 = invalid/miss)
    followed by normalized `frame_age`. Internally computes vertical depth gradients
    (highlighting horizontal stair risers/lips) and 2D CoordConv channels.
    """

    def __init__(self, rows: int, cols: int, out_dim: int = 128):
        super().__init__()
        self.rows = rows
        self.cols = cols
        v = torch.linspace(-1.0, 1.0, rows).view(1, 1, rows, 1).expand(1, 1, rows, cols)
        u = torch.linspace(-1.0, 1.0, cols).view(1, 1, 1, cols).expand(1, 1, rows, cols)
        self.register_buffer("coords", torch.cat((v, u), dim=1), persistent=False)

        self.stem = nn.Sequential(
            nn.Conv2d(5, 24, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
        )
        # Parallel standard + dilated branches capture both sharp single-step risers and multi-step pitch.
        self.branch_local = nn.Sequential(
            nn.Conv2d(48, 32, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.branch_dilated = nn.Sequential(
            nn.Conv2d(48, 32, kernel_size=3, padding=2, dilation=2),
            nn.SiLU(),
        )
        self.down = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
        )
        h_out = (rows + 7) // 8
        self.row_proj = nn.Sequential(nn.Linear(64 * h_out, 64), nn.SiLU())
        self.lr_pool = nn.AdaptiveAvgPool2d((2, 2))
        self.lr_proj = nn.Sequential(nn.Linear(64 * 4, 48), nn.SiLU())
        self.fuse = nn.Sequential(nn.Linear(64 + 48 + 1, out_dim), nn.LayerNorm(out_dim), nn.SiLU())

    def forward(self, flat_depth: torch.Tensor) -> torch.Tensor:
        b = flat_depth.shape[0]
        hw = self.rows * self.cols
        d = flat_depth[:, :hw].view(b, 1, self.rows, self.cols)
        age = flat_depth[:, hw:hw + 1]
        valid = (d > 1e-4).float()
        # Vertical depth gradient highlights horizontal step edges & risers.
        dv = torch.zeros_like(d)
        both_valid = valid[:, :, 1:, :] * valid[:, :, :-1, :]
        dv[:, :, 1:, :] = ((d[:, :, 1:, :] - d[:, :, :-1, :]) * 4.0 * both_valid).clamp(-1.0, 1.0)
        x = torch.cat((d, dv, valid, self.coords.expand(b, -1, -1, -1)), dim=1)
        f = self.stem(x)
        f = torch.cat((self.branch_local(f), self.branch_dilated(f)), dim=1)
        f = self.down(f)
        row_feat = self.row_proj(f.mean(dim=3).flatten(1))
        lr_feat = self.lr_proj(self.lr_pool(f).flatten(1))
        return self.fuse(torch.cat((row_feat, lr_feat, age), dim=-1))


class StairConfidenceGate(nn.Module):
    def __init__(self, proprio_dim: int, extero_dim: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(proprio_dim + extero_dim, 64),
            nn.SiLU(),
            nn.Linear(64, extero_dim),
            nn.Sigmoid(),
        )

    def forward(self, proprio_feat: torch.Tensor, extero_feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        g = self.gate(torch.cat((proprio_feat, extero_feat), dim=-1))
        return extero_feat * g, g


class StairAuxHead(nn.Module):
    """Supervises StairDepthCNN + GRU belief against ground-truth wheel profiles & next edge."""

    def __init__(self, in_dim: int, layout: DepthStairObsLayout):
        super().__init__()
        self.layout = layout
        self.net = nn.Sequential(nn.Linear(in_dim, 128), nn.SiLU())
        self.profile = nn.Linear(128, layout.aux_profile_dim)
        self.lin_vel = nn.Linear(128, layout.aux_vel_dim)
        self.edge = nn.Linear(128, layout.aux_edge_dim)
        self.contact = nn.Linear(128, layout.aux_contact_dim)

    def forward(self, feat: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.net(feat)
        return dict(
            profile=self.profile(h),
            lin_vel=self.lin_vel(h),
            edge=self.edge(h),
            contact_logits=self.contact(h),
        )


class StairDepthActorCritic(nn.Module):
    """RSL-RL 2.3.3 & 3.0.1 compatible ActorCritic with StairDepthCNN + Residual GRU(128)."""

    is_recurrent = True

    def __init__(
        self,
        layout: DepthStairObsLayout,
        num_actions: int = 6,
        *,
        init_noise_std: float = 0.5,
        min_std: float = 0.05,
        max_std: float = 0.80,
        normalize_proprio: bool = True,
        use_aux_head: bool = True,
        use_gate: bool = True,
        gru_hidden_dim: int = 128,
    ):
        super().__init__()
        self.layout = layout
        self.num_actions = num_actions
        self.min_log_std = float(torch.tensor(min_std).log().item())
        self.max_log_std = float(torch.tensor(max_std).log().item())
        self.normalize_proprio = normalize_proprio
        self.use_aux_head = use_aux_head
        self.use_gate = use_gate
        self.gru_hidden_dim = gru_hidden_dim

        self.proprio_norm = RunningNormalizer(layout.proprio_dim)
        self.critic_norm = RunningNormalizer(layout.critic_dim)
        self.proprio_enc = ProprioTCN(layout.proprio_frame_dim, layout.proprio_frames, out_dim=64)
        self.depth_cnn = StairDepthCNN(layout.depth_rows, layout.depth_cols, out_dim=128)
        self.gate = StairConfidenceGate(64, 128) if use_gate else None

        fused_dim = 64 + 128
        self.gru = nn.GRU(fused_dim, gru_hidden_dim, num_layers=1)
        belief_dim = fused_dim + gru_hidden_dim
        self.actor_head = nn.Sequential(
            nn.Linear(belief_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, num_actions),
        )
        self.aux_head = StairAuxHead(belief_dim, layout) if use_aux_head else None
        self.critic = nn.Sequential(
            nn.Linear(layout.critic_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        self.log_std = nn.Parameter(torch.full((num_actions,), float(torch.tensor(init_noise_std).log().item())))
        self.distribution: Normal | None = None
        self.last_aux_pred: dict[str, torch.Tensor] | None = None
        self.last_gate_mean: float = 1.0
        self._hidden_a: torch.Tensor | None = None
        self._hidden_c: torch.Tensor | None = None

    @staticmethod
    def _pick_obs(observations, key: str) -> torch.Tensor:
        return observations if isinstance(observations, torch.Tensor) else observations[key]

    @staticmethod
    def _unpad(padded: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        return padded.permute(1, 0, 2)[masks.permute(1, 0)]

    def clamp_std(self):
        with torch.no_grad():
            self.log_std.clamp_(self.min_log_std, self.max_log_std)

    def _encode_step(self, obs: torch.Tensor, *, update_norm: bool) -> torch.Tensor:
        p_raw = obs[:, :self.layout.proprio_dim]
        d_raw = obs[:, self.layout.proprio_dim:]
        p_in = self.proprio_norm(p_raw, update=update_norm) if self.normalize_proprio else p_raw
        p_feat = self.proprio_enc(p_in)
        d_feat = self.depth_cnn(d_raw)
        if self.gate is not None:
            d_feat, g = self.gate(p_feat, d_feat)
            self.last_gate_mean = float(g.detach().mean().item())
        return torch.cat((p_feat, d_feat), dim=-1)

    def _compute_belief(self, obs: torch.Tensor, *, masks: torch.Tensor | None,
                        hidden_states: torch.Tensor | None, update_norm: bool) -> torch.Tensor:
        if masks is not None:
            t_len, n_traj, obs_dim = obs.shape
            fused = self._encode_step(obs.reshape(t_len * n_traj, obs_dim), update_norm=False)
            fused = fused.reshape(t_len, n_traj, -1)
            out, _ = self.gru(fused, hidden_states)
            return self._unpad(torch.cat((fused, out), dim=-1), masks)
        fused = self._encode_step(obs, update_norm=update_norm).unsqueeze(0)
        out, self._hidden_a = self.gru(fused, self._hidden_a)
        if self._hidden_c is None or self._hidden_c.shape[1] != obs.shape[0]:
            self._hidden_c = torch.zeros((1, obs.shape[0], 1), device=obs.device)
        return torch.cat((fused.squeeze(0), out.squeeze(0)), dim=-1)

    def reset(self, dones: torch.Tensor | None = None):
        if dones is None:
            self._hidden_a = None
            self._hidden_c = None
        elif self._hidden_a is not None:
            mask = dones.bool()
            self._hidden_a[..., mask, :] = 0.0
            if self._hidden_c is not None:
                self._hidden_c[..., mask, :] = 0.0

    def get_hidden_states(self):
        return self._hidden_a, self._hidden_c

    def update_normalization(self, observations):
        return None

    def act(self, observations, masks: torch.Tensor | None = None,
            hidden_states: torch.Tensor | None = None) -> torch.Tensor:
        obs = self._pick_obs(observations, "policy")
        update_norm = (masks is None) and (not torch.is_grad_enabled())
        belief = self._compute_belief(obs, masks=masks, hidden_states=hidden_states, update_norm=update_norm)
        mean = self.actor_head(belief)
        std = self.log_std.clamp(self.min_log_std, self.max_log_std).exp().expand_as(mean)
        self.distribution = Normal(mean, std)
        self.last_aux_pred = self.aux_head(belief) if (self.aux_head is not None and torch.is_grad_enabled()) else None
        return self.distribution.sample()

    def act_inference(self, observations) -> torch.Tensor:
        obs = self._pick_obs(observations, "policy")
        belief = self._compute_belief(obs, masks=None, hidden_states=None, update_norm=False)
        return self.actor_head(belief)

    def evaluate(self, critic_observations, masks: torch.Tensor | None = None,
                 hidden_states: torch.Tensor | None = None) -> torch.Tensor:
        cobs = self._pick_obs(critic_observations, "critic")
        if masks is not None:
            cobs = self._unpad(cobs, masks)
        update_norm = (masks is None) and (not torch.is_grad_enabled())
        return self.critic(self.critic_norm(cobs, update=update_norm))

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        return self.distribution.log_prob(actions).sum(dim=-1)

    @property
    def action_mean(self) -> torch.Tensor:
        return self.distribution.mean

    @property
    def action_std(self) -> torch.Tensor:
        return self.distribution.stddev

    @property
    def entropy(self) -> torch.Tensor:
        return self.distribution.entropy().sum(dim=-1)

    def compute_aux_loss(self, critic_observations,
                         masks: torch.Tensor | None = None) -> tuple[torch.Tensor, dict[str, float]]:
        cobs = self._pick_obs(critic_observations, "critic")
        if self.aux_head is None or self.last_aux_pred is None:
            return cobs.new_zeros(()), {}
        if masks is not None:
            cobs = self._unpad(cobs, masks)
        aux_gt = cobs[..., -self.layout.aux_dim:]
        i1 = self.layout.aux_profile_dim
        i2 = i1 + self.layout.aux_vel_dim
        i3 = i2 + self.layout.aux_edge_dim
        gt_profile, gt_vel, gt_edge, gt_contact = (
            aux_gt[..., :i1], aux_gt[..., i1:i2], aux_gt[..., i2:i3], aux_gt[..., i3:],
        )
        pred = self.last_aux_pred
        loss_profile = F.mse_loss(pred["profile"], gt_profile)
        loss_vel = F.mse_loss(pred["lin_vel"], gt_vel)
        loss_edge = F.mse_loss(pred["edge"], gt_edge)
        loss_contact = F.binary_cross_entropy_with_logits(pred["contact_logits"], gt_contact.clamp(0.0, 1.0))
        total = loss_profile + 0.5 * loss_vel + 0.5 * loss_edge + 0.25 * loss_contact
        with torch.no_grad():
            metrics = {
                "Aux/loss_total": float(total.item()),
                "Aux/profile_rmse_m": (loss_profile.clamp_min(0.0).sqrt() * self.layout.height_scale_m).item(),
                "Aux/lin_vel_rmse_m_s": loss_vel.clamp_min(0.0).sqrt().item(),
                "Aux/edge_rmse_m": (loss_edge.clamp_min(0.0).sqrt() * 2.0).item(),
                "Aux/contact_accuracy": ((pred["contact_logits"] > 0.0).float() == (gt_contact > 0.5).float()).float().mean().item(),
                "Aux/extero_gate_mean": self.last_gate_mean,
            }
        return total, metrics

    def onnx_wrapper(self) -> nn.Module:
        return _OnnxDepthActorWrapper(self).eval()


class _OnnxDepthActorWrapper(nn.Module):
    def __init__(self, policy: StairDepthActorCritic):
        super().__init__()
        self.policy = policy

    def forward(self, obs: torch.Tensor, h_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fused = self.policy._encode_step(obs, update_norm=False).unsqueeze(0)
        out, h_out = self.policy.gru(fused, h_in)
        belief = torch.cat((fused.squeeze(0), out.squeeze(0)), dim=-1)
        return self.policy.actor_head(belief), h_out
