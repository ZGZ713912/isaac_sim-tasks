"""V101 perceptive actor-critic architectures (map_mlp, history_tcn, map_gru, frames_gru) and PPO.

Supports feed-forward and recurrent (GRU) policies under RSL-RL 2.3.3 with:
- Proprioception-only online normalization (preserving metric exteroception scales);
- Miki-style gated exteroception fusion for graceful fallback when ToF/map degrades;
- Auxiliary privileged supervision (noise-free wheel profiles, body velocity, edge dist/rise, contacts)
  used strictly as training loss targets (never fed into actor);
- Bounded action log-std, entropy decay, and finite-gradient safeguards.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from .elevation_map import ElevationMapConfig


ARCH_NAMES = ("map_mlp", "history_tcn", "map_gru", "frames_gru", "dual_gru")
TOF_FRAME_CHANNELS = 5
TOF_FRAME_META = 2


@dataclass(frozen=True)
class PerceptiveObsLayout:
    """Shared observation & auxiliary-target layout between env, policy, and PPO."""
    arch: str
    proprio_frame_dim: int = 35
    proprio_frames: int = 10
    map_cfg: ElevationMapConfig = ElevationMapConfig()
    tof_rows: int = 8
    tof_cols: int = 8
    tof_history_frames: int = 24
    dual_tof_frames: int = 8
    base_critic_dim: int = 78
    num_terrains: int = 6
    extra_priv_dim: int = 9

    def __post_init__(self):
        if self.arch not in ARCH_NAMES:
            raise ValueError(f"Unknown arch {self.arch!r}; expected one of {ARCH_NAMES}")

    @property
    def is_recurrent(self) -> bool:
        return self.arch in ("map_gru", "frames_gru", "dual_gru")

    @property
    def uses_map(self) -> bool:
        return self.arch in ("map_mlp", "map_gru", "dual_gru")

    @property
    def proprio_dim(self) -> int:
        return self.proprio_frame_dim * self.proprio_frames

    @property
    def tof_frame_dim(self) -> int:
        return TOF_FRAME_CHANNELS * self.tof_rows * self.tof_cols + TOF_FRAME_META

    @property
    def active_tof_frames(self) -> int:
        if self.arch == "dual_gru":
            return min(self.dual_tof_frames, self.tof_history_frames)
        if self.arch == "history_tcn":
            return self.tof_history_frames
        if self.arch == "frames_gru":
            return 1
        return 0

    @property
    def extero_dim(self) -> int:
        dim = (self.map_cfg.map_dim + self.map_cfg.profile_dim) if self.uses_map else 0
        if self.active_tof_frames > 0:
            dim += self.active_tof_frames * self.tof_frame_dim
        return dim

    @property
    def actor_dim(self) -> int:
        return self.proprio_dim + self.extero_dim

    @property
    def aux_profile_dim(self) -> int:
        return 2 * self.map_cfg.profile_points

    @property
    def aux_vel_dim(self) -> int:
        return 3

    @property
    def aux_edge_dim(self) -> int:
        return 4  # [left_dist/2, right_dist/2, rise/0.5, has_edge]

    @property
    def aux_contact_dim(self) -> int:
        return 2  # [left_contact, right_contact]

    @property
    def aux_dim(self) -> int:
        return self.aux_profile_dim + self.aux_vel_dim + self.aux_edge_dim + self.aux_contact_dim

    @property
    def critic_dim(self) -> int:
        return self.base_critic_dim + self.num_terrains + self.extra_priv_dim + self.aux_dim


class RunningNormalizer(nn.Module):
    """Online Welford normalizer saved inside checkpoint/ONNX; updates only in train mode."""

    def __init__(self, dim: int, eps: float = 1e-4, clip: float = 10.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))
        self.eps = eps
        self.clip = clip

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        flat = x.reshape(-1, self.mean.shape[0])
        if flat.shape[0] < 2 or not torch.isfinite(flat).all():
            return
        batch_mean = flat.mean(dim=0)
        batch_var = flat.var(dim=0, unbiased=False)
        batch_count = float(flat.shape[0])
        delta = batch_mean - self.mean
        tot = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.square() * (self.count * batch_count / tot)
        self.mean.copy_(new_mean)
        self.var.copy_((m2 / tot).clamp_min(1e-6))
        self.count.copy_(tot)

    def forward(self, x: torch.Tensor, *, update: bool = False) -> torch.Tensor:
        if update and self.training:
            self.update(x)
        return ((x - self.mean) / (self.var + self.eps).sqrt()).clamp(-self.clip, self.clip)


class ProprioTCN(nn.Module):
    """1D temporal encoder over `[B, T, F]` proprioception history (newest first)."""

    def __init__(self, frame_dim: int, frames: int, out_dim: int = 64):
        super().__init__()
        self.frame_dim = frame_dim
        self.frames = frames
        if frames >= 4:
            self.net = nn.Sequential(
                nn.Conv1d(frame_dim, 64, kernel_size=3, padding=1),
                nn.SiLU(),
                nn.Conv1d(64, 64, kernel_size=3, stride=2, padding=1),
                nn.SiLU(),
                nn.Flatten(),
            )
            t_out = (frames + 1) // 2
            self.proj = nn.Sequential(nn.Linear(64 * t_out, out_dim), nn.SiLU())
            self._use_conv = True
        else:
            self.net = nn.Sequential(
                nn.Linear(frame_dim * frames, 128),
                nn.SiLU(),
                nn.Linear(128, out_dim),
                nn.SiLU(),
            )
            self.proj = nn.Identity()
            self._use_conv = False

    def forward(self, proprio_flat: torch.Tensor) -> torch.Tensor:
        if self._use_conv:
            seq = proprio_flat.reshape(-1, self.frames, self.frame_dim).transpose(1, 2)
            return self.proj(self.net(seq))
        return self.net(proprio_flat)


class MapAndProfileEncoder(nn.Module):
    """CoordConv CNN over `[B, 3, nx, ny]` heightmap + MLP over wheel-track profiles."""

    def __init__(self, cfg: ElevationMapConfig, map_dim: int = 64, profile_out_dim: int = 32):
        super().__init__()
        self.cfg = cfg
        gx = torch.linspace(-1.0, 1.0, cfg.nx).view(1, 1, cfg.nx, 1).expand(1, 1, cfg.nx, cfg.ny)
        gy = torch.linspace(-1.0, 1.0, cfg.ny).view(1, 1, 1, cfg.ny).expand(1, 1, cfg.nx, cfg.ny)
        self.register_buffer("coords", torch.cat((gx, gy), dim=1))
        self.cnn = nn.Sequential(
            nn.Conv2d(5, 16, kernel_size=3, stride=1, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 5, cfg.nx, cfg.ny)
            flat_dim = self.cnn(dummy).shape[1]
        self.map_proj = nn.Sequential(nn.Linear(flat_dim, map_dim), nn.SiLU())
        self.profile_mlp = nn.Sequential(
            nn.Linear(cfg.profile_dim, 96),
            nn.SiLU(),
            nn.Linear(96, profile_out_dim),
            nn.SiLU(),
        )
        self.out_dim = map_dim + profile_out_dim

    def forward(self, extero: torch.Tensor) -> torch.Tensor:
        m_dim = self.cfg.map_dim
        grid = extero[:, :m_dim].reshape(-1, 3, self.cfg.nx, self.cfg.ny)
        coords = self.coords.expand(grid.shape[0], -1, -1, -1)
        prof = extero[:, m_dim:]
        return torch.cat((self.map_proj(self.cnn(torch.cat((grid, coords), dim=1))), self.profile_mlp(prof)), dim=-1)


class ToFSpatialEncoder(nn.Module):
    """Per-frame 2D CNN with learned beam positional embeddings + column summary."""

    def __init__(self, rows: int, cols: int, out_dim: int = 64):
        super().__init__()
        self.rows, self.cols = rows, cols
        self.stem = nn.Sequential(
            nn.Conv2d(TOF_FRAME_CHANNELS, 24, kernel_size=3, stride=1, padding=1),
            nn.SiLU(),
        )
        self.pos_emb = nn.Parameter(torch.zeros(1, 24, rows, cols))
        self.mid = nn.Sequential(
            nn.Conv2d(24, 32, kernel_size=3, stride=1, padding=1),
            nn.SiLU(),
        )
        self.down = nn.Sequential(
            nn.Conv2d(32, 40, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            down_dim = self.down(torch.zeros(1, 32, rows, cols)).shape[1]
        flat = down_dim + 64 * cols  # Strided spatial map + column-wise max/mean vertical profiles.
        self.proj = nn.Sequential(nn.Linear(flat, out_dim), nn.SiLU())
        self.out_dim = out_dim

    def forward(self, frames_flat: torch.Tensor) -> torch.Tensor:
        # frames_flat: [B, H, frame_dim]
        b, h, _ = frames_flat.shape
        grid = frames_flat[..., :-TOF_FRAME_META].reshape(b * h, TOF_FRAME_CHANNELS, self.rows, self.cols)
        meta = frames_flat[..., -TOF_FRAME_META:]
        valid_slot = meta[..., -1:]
        x = self.mid(self.stem(grid) + self.pos_emb)
        col_summary = torch.cat((x.amax(dim=2).flatten(1), x.mean(dim=2).flatten(1)), dim=-1)
        feat = self.proj(torch.cat((self.down(x), col_summary), dim=-1)).reshape(b, h, self.out_dim) * valid_slot
        return torch.cat((feat, meta), dim=-1)


class ToFHistoryTCNEncoder(nn.Module):
    """Multi-frame ToF spatial CNN + multi-dilation temporal CNN over arbitrary history length H."""

    def __init__(self, rows: int, cols: int, history_frames: int, out_dim: int = 96):
        super().__init__()
        self.history_frames = history_frames
        self.frame_dim = TOF_FRAME_CHANNELS * rows * cols + TOF_FRAME_META
        self.spatial = ToFSpatialEncoder(rows, cols, out_dim=64)
        c_in = 64 + TOF_FRAME_META
        d2 = 2 if history_frames >= 4 else 1
        d3 = 4 if history_frames >= 8 else 1
        s_last = 2 if history_frames >= 2 else 1
        self.tcn = nn.Sequential(
            nn.Conv1d(c_in, 64, kernel_size=3, padding=1, dilation=1),
            nn.SiLU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=d2, dilation=d2),
            nn.SiLU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=d3, dilation=d3),
            nn.SiLU(),
            nn.Conv1d(64, 64, kernel_size=3, stride=s_last, padding=1),
            nn.SiLU(),
        )
        with torch.no_grad():
            t_out = self.tcn(torch.zeros(1, c_in, history_frames))
            flat = t_out.flatten(1).shape[1]
        # Preserve newest frame sharpness alongside temporal trajectory + max-pooled edge peaks.
        self.proj = nn.Sequential(nn.Linear(c_in + flat + 64, out_dim), nn.SiLU())
        self.out_dim = out_dim

    def forward(self, extero: torch.Tensor) -> torch.Tensor:
        frames = extero.reshape(-1, self.history_frames, self.frame_dim)
        seq = self.spatial(frames).transpose(1, 2)  # [B, C, H]
        h = self.tcn(seq)
        pooled = h.amax(dim=-1)
        return self.proj(torch.cat((seq[:, :, 0], h.flatten(1), pooled), dim=-1))


class DualExteroEncoder(nn.Module):
    """Fuses long-horizon elevation map memory with unquantized recent 8x8 ToF history."""

    def __init__(self, map_cfg: ElevationMapConfig, rows: int, cols: int, dual_tof_frames: int,
                 map_dim: int = 64, profile_out_dim: int = 32, tof_out_dim: int = 64):
        super().__init__()
        self.map_obs_dim = map_cfg.map_dim + map_cfg.profile_dim
        self.map_enc = MapAndProfileEncoder(map_cfg, map_dim=map_dim, profile_out_dim=profile_out_dim)
        self.tof_enc = ToFHistoryTCNEncoder(rows, cols, dual_tof_frames, out_dim=tof_out_dim)
        self.out_dim = self.map_enc.out_dim + self.tof_enc.out_dim

    def forward(self, extero: torch.Tensor) -> torch.Tensor:
        m_feat = self.map_enc(extero[:, :self.map_obs_dim])
        t_feat = self.tof_enc(extero[:, self.map_obs_dim:])
        return torch.cat((m_feat, t_feat), dim=-1)


class GatedExteroFusion(nn.Module):
    """Miki-style confidence gate in [0, 1] scaling exteroceptive features from proprio + extero."""

    def __init__(self, proprio_dim: int, extero_dim: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(proprio_dim + extero_dim, 64),
            nn.SiLU(),
            nn.Linear(64, extero_dim),
            nn.Sigmoid(),
        )
        self.out_dim = proprio_dim + extero_dim

    def forward(self, proprio_feat: torch.Tensor, extero_feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        g = self.gate(torch.cat((proprio_feat, extero_feat), dim=-1))
        return torch.cat((proprio_feat, extero_feat * g), dim=-1), g


class AuxiliaryHead(nn.Module):
    """Predicts noise-free wheel profiles, body velocity, edge geometry, and wheel contacts."""

    def __init__(self, in_dim: int, layout: PerceptiveObsLayout):
        super().__init__()
        self.layout = layout
        self.trunk = nn.Sequential(nn.Linear(in_dim, 128), nn.SiLU())
        self.profile = nn.Linear(128, layout.aux_profile_dim)
        self.lin_vel = nn.Linear(128, layout.aux_vel_dim)
        self.edge = nn.Linear(128, layout.aux_edge_dim)
        self.contact = nn.Linear(128, layout.aux_contact_dim)

    def forward(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.trunk(h)
        return {
            "profile": self.profile(z),
            "lin_vel": self.lin_vel(z),
            "edge": self.edge(z),
            "contact_logits": self.contact(z),
        }


class PerceptiveActorCritic(nn.Module):
    """Unified RSL-RL 2.3.3 compatible ActorCritic for all four V101 architectures."""

    def __init__(
        self,
        layout: PerceptiveObsLayout,
        num_actions: int = 6,
        *,
        gru_hidden_dim: int = 128,
        critic_hidden_dims: tuple[int, ...] = (256, 256, 128),
        init_noise_std: float = 0.5,
        min_std: float = 0.05,
        max_std: float = 0.80,
        normalize_proprio: bool = True,
        use_aux_head: bool = True,
        use_gate: bool = True,
    ):
        super().__init__()
        self.layout = layout
        self.is_recurrent = layout.is_recurrent
        self.num_actions = num_actions
        self.gru_hidden_dim = gru_hidden_dim
        self.min_log_std = math.log(min_std)
        self.max_log_std = math.log(max_std)
        self.normalize_proprio = normalize_proprio
        self.use_aux_head = use_aux_head
        self.use_gate = use_gate

        self.proprio_norm = RunningNormalizer(layout.proprio_dim) if normalize_proprio else None
        self.critic_norm = RunningNormalizer(layout.critic_dim)

        self.proprio_enc = ProprioTCN(layout.proprio_frame_dim, layout.proprio_frames, out_dim=64)
        if layout.arch == "dual_gru":
            self.extero_enc = DualExteroEncoder(
                layout.map_cfg, layout.tof_rows, layout.tof_cols, layout.active_tof_frames
            )
        elif layout.uses_map:
            self.extero_enc = MapAndProfileEncoder(layout.map_cfg, map_dim=64, profile_out_dim=32)
        elif layout.arch == "history_tcn":
            self.extero_enc = ToFHistoryTCNEncoder(
                layout.tof_rows, layout.tof_cols, layout.tof_history_frames, out_dim=96
            )
        else:  # frames_gru
            self.extero_enc = ToFSpatialEncoder(layout.tof_rows, layout.tof_cols, out_dim=64)

        extero_dim = (64 + TOF_FRAME_META) if layout.arch == "frames_gru" else self.extero_enc.out_dim
        if use_gate:
            self.fusion = GatedExteroFusion(64, extero_dim)
            fused_dim = self.fusion.out_dim
        else:
            self.fusion = None
            fused_dim = 64 + extero_dim

        if self.is_recurrent:
            self.gru = nn.GRU(input_size=fused_dim, hidden_size=gru_hidden_dim, num_layers=1)
            belief_dim = fused_dim + gru_hidden_dim
            self._hidden_a: torch.Tensor | None = None
            self._hidden_c: torch.Tensor | None = None
        else:
            self.gru = None
            belief_dim = fused_dim
            self._hidden_a = None
            self._hidden_c = None

        self.actor_head = nn.Sequential(
            nn.Linear(belief_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, num_actions),
        )
        self.aux_head = AuxiliaryHead(belief_dim, layout) if use_aux_head else None

        critic_layers: list[nn.Module] = []
        in_c = layout.critic_dim
        for h in critic_hidden_dims:
            critic_layers.extend((nn.Linear(in_c, h), nn.SiLU()))
            in_c = h
        critic_layers.append(nn.Linear(in_c, 1))
        self.critic = nn.Sequential(*critic_layers)

        self.log_std = nn.Parameter(
            torch.full((num_actions,), math.log(init_noise_std), dtype=torch.float32)
        )
        self.distribution: Normal | None = None
        self.last_aux_pred: dict[str, torch.Tensor] | None = None
        self.last_gate_mean: float = 1.0
        Normal.set_default_validate_args(False)

    def clamp_std(self):
        with torch.no_grad():
            self.log_std.clamp_(self.min_log_std, self.max_log_std)

    def _encode_step(self, flat_obs: torch.Tensor, *, update_norm: bool) -> torch.Tensor:
        p_dim = self.layout.proprio_dim
        proprio = flat_obs[:, :p_dim]
        if self.proprio_norm is not None:
            proprio = self.proprio_norm(proprio, update=update_norm)
        extero = flat_obs[:, p_dim:]
        p_feat = self.proprio_enc(proprio)
        if self.layout.arch == "frames_gru":
            e_feat = self.extero_enc(extero.reshape(-1, 1, self.layout.tof_frame_dim)).squeeze(1)
        else:
            e_feat = self.extero_enc(extero)
        if self.fusion is not None:
            fused, gate = self.fusion(p_feat, e_feat)
            self.last_gate_mean = float(gate.detach().mean().item())
            return fused
        return torch.cat((p_feat, e_feat), dim=-1)

    def _unpad(self, tensor: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        # Matches rsl_rl.utils.unpad_trajectories without hard-importing rsl_rl on pure CPU tests.
        return (
            tensor.transpose(1, 0)[masks.transpose(1, 0)]
            .view(-1, tensor.shape[0], tensor.shape[-1])
            .transpose(1, 0)
        )

    def _compute_belief(self, observations: torch.Tensor, masks: torch.Tensor | None = None,
                        hidden_states: torch.Tensor | None = None,
                        *, update_norm: bool = False) -> torch.Tensor:
        if not self.is_recurrent:
            return self._encode_step(observations, update_norm=update_norm)
        if masks is not None:
            # Batch recurrent PPO mode: observations is [T, N_traj, obs_dim].
            t_len, n_traj, obs_dim = observations.shape
            fused = self._encode_step(observations.reshape(t_len * n_traj, obs_dim), update_norm=False)
            fused = fused.reshape(t_len, n_traj, -1)
            out, _ = self.gru(fused, hidden_states)
            return self._unpad(torch.cat((fused, out), dim=-1), masks)
        # Single-step rollout / inference mode: observations is [B, obs_dim].
        fused = self._encode_step(observations, update_norm=update_norm).unsqueeze(0)
        out, self._hidden_a = self.gru(fused, self._hidden_a)
        if self._hidden_c is None or self._hidden_c.shape[1] != observations.shape[0]:
            self._hidden_c = torch.zeros((1, observations.shape[0], 1), device=observations.device)
        return torch.cat((fused.squeeze(0), out.squeeze(0)), dim=-1)

    def reset(self, dones: torch.Tensor | None = None):
        if not self.is_recurrent:
            return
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
        """RSL-RL 3.0.1 hook; PerceptiveActorCritic updates proprio/critic normalizers in act/evaluate."""
        return None

    @staticmethod
    def _pick_obs(observations, key: str) -> torch.Tensor:
        if isinstance(observations, torch.Tensor):
            return observations
        return observations[key]

    def act(self, observations: torch.Tensor, masks: torch.Tensor | None = None,
            hidden_states: torch.Tensor | None = None) -> torch.Tensor:
        observations = self._pick_obs(observations, "policy")
        update_norm = (masks is None) and (not torch.is_grad_enabled())
        belief = self._compute_belief(observations, masks=masks, hidden_states=hidden_states,
                                      update_norm=update_norm)
        mean = self.actor_head(belief)
        std = self.log_std.clamp(self.min_log_std, self.max_log_std).exp().expand_as(mean)
        self.distribution = Normal(mean, std)
        if self.aux_head is not None and torch.is_grad_enabled():
            self.last_aux_pred = self.aux_head(belief)
        else:
            self.last_aux_pred = None
        return self.distribution.sample()

    def act_inference(self, observations: torch.Tensor) -> torch.Tensor:
        observations = self._pick_obs(observations, "policy")
        belief = self._compute_belief(observations, masks=None, hidden_states=None, update_norm=False)
        return self.actor_head(belief)

    def evaluate(self, critic_observations: torch.Tensor, masks: torch.Tensor | None = None,
                 hidden_states: torch.Tensor | None = None) -> torch.Tensor:
        critic_observations = self._pick_obs(critic_observations, "critic")
        if self.is_recurrent and masks is not None:
            critic_observations = self._unpad(critic_observations, masks)
        update_norm = (masks is None) and (not torch.is_grad_enabled())
        normed = self.critic_norm(critic_observations, update=update_norm)
        return self.critic(normed)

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

    def compute_aux_loss(self, critic_observations: torch.Tensor,
                         masks: torch.Tensor | None = None) -> tuple[torch.Tensor, dict[str, float]]:
        """Supervised auxiliary loss against ground-truth targets packed at tail of critic_obs."""
        critic_observations = self._pick_obs(critic_observations, "critic")
        if self.aux_head is None or self.last_aux_pred is None:
            zero = critic_observations.new_zeros(())
            return zero, {}
        if self.is_recurrent and masks is not None:
            critic_observations = self._unpad(critic_observations, masks)
        aux_gt = critic_observations[..., -self.layout.aux_dim:]
        i0 = 0
        i1 = self.layout.aux_profile_dim
        i2 = i1 + self.layout.aux_vel_dim
        i3 = i2 + self.layout.aux_edge_dim
        gt_profile = aux_gt[..., i0:i1]
        gt_vel = aux_gt[..., i1:i2]
        gt_edge = aux_gt[..., i2:i3]
        gt_contact = aux_gt[..., i3:]

        pred = self.last_aux_pred
        loss_profile = F.mse_loss(pred["profile"], gt_profile)
        loss_vel = F.mse_loss(pred["lin_vel"], gt_vel)
        loss_edge = F.mse_loss(pred["edge"], gt_edge)
        loss_contact = F.binary_cross_entropy_with_logits(pred["contact_logits"], gt_contact.clamp(0.0, 1.0))
        total = loss_profile + 0.5 * loss_vel + 0.5 * loss_edge + 0.25 * loss_contact
        with torch.no_grad():
            # Convert profile RMSE back to meters (* height_scale_m = 0.5).
            prof_rmse_m = (loss_profile.clamp_min(0.0).sqrt() * self.layout.map_cfg.height_scale_m).item()
            vel_rmse = loss_vel.clamp_min(0.0).sqrt().item()
            edge_rmse = (loss_edge.clamp_min(0.0).sqrt() * 2.0).item()
            contact_acc = ((pred["contact_logits"] > 0.0).float() == (gt_contact > 0.5).float()).float().mean().item()
        metrics = {
            "Aux/loss_total": float(total.item()),
            "Aux/profile_rmse_m": prof_rmse_m,
            "Aux/lin_vel_rmse_m_s": vel_rmse,
            "Aux/edge_rmse_m": edge_rmse,
            "Aux/contact_accuracy": contact_acc,
            "Aux/extero_gate_mean": self.last_gate_mean,
        }
        return total, metrics

    def onnx_wrapper(self) -> nn.Module:
        """Return a clean ONNX-exportable module with explicit hidden state I/O when recurrent."""
        return _OnnxActorWrapper(self).eval()


class _OnnxActorWrapper(nn.Module):
    def __init__(self, policy: PerceptiveActorCritic):
        super().__init__()
        self.policy = policy

    def forward(self, obs: torch.Tensor, hidden: torch.Tensor | None = None):
        fused = self.policy._encode_step(obs, update_norm=False)
        if not self.policy.is_recurrent:
            return self.policy.actor_head(fused)
        out, next_hidden = self.policy.gru(fused.unsqueeze(0), hidden)
        return self.policy.actor_head(torch.cat((fused, out.squeeze(0)), dim=-1)), next_hidden


def build_perceptive_ppo(policy: PerceptiveActorCritic, ppo_cfg: dict, device: str | torch.device,
                         total_iterations: int):
    """Build a PerceptivePPO (subclass of rsl_rl.algorithms.PPO) with aux loss and std clamping."""
    from rsl_rl.algorithms import PPO

    class PerceptivePPO(PPO):
        def __init__(self):
            super().__init__(
                policy=policy,
                num_learning_epochs=int(ppo_cfg["epochs"]),
                num_mini_batches=int(ppo_cfg["mini_batches"]),
                clip_param=float(ppo_cfg.get("clip_param", 0.2)),
                gamma=float(ppo_cfg["gamma"]),
                lam=float(ppo_cfg["lam"]),
                value_loss_coef=float(ppo_cfg["value_loss_coef"]),
                entropy_coef=float(ppo_cfg["entropy_coef_start"]),
                learning_rate=float(ppo_cfg["learning_rate"]),
                max_grad_norm=float(ppo_cfg.get("max_grad_norm", 1.0)),
                use_clipped_value_loss=True,
                schedule="adaptive",
                desired_kl=float(ppo_cfg["desired_kl"]),
                device=device,
                normalize_advantage_per_mini_batch=False,
            )
            self.aux_loss_coef = float(ppo_cfg.get("aux_loss_coef", 0.5))
            self.entropy_start = float(ppo_cfg["entropy_coef_start"])
            self.entropy_end = float(ppo_cfg["entropy_coef_end"])
            self.min_learning_rate = float(ppo_cfg.get("min_learning_rate", 3e-5))
            self.max_learning_rate = float(ppo_cfg.get("max_learning_rate", 1e-3))
            self.total_iterations = max(int(total_iterations), 1)
            self.update_count = 0
            self.last_aux_metrics: dict[str, float] = {}

        def update(self):
            progress = min(1.0, self.update_count / float(self.total_iterations))
            self.entropy_coef = self.entropy_start + (self.entropy_end - self.entropy_start) * progress
            mean_value_loss = 0.0
            mean_surrogate_loss = 0.0
            mean_entropy = 0.0
            kl_sum = 0.0
            kl_count = 0
            aux_accum: dict[str, float] = {}
            valid_updates = 0

            if self.policy.is_recurrent:
                generator = self.storage.recurrent_mini_batch_generator(
                    self.num_mini_batches, self.num_learning_epochs
                )
            else:
                generator = self.storage.mini_batch_generator(
                    self.num_mini_batches, self.num_learning_epochs
                )

            for batch in generator:
                if len(batch) == 10:
                    (
                        obs_batch, actions_batch, target_values_batch,
                        advantages_batch, returns_batch, old_actions_log_prob_batch,
                        old_mu_batch, old_sigma_batch, hid_states_batch, masks_batch,
                    ) = batch
                    obs_t = obs_batch["policy"]
                    critic_obs_t = obs_batch["critic"]
                else:
                    (
                        obs_t, critic_obs_t, actions_batch, target_values_batch,
                        advantages_batch, returns_batch, old_actions_log_prob_batch,
                        old_mu_batch, old_sigma_batch, hid_states_batch, masks_batch, _rnd_batch,
                    ) = batch
                if not (torch.isfinite(obs_t).all() and torch.isfinite(critic_obs_t).all()
                        and torch.isfinite(advantages_batch).all() and torch.isfinite(returns_batch).all()):
                    continue

                self.policy.act(obs_t, masks=masks_batch, hidden_states=hid_states_batch[0])
                # RSL pads observations only. Targets are already [time, env, feature].
                # The depth actor emits flattened, env-major rows. V101 keeps time-major rows.
                if actions_batch.ndim == 3 and self.policy.action_mean.ndim == 2:
                    (actions_batch, target_values_batch, advantages_batch, returns_batch,
                     old_actions_log_prob_batch, old_mu_batch, old_sigma_batch) = (
                        item.transpose(0, 1).flatten(0, 1) for item in (
                            actions_batch, target_values_batch, advantages_batch, returns_batch,
                            old_actions_log_prob_batch, old_mu_batch, old_sigma_batch))
                actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)
                value_batch = self.policy.evaluate(
                    critic_obs_t, masks=masks_batch, hidden_states=hid_states_batch[1]
                )
                mu_batch = self.policy.action_mean
                sigma_batch = self.policy.action_std
                entropy_batch = self.policy.entropy

                if self.desired_kl is not None and self.schedule == "adaptive":
                    with torch.inference_mode():
                        kl = torch.sum(
                            torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
                            + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
                            / (2.0 * torch.square(sigma_batch))
                            - 0.5,
                            dim=-1,
                        )
                        kl_sum += float(torch.mean(kl).item())
                        kl_count += 1

                ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
                surrogate = -torch.squeeze(advantages_batch) * ratio
                surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                    ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
                )
                surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

                if self.use_clipped_value_loss:
                    value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                        -self.clip_param, self.clip_param
                    )
                    value_loss = torch.max(
                        (value_batch - returns_batch).pow(2),
                        (value_clipped - returns_batch).pow(2),
                    ).mean()
                else:
                    value_loss = (returns_batch - value_batch).pow(2).mean()

                aux_loss, aux_metrics = self.policy.compute_aux_loss(critic_obs_t, masks=masks_batch)
                loss = (
                    surrogate_loss
                    + self.value_loss_coef * value_loss
                    - self.entropy_coef * entropy_batch.mean()
                    + self.aux_loss_coef * aux_loss
                )
                if not torch.isfinite(loss):
                    self.optimizer.zero_grad()
                    continue

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()
                self.policy.clamp_std()

                valid_updates += 1
                mean_value_loss += float(value_loss.item())
                mean_surrogate_loss += float(surrogate_loss.item())
                mean_entropy += float(entropy_batch.mean().item())
                for k, v in aux_metrics.items():
                    aux_accum[k] = aux_accum.get(k, 0.0) + v

            if self.desired_kl is not None and self.schedule == "adaptive" and kl_count > 0:
                kl_epoch_mean = kl_sum / kl_count
                if kl_epoch_mean > self.desired_kl * 2.0:
                    self.learning_rate = max(self.min_learning_rate, self.learning_rate / 1.5)
                elif 0.0 < kl_epoch_mean < self.desired_kl / 2.0:
                    self.learning_rate = min(self.max_learning_rate, self.learning_rate * 1.5)
                for param_group in self.optimizer.param_groups:
                    param_group["lr"] = self.learning_rate

            if not valid_updates:
                raise FloatingPointError("No finite PPO minibatch")
            denom = valid_updates
            self.last_aux_metrics = {k: v / denom for k, v in aux_accum.items()}
            self.last_aux_metrics["Aux/entropy_coef"] = self.entropy_coef
            self.storage.clear()
            self.update_count += 1
            return {
                "value_function": mean_value_loss / denom,
                "surrogate": mean_surrogate_loss / denom,
                "entropy": mean_entropy / denom,
            }

    return PerceptivePPO()
