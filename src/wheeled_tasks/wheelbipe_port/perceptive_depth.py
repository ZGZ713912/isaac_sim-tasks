"""Asynchronous 640x480 @ 30 Hz depth-camera simulation (downsampled to CNN grid) at M_link2 pose."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch


DEPTH_V102_FILE = Path(__file__).resolve().parents[3] / "contracts/wheelbipe_depth_v102.json"
DEPTH_V102 = json.loads(DEPTH_V102_FILE.read_text())


@dataclass(frozen=True)
class PerceptiveDepthConfig:
    """Depth camera config matching f69c929b M_link2 mount (20 deg downward, 640x480 @ 30 Hz)."""
    pitch_down_deg: float = float(DEPTH_V102["pitch_down_deg"])
    position_m: tuple[float, float, float] = tuple(float(v) for v in DEPTH_V102["position_m"])
    near_m: float = float(DEPTH_V102["depth_range_m"][0])
    far_m: float = float(DEPTH_V102["depth_range_m"][1])
    rate_hz: float = float(DEPTH_V102["sample_hz"])
    delay_s: float = float(DEPTH_V102["transport_delay_s"])
    delay_jitter_s: float = float(DEPTH_V102["delay_jitter_s"])
    rows: int = int(DEPTH_V102["rows"])
    columns: int = int(DEPTH_V102["columns"])
    raw_width: int = int(DEPTH_V102["raw_width"])
    raw_height: int = int(DEPTH_V102["raw_height"])
    horizontal_fov_deg: float = float(DEPTH_V102["horizontal_fov_deg"])
    vertical_fov_deg: float = float(DEPTH_V102["vertical_fov_deg"])
    base_noise_m: float = 0.005
    quad_noise_m_per_m2: float = 0.003
    edge_dropout_prob: float = 0.15
    edge_noise_m: float = 0.025
    pixel_dropout: float = 0.02
    frame_dropout: float = 0.01
    burst_drop_prob: float = 0.005
    burst_drop_frames: int = 2
    pitch_error_deg: float = 1.0
    pos_error_m: float = 0.003
    randomize_phase: bool = True

    def __post_init__(self):
        if not -30.0 <= self.pitch_down_deg <= 60.0:
            raise ValueError(f"Depth pitch_down_deg must be in [-30, 60], got {self.pitch_down_deg}")
        if self.rate_hz <= 0.0 or self.rows < 4 or self.columns < 4:
            raise ValueError("Invalid depth rate_hz or grid dimensions")

    @property
    def period_s(self) -> float:
        return 1.0 / self.rate_hz

    @property
    def horizontal_tan(self) -> float:
        return math.tan(math.radians(self.horizontal_fov_deg / 2.0))

    @property
    def vertical_tan(self) -> float:
        return math.tan(math.radians(self.vertical_fov_deg / 2.0))

    @property
    def sha256(self) -> str:
        payload = json.dumps(dict(
            rows=self.rows, cols=self.columns, hfov=self.horizontal_fov_deg,
            vfov=self.vertical_fov_deg, pitch=self.pitch_down_deg, pos=list(self.position_m),
            near=self.near_m, far=self.far_m, rate=self.rate_hz, delay=self.delay_s,
        ), sort_keys=True).encode()
        return hashlib.sha256(DEPTH_V102_FILE.read_bytes() + payload).hexdigest()

    def rays(self, pitch_offset_deg: float = 0.0) -> np.ndarray:
        """Unit rays per pixel in base_link frame, ordered top->bottom, left->right: [H, W, 3]."""
        lateral = (1.0 - 2.0 * (np.arange(self.columns) + 0.5) / self.columns) * self.horizontal_tan
        vertical = (1.0 - 2.0 * (np.arange(self.rows) + 0.5) / self.rows) * self.vertical_tan
        y, z = np.meshgrid(lateral, vertical)
        pitch = math.radians(self.pitch_down_deg + pitch_offset_deg)
        aim = np.array([math.cos(pitch), 0.0, -math.sin(pitch)], dtype=np.float64)
        up = np.array([math.sin(pitch), 0.0, math.cos(pitch)], dtype=np.float64)
        rays = aim + y[..., None] * np.array([0.0, 1.0, 0.0]) + z[..., None] * up
        return (rays / np.linalg.norm(rays, axis=-1, keepdims=True)).astype(np.float32)


def depth_realism_preset(stage: str, base: PerceptiveDepthConfig | None = None) -> PerceptiveDepthConfig:
    cfg = base or PerceptiveDepthConfig()
    overrides = {
        "ideal": dict(
            delay_s=0.0, delay_jitter_s=0.0, base_noise_m=0.0, quad_noise_m_per_m2=0.0,
            edge_dropout_prob=0.0, edge_noise_m=0.0, pixel_dropout=0.0, frame_dropout=0.0,
            burst_drop_prob=0.0, pitch_error_deg=0.0, pos_error_m=0.0, randomize_phase=False,
        ),
        "noisy": dict(
            delay_s=0.033, delay_jitter_s=0.010, base_noise_m=0.005, quad_noise_m_per_m2=0.003,
            edge_dropout_prob=0.15, edge_noise_m=0.025, pixel_dropout=0.02, frame_dropout=0.01,
            burst_drop_prob=0.005, pitch_error_deg=1.0, pos_error_m=0.003, randomize_phase=True,
        ),
        "full": dict(
            delay_s=0.045, delay_jitter_s=0.018, base_noise_m=0.008, quad_noise_m_per_m2=0.005,
            edge_dropout_prob=0.25, edge_noise_m=0.040, pixel_dropout=0.04, frame_dropout=0.02,
            burst_drop_prob=0.015, pitch_error_deg=2.0, pos_error_m=0.005, randomize_phase=True,
        ),
    }
    if stage not in overrides:
        raise ValueError(f"Unknown depth sensor stage {stage!r}; choose from {tuple(overrides)}")
    data = {f.name: getattr(cfg, f.name) for f in PerceptiveDepthConfig.__dataclass_fields__.values()}
    data.update(overrides[stage])
    return PerceptiveDepthConfig(**data)


def measure_noisy_depth(radial: torch.Tensor, cfg: PerceptiveDepthConfig,
                        generator: torch.Generator | None = None) -> torch.Tensor:
    """Apply stereo-depth quadratic noise, flying-pixel edge dropout/corruption, and range gating."""
    noisy = radial.clone()
    safe_r = radial.masked_fill(~torch.isfinite(radial), 0.0).clamp(0.0, cfg.far_m)
    sigma = cfg.base_noise_m + cfg.quad_noise_m_per_m2 * safe_r.square()
    if (cfg.base_noise_m > 0.0) or (cfg.quad_noise_m_per_m2 > 0.0):
        noisy = noisy + torch.empty_like(radial).normal_(0.0, 1.0, generator=generator) * sigma

    in_range = torch.isfinite(radial) & (radial >= cfg.near_m) & (radial <= cfg.far_m)
    if (cfg.edge_noise_m > 0.0 or cfg.edge_dropout_prob > 0.0) and radial.ndim >= 3:
        safe = radial.masked_fill(~in_range, cfg.far_m)
        dv = torch.zeros_like(safe)
        dh = torch.zeros_like(safe)
        dv[..., 1:, :] = torch.maximum(dv[..., 1:, :], (safe[..., 1:, :] - safe[..., :-1, :]).abs())
        dv[..., :-1, :] = torch.maximum(dv[..., :-1, :], (safe[..., 1:, :] - safe[..., :-1, :]).abs())
        dh[..., :, 1:] = torch.maximum(dh[..., :, 1:], (safe[..., :, 1:] - safe[..., :, :-1]).abs())
        dh[..., :, :-1] = torch.maximum(dh[..., :, :-1], (safe[..., :, 1:] - safe[..., :, :-1]).abs())
        on_edge = torch.maximum(dv, dh) > 0.08
        if on_edge.any():
            if cfg.edge_noise_m > 0.0:
                mix = torch.empty_like(radial).uniform_(-cfg.edge_noise_m, cfg.edge_noise_m, generator=generator)
                noisy = torch.where(on_edge, noisy + mix, noisy)
            if cfg.edge_dropout_prob > 0.0:
                drop_e = on_edge & (torch.rand(radial.shape, device=radial.device, generator=generator) < cfg.edge_dropout_prob)
                in_range = in_range & ~drop_e

    in_range = in_range & (noisy >= cfg.near_m) & (noisy <= cfg.far_m)
    if cfg.pixel_dropout > 0.0:
        in_range = in_range & (torch.rand(radial.shape, device=radial.device, generator=generator) >= cfg.pixel_dropout)
    return noisy.masked_fill(~in_range, torch.inf)


class AsyncDepthTransport:
    """Asynchronous 30 Hz depth-frame transport with 33 ms+ latency & frame dropout."""

    def __init__(self, count: int, device: torch.device | str, cfg: PerceptiveDepthConfig, seed: int = 0):
        self.count = count
        self.device = torch.device(device)
        self.cfg = cfg
        self.generator = torch.Generator(device=self.device).manual_seed(seed + 29301)
        max_inflight = max(4, int(math.ceil((cfg.delay_s + cfg.delay_jitter_s) * cfg.rate_hz)) + 4)
        self.queue_size = max_inflight
        h, w = cfg.rows, cfg.columns
        self._q_pose = torch.zeros((count, max_inflight, 9), device=self.device)
        self.latest_pose = torch.zeros((count, 9), device=self.device)
        self._q_depth = torch.full((count, max_inflight, h, w), torch.inf, device=self.device)
        self._q_exp_time = torch.full((count, max_inflight), -1.0, device=self.device)
        self._q_deliv_time = torch.full((count, max_inflight), torch.inf, device=self.device)
        self._q_pending = torch.zeros((count, max_inflight), dtype=torch.bool, device=self.device)
        self._q_head = torch.zeros(count, dtype=torch.long, device=self.device)

        self.latest_depth = torch.full((count, h, w), torch.inf, device=self.device)
        self.newest_time = torch.full((count,), -1.0, device=self.device)
        self.next_exposure_s = torch.zeros(count, device=self.device)
        self.burst_remaining = torch.zeros(count, dtype=torch.long, device=self.device)
        self.received = torch.zeros(count, dtype=torch.long, device=self.device)
        self.total_received = torch.zeros(count, dtype=torch.long, device=self.device)
        self.sim_time_s = torch.zeros(count, device=self.device)

    def reset(self, ids: torch.Tensor):
        if len(ids) == 0:
            return
        self._q_pending[ids] = False
        self._q_deliv_time[ids] = torch.inf
        self._q_exp_time[ids] = -1.0
        self._q_head[ids] = 0
        self.latest_pose[ids] = 0
        self.latest_depth[ids] = torch.inf
        self.newest_time[ids] = -1.0
        self.burst_remaining[ids] = 0
        self.received[ids] = 0
        self.sim_time_s[ids] = 0.0
        if self.cfg.randomize_phase:
            self.next_exposure_s[ids] = torch.rand(len(ids), device=self.device, generator=self.generator) * self.cfg.period_s
        else:
            self.next_exposure_s[ids] = 0.0

    def due_mask(self, sim_time_s: torch.Tensor) -> torch.Tensor:
        return sim_time_s >= self.next_exposure_s - 1e-6

    def enqueue(self, due: torch.Tensor, sim_time_s: torch.Tensor, depth: torch.Tensor, pose=None):
        if not due.any():
            return
        next_t = self.next_exposure_s + self.cfg.period_s
        behind = next_t <= sim_time_s + 1e-6
        if (due & behind).any():
            steps = torch.floor((sim_time_s - self.next_exposure_s) / self.cfg.period_s).clamp_min(1.0) + 1.0
            next_t = self.next_exposure_s + steps * self.cfg.period_s
        self.next_exposure_s = torch.where(due, next_t, self.next_exposure_s)

        drop = torch.zeros(self.count, dtype=torch.bool, device=self.device)
        if self.cfg.frame_dropout > 0.0:
            drop |= torch.rand(self.count, device=self.device, generator=self.generator) < self.cfg.frame_dropout
        if self.cfg.burst_drop_prob > 0.0:
            start_b = due & (self.burst_remaining == 0) & (
                torch.rand(self.count, device=self.device, generator=self.generator) < self.cfg.burst_drop_prob
            )
            self.burst_remaining = torch.where(start_b, self.cfg.burst_drop_frames, self.burst_remaining)
            in_b = due & (self.burst_remaining > 0)
            drop |= in_b
            self.burst_remaining = torch.where(in_b, self.burst_remaining - 1, self.burst_remaining)

        accept = due & ~drop
        if not accept.any():
            return
        env_idx = accept.nonzero(as_tuple=True)[0]
        slot = self._q_head[env_idx]
        self._q_head[env_idx] = (slot + 1) % self.queue_size
        jitter = (
            torch.rand(len(env_idx), device=self.device, generator=self.generator) * self.cfg.delay_jitter_s
            if self.cfg.delay_jitter_s > 0.0 else torch.zeros(len(env_idx), device=self.device)
        )
        if pose is not None:
            self._q_pose[env_idx, slot] = pose[env_idx]
        self._q_depth[env_idx, slot] = depth[env_idx]
        self._q_exp_time[env_idx, slot] = sim_time_s[env_idx]
        self._q_deliv_time[env_idx, slot] = sim_time_s[env_idx] + self.cfg.delay_s + jitter
        self._q_pending[env_idx, slot] = True

    def deliver(self, sim_time_s: torch.Tensor) -> torch.Tensor:
        self.sim_time_s.copy_(sim_time_s)
        delivered_any = torch.zeros(self.count, dtype=torch.bool, device=self.device)
        while True:
            ready = self._q_pending & (self._q_deliv_time <= sim_time_s[:, None] + 1e-6)
            has_ready = ready.any(dim=1)
            if not has_ready.any():
                break
            oldest_slot = self._q_exp_time.masked_fill(~ready, torch.inf).argmin(dim=1)
            env_idx = has_ready.nonzero(as_tuple=True)[0]
            slots = oldest_slot[env_idx]
            newer = self._q_exp_time[env_idx, slots] > self.newest_time[env_idx]
            self._q_pending[env_idx, slots] = False
            env_idx, slots = env_idx[newer], slots[newer]
            self.latest_pose[env_idx] = self._q_pose[env_idx, slots]
            self.latest_depth[env_idx] = self._q_depth[env_idx, slots]
            self.newest_time[env_idx] = self._q_exp_time[env_idx, slots]
            self.received[env_idx] += 1
            self.total_received[env_idx] += 1
            self._q_pending[env_idx, slots] = False
            self._q_deliv_time[env_idx, slots] = torch.inf
            delivered_any[env_idx] = True
        return delivered_any

    def newest_age(self, sim_time_s: torch.Tensor) -> torch.Tensor:
        return torch.where(self.newest_time >= 0.0, (sim_time_s - self.newest_time).clamp_min(0.0), torch.inf)
