"""V101 asynchronous ToF sensor (8x8 @ 15 Hz, 1 ms delay) and analytic terrain raycaster."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from .tof_array import leveled_axes, rotate_planar


TOF_V101_FILE = Path(__file__).resolve().parents[3]/"contracts/wheelbipe_tof_v101.json"
TOF_V101 = json.loads(TOF_V101_FILE.read_text())
TOF_V101_SHAPE = (int(TOF_V101["rows"]), int(TOF_V101["columns"]))


@dataclass(frozen=True)
class PerceptiveToFConfig:
    """Configurable V101 ToF array parameters; negative pitch_down_deg tilts upward."""
    pitch_down_deg: float = float(TOF_V101["pitch_down_deg"])
    position_m: tuple[float, float, float] = tuple(float(v) for v in TOF_V101["position_m"])
    near_m: float = float(TOF_V101["radial_range_m"][0])
    far_m: float = float(TOF_V101["radial_range_m"][1])
    rate_hz: float = float(TOF_V101["sample_hz"])
    delay_s: float = float(TOF_V101["transport_delay_s"])
    delay_jitter_s: float = float(TOF_V101["delay_jitter_s"])
    noise_m: float = float(TOF_V101["additive_uniform_error_m"])
    dropout: float = 0.02
    history_frames: int = int(TOF_V101["history_frames"])
    rows: int = TOF_V101_SHAPE[0]
    columns: int = TOF_V101_SHAPE[1]
    horizontal_fov_deg: float = float(TOF_V101["horizontal_fov_deg"])
    vertical_fov_deg: float = float(TOF_V101["vertical_fov_deg"])
    pitch_error_deg: float = 0.0
    pos_error_m: float = 0.0
    zone_dropout: float = 0.0
    distance_noise_ratio: float = 0.0
    edge_noise_m: float = 0.0
    odom_slip_std: float = 0.0
    gyro_bias_std: float = 0.0
    burst_drop_prob: float = 0.0
    burst_drop_frames: int = 3
    randomize_phase: bool = True

    def __post_init__(self):
        if not -45.0 <= self.pitch_down_deg <= 50.0:
            raise ValueError(f"ToF pitch_down_deg must be in [-45, 50], got {self.pitch_down_deg}")
        if self.rate_hz <= 0.0:
            raise ValueError("ToF rate_hz must be positive")
        if self.delay_s < 0.0 or self.delay_jitter_s < 0.0:
            raise ValueError("ToF delay_s and delay_jitter_s must be non-negative")
        if self.history_frames < 1:
            raise ValueError("ToF history_frames must be >= 1")
        if self.rows < 1 or self.columns < 1:
            raise ValueError("ToF grid shape must be positive")
        if not 0.0 <= self.dropout <= 1.0:
            raise ValueError("ToF dropout must be in [0, 1]")
        if not 0.0 <= self.zone_dropout <= 1.0:
            raise ValueError("ToF zone_dropout must be in [0, 1]")
        if self.distance_noise_ratio < 0.0 or self.edge_noise_m < 0.0 or self.pos_error_m < 0.0:
            raise ValueError("ToF noise/extrinsic error parameters must be non-negative")

    @property
    def height(self) -> int:
        return self.rows

    @property
    def width(self) -> int:
        return self.columns

    @property
    def horizontal_tan(self) -> float:
        return math.tan(math.radians(self.horizontal_fov_deg / 2.0))

    @property
    def vertical_tan(self) -> float:
        return math.tan(math.radians(self.vertical_fov_deg / 2.0))

    @property
    def period_s(self) -> float:
        return 1.0 / self.rate_hz

    @property
    def sha256(self) -> str:
        payload = json.dumps(dict(
            rows=self.rows, columns=self.columns, hfov=self.horizontal_fov_deg,
            vfov=self.vertical_fov_deg, pitch=self.pitch_down_deg, pos=list(self.position_m),
            near=self.near_m, far=self.far_m, rate=self.rate_hz, delay=self.delay_s,
            history=self.history_frames,
        ), sort_keys=True).encode()
        return hashlib.sha256(TOF_V101_FILE.read_bytes() + payload).hexdigest()

    def rays(self, pitch_offset_deg: float = 0.0) -> np.ndarray:
        """Unit rays per zone in base_link frame, ordered top->bottom, left->right."""
        lateral = (1.0 - 2.0 * (np.arange(self.columns) + 0.5) / self.columns) * self.horizontal_tan
        vertical = (1.0 - 2.0 * (np.arange(self.rows) + 0.5) / self.rows) * self.vertical_tan
        y, z = np.meshgrid(lateral, vertical)
        pitch = math.radians(self.pitch_down_deg + pitch_offset_deg)
        aim = np.array([math.cos(pitch), 0.0, -math.sin(pitch)], dtype=np.float64)
        up = np.array([math.sin(pitch), 0.0, math.cos(pitch)], dtype=np.float64)
        rays = aim + y[..., None] * np.array([0.0, 1.0, 0.0]) + z[..., None] * up
        return (rays / np.linalg.norm(rays, axis=-1, keepdims=True)).astype(np.float32)


def realism_preset(stage: str, base: PerceptiveToFConfig | None = None) -> PerceptiveToFConfig:
    """Apply P4 sensor realism curriculum stage on top of base config."""
    cfg = base or PerceptiveToFConfig()
    overrides = {
        "ideal": dict(rate_hz=50.0, delay_s=0.0, delay_jitter_s=0.0, noise_m=0.0,
                      dropout=0.0, odom_slip_std=0.0, gyro_bias_std=0.0,
                      pitch_error_deg=0.0, burst_drop_prob=0.0, randomize_phase=False),
        "rate15": dict(rate_hz=15.0, delay_s=0.001, delay_jitter_s=0.0, noise_m=0.0,
                       dropout=0.0, odom_slip_std=0.0, gyro_bias_std=0.0,
                       pitch_error_deg=0.0, burst_drop_prob=0.0, randomize_phase=True),
        "noisy": dict(rate_hz=15.0, delay_s=0.001, delay_jitter_s=0.004, noise_m=0.015,
                      dropout=0.04, odom_slip_std=0.0, gyro_bias_std=0.0,
                      pitch_error_deg=0.0, burst_drop_prob=0.01, randomize_phase=True),
        "full": dict(rate_hz=15.0, delay_s=0.001, delay_jitter_s=0.008, noise_m=0.015,
                     dropout=0.06, odom_slip_std=0.08, gyro_bias_std=0.03,
                     pitch_error_deg=2.0, burst_drop_prob=0.02, randomize_phase=True),
        "fast4x4": dict(rows=4, columns=4, rate_hz=60.0, delay_s=0.001, delay_jitter_s=0.004,
                        noise_m=0.015, dropout=0.04, odom_slip_std=0.05, gyro_bias_std=0.02,
                        pitch_error_deg=1.5, burst_drop_prob=0.01, randomize_phase=True),
        "delayed300ms": dict(rate_hz=15.0, delay_s=0.300, delay_jitter_s=0.040, noise_m=0.015,
                             dropout=0.04, odom_slip_std=0.05, gyro_bias_std=0.02,
                             pitch_error_deg=1.5, burst_drop_prob=0.01, randomize_phase=True),
        "stair_noisy": dict(rate_hz=15.0, delay_s=0.001, delay_jitter_s=0.004, noise_m=0.012,
                            distance_noise_ratio=0.015, edge_noise_m=0.025, zone_dropout=0.03,
                            dropout=0.02, odom_slip_std=0.03, gyro_bias_std=0.01,
                            pitch_error_deg=1.0, pos_error_m=0.003, burst_drop_prob=0.01, randomize_phase=True),
        "stair_full": dict(rate_hz=15.0, delay_s=0.001, delay_jitter_s=0.008, noise_m=0.015,
                           distance_noise_ratio=0.02, edge_noise_m=0.04, zone_dropout=0.05,
                           dropout=0.04, odom_slip_std=0.08, gyro_bias_std=0.03,
                           pitch_error_deg=2.0, pos_error_m=0.005, burst_drop_prob=0.02, randomize_phase=True),
    }
    if stage not in overrides:
        raise ValueError(f"Unknown realism stage {stage!r}; choose from {tuple(overrides)}")
    data = {f.name: getattr(cfg, f.name) for f in PerceptiveToFConfig.__dataclass_fields__.values()}
    data.update(overrides[stage])
    return PerceptiveToFConfig(**data)


def measure_noisy_ranges(radial: torch.Tensor, cfg: PerceptiveToFConfig,
                         generator: torch.Generator | None = None) -> torch.Tensor:
    """Apply metric, distance-scaled, mixed-pixel edge noise, zone dropout, and range gating."""
    noisy = radial.clone()
    if cfg.noise_m > 0.0:
        error = torch.empty_like(radial).uniform_(-cfg.noise_m, cfg.noise_m, generator=generator)
        noisy = noisy + error
    if cfg.distance_noise_ratio > 0.0:
        safe_r = radial.masked_fill(~torch.isfinite(radial), 0.0).clamp(0.0, cfg.far_m)
        scale_err = torch.empty_like(radial).normal_(0.0, 1.0, generator=generator) * (cfg.distance_noise_ratio * safe_r)
        noisy = noisy + scale_err
    if cfg.edge_noise_m > 0.0 and radial.ndim >= 3 and radial.shape[-2] >= 2 and radial.shape[-1] >= 2:
        # Mixed-pixel corruption where neighboring VL53L5CX zones span a depth discontinuity (> 8 cm).
        safe = radial.masked_fill(~torch.isfinite(radial), cfg.far_m)
        dv = torch.zeros_like(safe)
        dh = torch.zeros_like(safe)
        dv[..., 1:, :] = torch.maximum(dv[..., 1:, :], (safe[..., 1:, :] - safe[..., :-1, :]).abs())
        dv[..., :-1, :] = torch.maximum(dv[..., :-1, :], (safe[..., 1:, :] - safe[..., :-1, :]).abs())
        dh[..., :, 1:] = torch.maximum(dh[..., :, 1:], (safe[..., :, 1:] - safe[..., :, :-1]).abs())
        dh[..., :, :-1] = torch.maximum(dh[..., :, :-1], (safe[..., :, 1:] - safe[..., :, :-1]).abs())
        on_edge = torch.maximum(dv, dh) > 0.08
        if on_edge.any():
            mix = torch.empty_like(radial).uniform_(-cfg.edge_noise_m, cfg.edge_noise_m, generator=generator)
            noisy = torch.where(on_edge, noisy + mix, noisy)
    in_range = (
        torch.isfinite(radial)
        & (radial >= cfg.near_m) & (radial <= cfg.far_m)
        & (noisy >= cfg.near_m) & (noisy <= cfg.far_m)
    )
    if cfg.zone_dropout > 0.0:
        keep = torch.rand(radial.shape, device=radial.device, generator=generator) >= cfg.zone_dropout
        in_range = in_range & keep
    return noisy.masked_fill(~in_range, torch.inf)


class AsyncToFTransport:
    """Continuous-time asynchronous ToF transport supporting arbitrary rates and ms delays.

    Handles 15 Hz sampling with 1 ms (or 0..500 ms) delay at 50 Hz policy / 200 Hz physics
    without requiring integer policy-tick ratios. Maintains a per-env ring of pending frames
    plus a newest-first delivered history buffer of configurable length.
    """

    def __init__(self, count: int, device: torch.device | str, cfg: PerceptiveToFConfig,
                 seed: int = 0):
        self.count = count
        self.device = torch.device(device)
        self.cfg = cfg
        self.generator = torch.Generator(device=self.device).manual_seed(seed + 19301)
        max_inflight = max(4, int(math.ceil((cfg.delay_s + cfg.delay_jitter_s) * cfg.rate_hz)) + 4)
        self.queue_size = max_inflight
        h, w = cfg.rows, cfg.columns
        self._q_depth = torch.full((count, max_inflight, h, w), torch.inf, device=self.device)
        self._q_pose = torch.zeros((count, max_inflight, 7), device=self.device)
        self._q_view_pose = torch.zeros((count, max_inflight, 7), device=self.device)
        self._q_exp_time = torch.full((count, max_inflight), -1.0, device=self.device)
        self._q_deliv_time = torch.full((count, max_inflight), torch.inf, device=self.device)
        self._q_pending = torch.zeros((count, max_inflight), dtype=torch.bool, device=self.device)
        self._q_head = torch.zeros(count, dtype=torch.long, device=self.device)

        self.history = torch.full((count, cfg.history_frames, h, w), torch.inf, device=self.device)
        self.pose_history = torch.zeros((count, cfg.history_frames, 7), device=self.device)
        self.history_times = torch.full((count, cfg.history_frames), -1.0, device=self.device)
        self.view_pose = torch.zeros((count, 7), device=self.device)
        self.newest_time = torch.full((count,), -1.0, device=self.device)
        self.next_exposure_s = torch.zeros(count, device=self.device)
        self.burst_remaining = torch.zeros(count, dtype=torch.long, device=self.device)
        self.received = torch.zeros(count, dtype=torch.long, device=self.device)
        self.total_received = torch.zeros(count, dtype=torch.long, device=self.device)
        self.fresh_delivered = torch.zeros(count, dtype=torch.bool, device=self.device)
        self.sim_time_s = torch.zeros(count, device=self.device)

    def reset(self, ids: torch.Tensor):
        if len(ids) == 0:
            return
        self._q_pending[ids] = False
        self._q_deliv_time[ids] = torch.inf
        self._q_exp_time[ids] = -1.0
        self._q_head[ids] = 0
        self.history[ids] = torch.inf
        self.pose_history[ids] = 0.0
        self.history_times[ids] = -1.0
        self.view_pose[ids] = 0.0
        self.newest_time[ids] = -1.0
        self.burst_remaining[ids] = 0
        self.received[ids] = 0
        self.fresh_delivered[ids] = False
        self.sim_time_s[ids] = 0.0
        if self.cfg.randomize_phase:
            phase = torch.rand(len(ids), device=self.device, generator=self.generator) * self.cfg.period_s
            self.next_exposure_s[ids] = phase
        else:
            self.next_exposure_s[ids] = 0.0

    def due_mask(self, sim_time_s: torch.Tensor) -> torch.Tensor:
        return sim_time_s >= self.next_exposure_s - 1e-6

    def enqueue(self, due: torch.Tensor, sim_time_s: torch.Tensor, depth: torch.Tensor,
                pose: torch.Tensor, view_pose: torch.Tensor, valid: torch.Tensor):
        """Record new exposures for envs marked in `due`."""
        if not due.any():
            return
        # Advance next exposure schedule cleanly even if a frame is dropped.
        next_t = self.next_exposure_s + self.cfg.period_s
        # Catch up if sim_time jumped multiple periods.
        behind = next_t <= sim_time_s + 1e-6
        if (due & behind).any():
            steps = torch.floor((sim_time_s - self.next_exposure_s) / self.cfg.period_s).clamp_min(1.0) + 1.0
            next_t = self.next_exposure_s + steps * self.cfg.period_s
        self.next_exposure_s = torch.where(due, next_t, self.next_exposure_s)

        # Random single-frame and burst dropout.
        drop = torch.zeros(self.count, dtype=torch.bool, device=self.device)
        if self.cfg.dropout > 0.0:
            drop |= torch.rand(self.count, device=self.device, generator=self.generator) < self.cfg.dropout
        if self.cfg.burst_drop_prob > 0.0:
            start_burst = due & (self.burst_remaining == 0) & (
                torch.rand(self.count, device=self.device, generator=self.generator) < self.cfg.burst_drop_prob
            )
            self.burst_remaining = torch.where(start_burst, self.cfg.burst_drop_frames, self.burst_remaining)
            in_burst = due & (self.burst_remaining > 0)
            drop |= in_burst
            self.burst_remaining = torch.where(in_burst, self.burst_remaining - 1, self.burst_remaining)

        accept = due & valid & ~drop
        if not accept.any():
            return
        env_idx = accept.nonzero(as_tuple=True)[0]
        slot = self._q_head[env_idx]
        self._q_head[env_idx] = (slot + 1) % self.queue_size
        jitter = (
            torch.rand(len(env_idx), device=self.device, generator=self.generator) * self.cfg.delay_jitter_s
            if self.cfg.delay_jitter_s > 0.0
            else torch.zeros(len(env_idx), device=self.device)
        )
        self._q_depth[env_idx, slot] = depth[env_idx]
        self._q_pose[env_idx, slot] = pose[env_idx]
        self._q_view_pose[env_idx, slot] = view_pose[env_idx]
        self._q_exp_time[env_idx, slot] = sim_time_s[env_idx]
        self._q_deliv_time[env_idx, slot] = sim_time_s[env_idx] + self.cfg.delay_s + jitter
        self._q_pending[env_idx, slot] = True

    def deliver(self, sim_time_s: torch.Tensor) -> torch.Tensor:
        """Deliver all pending frames with delivery_time <= sim_time_s in chronological order."""
        self.sim_time_s.copy_(sim_time_s)
        delivered_any = torch.zeros(self.count, dtype=torch.bool, device=self.device)
        # Deliver oldest-ready first so history[0] is always the newest delivered frame.
        while True:
            ready = self._q_pending & (self._q_deliv_time <= sim_time_s[:, None] + 1e-6)
            has_ready = ready.any(dim=1)
            if not has_ready.any():
                break
            exp_masked = self._q_exp_time.masked_fill(~ready, torch.inf)
            oldest_slot = exp_masked.argmin(dim=1)
            env_idx = has_ready.nonzero(as_tuple=True)[0]
            slots = oldest_slot[env_idx]
            new_depth = self._q_depth[env_idx, slots]
            new_pose = self._q_pose[env_idx, slots]
            new_view = self._q_view_pose[env_idx, slots]
            new_time = self._q_exp_time[env_idx, slots]

            self.history[env_idx, 1:] = self.history[env_idx, :-1].clone()
            self.history[env_idx, 0] = new_depth
            self.pose_history[env_idx, 1:] = self.pose_history[env_idx, :-1].clone()
            self.pose_history[env_idx, 0] = new_pose
            self.history_times[env_idx, 1:] = self.history_times[env_idx, :-1].clone()
            self.history_times[env_idx, 0] = new_time
            self.view_pose[env_idx] = new_view
            self.newest_time[env_idx] = new_time
            self.received[env_idx] += 1
            self.total_received[env_idx] += 1
            self._q_pending[env_idx, slots] = False
            self._q_deliv_time[env_idx, slots] = torch.inf
            delivered_any[env_idx] = True

        self.fresh_delivered |= delivered_any
        return delivered_any

    def consume_fresh(self) -> torch.Tensor:
        fresh = self.fresh_delivered.clone()
        self.fresh_delivered.zero_()
        return fresh

    def ages(self, sim_time_s: torch.Tensor) -> torch.Tensor:
        valid = self.history_times >= 0.0
        return torch.where(valid, (sim_time_s[:, None] - self.history_times).clamp_min(0.0), torch.inf)

    def newest_age(self, sim_time_s: torch.Tensor) -> torch.Tensor:
        return torch.where(self.newest_time >= 0.0, (sim_time_s - self.newest_time).clamp_min(0.0), torch.inf)


def register_tof_origin(lens: torch.Tensor, exposure_pose: torch.Tensor,
                        odom: torch.Tensor) -> torch.Tensor:
    """Register ToF optical center at exposure into current base_link leveled [x, y, z_rel] frame."""
    basis = leveled_axes(exposure_pose[..., 4:7])
    point = torch.einsum("bij,j->bi", basis, lens)
    xy_at_capture = rotate_planar(point[..., :2], exposure_pose[..., 2])
    offset = exposure_pose[..., :2] - odom[:, :2]
    xy_base = rotate_planar(xy_at_capture + offset, -odom[:, 2])
    z_rel = point[..., 2:3] + exposure_pose[..., 3:4]
    return torch.cat((xy_base, z_rel), dim=-1)


def register_tof_frame(depth: torch.Tensor, rays: torch.Tensor, lens: torch.Tensor,
                       exposure_pose: torch.Tensor, odom: torch.Tensor,
                       gravity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Register one or more ToF frames from exposure pose into current base_link leveled frame.

    Returns (xy_base, z_rel_support, valid) where xy_base is centered on base_link horizontal
    origin (not lens origin), making it directly aligned with the egocentric elevation map.
    """
    single = depth.ndim == 3
    if single:
        depth = depth[:, None]
        exposure_pose = exposure_pose[:, None]
    valid = torch.isfinite(depth)
    points = depth.masked_fill(~valid, 0.0)[..., None] * rays + lens
    basis = leveled_axes(exposure_pose[..., 4:7])
    points = torch.einsum("bhij,bhrcj->bhrci", basis, points)
    xy_at_capture = rotate_planar(points[..., :2], exposure_pose[..., 2, None, None])
    offset = (exposure_pose[..., :2] - odom[:, None, :2])[:, :, None, None]
    xy_base = rotate_planar(xy_at_capture + offset, -odom[:, None, None, None, 2])
    z = points[..., 2] + exposure_pose[..., 3, None, None]
    if single:
        return xy_base[:, 0], z[:, 0], valid[:, 0]
    return xy_base, z, valid


def quat_rotate_batch(quat_wxyz: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Rotate vec (..., 3) by unit quaternion (..., 4) in (w, x, y, z) convention."""
    w = quat_wxyz[..., :1]
    xyz = quat_wxyz[..., 1:]
    t = 2.0 * torch.linalg.cross(xyz, vec, dim=-1)
    return vec + w * t + torch.linalg.cross(xyz, t, dim=-1)


class AnalyticProfileRaycaster:
    """Fast vectorized PyTorch ray-terrain intersector for 2D extruded profiles.

    Matches `surface_mesh` geometry (polyline top/risers across y in [-half_w, +half_w],
    side walls at y = +-half_w, and outer ground plane z = 0) with zero Warp/USD overhead.
    """

    def __init__(self, profiles: list[tuple[tuple[float, float], ...]], half_width_m: float,
                 device: torch.device | str, floor_bounds: tuple[float, float, float] = (-13.0, 4.0, 3.0)):
        self.device = torch.device(device)
        self.half_width = float(half_width_m)
        self.x_min_floor, self.x_max_floor, self.y_max_floor = floor_bounds
        max_segs = max(len(p) - 1 for p in profiles)
        n = len(profiles)
        seg_x0 = np.zeros((n, max_segs), dtype=np.float32)
        seg_z0 = np.zeros((n, max_segs), dtype=np.float32)
        seg_dx = np.zeros((n, max_segs), dtype=np.float32)
        seg_dz = np.zeros((n, max_segs), dtype=np.float32)
        seg_valid = np.zeros((n, max_segs), dtype=bool)
        for i, prof in enumerate(profiles):
            for j, ((x0, z0), (x1, z1)) in enumerate(zip(prof, prof[1:])):
                seg_x0[i, j] = x0
                seg_z0[i, j] = z0
                seg_dx[i, j] = x1 - x0
                seg_dz[i, j] = z1 - z0
                seg_valid[i, j] = True
        self.seg_x0 = torch.from_numpy(seg_x0).to(self.device)
        self.seg_z0 = torch.from_numpy(seg_z0).to(self.device)
        self.seg_dx = torch.from_numpy(seg_dx).to(self.device)
        self.seg_dz = torch.from_numpy(seg_dz).to(self.device)
        self.seg_valid = torch.from_numpy(seg_valid).to(self.device)

    def query_height(self, patch_ids: torch.Tensor, x: torch.Tensor,
                     y: torch.Tensor) -> torch.Tensor:
        """Exact ground-truth terrain height z(x, y) in local patch coordinates.

        patch_ids: [B], x & y: [B, ...] broadcastable -> returns [B, ...] height in meters.
        """
        orig_shape = x.shape
        x_flat = x.reshape(len(patch_ids), -1)
        y_flat = y.reshape(len(patch_ids), -1)
        x0 = self.seg_x0[patch_ids][:, None, :]   # [B, 1, S]
        z0 = self.seg_z0[patch_ids][:, None, :]
        dx = self.seg_dx[patch_ids][:, None, :]
        dz = self.seg_dz[patch_ids][:, None, :]
        valid = self.seg_valid[patch_ids][:, None, :] & (dx.abs() > 1e-6)
        u = (x_flat[..., None] - x0) / torch.where(valid, dx, torch.ones_like(dx))
        on_seg = valid & (u >= -1e-5) & (u <= 1.0 + 1e-5)
        z_seg = z0 + u.clamp(0.0, 1.0) * dz
        # At vertical discontinuities (steps), take the upper deck height at the boundary.
        z_top = z_seg.masked_fill(~on_seg, -1e6).amax(dim=-1)
        has_hit = on_seg.any(dim=-1)
        inside = y_flat.abs() <= self.half_width + 1e-5
        z = torch.where(has_hit & inside, z_top, torch.zeros_like(z_top))
        return z.reshape(orig_shape)

    def cast_rays(self, patch_ids: torch.Tensor, base_pos: torch.Tensor,
                  base_quat_wxyz: torch.Tensor, rays_body: torch.Tensor,
                  lens_body: torch.Tensor, near_m: float, far_m: float,
                  chunk_size: int = 1024) -> torch.Tensor:
        """Cast rays `[R, 3]` (or `[B, R, 3]`) from base pose against each env's patch profile.

        Returns exact hit distances `[B, R]`, with +inf for misses or out-of-range hits.
        Chunks along R when R > chunk_size to bound peak GPU memory for dense depth images.
        """
        r_total = rays_body.shape[1] if rays_body.ndim == 3 else rays_body.shape[0]
        if r_total > chunk_size > 0:
            chunks = []
            for start in range(0, r_total, chunk_size):
                end = min(start + chunk_size, r_total)
                r_slice = rays_body[:, start:end] if rays_body.ndim == 3 else rays_body[start:end]
                chunks.append(self.cast_rays(patch_ids, base_pos, base_quat_wxyz, r_slice, lens_body, near_m, far_m, chunk_size=0))
            return torch.cat(chunks, dim=1)
        b = len(patch_ids)
        if rays_body.ndim == 2:
            rays = rays_body.unsqueeze(0).expand(b, -1, -1)
        else:
            rays = rays_body
        r = rays.shape[1]
        lens = lens_body.view(1, 3).expand(b, 3) if lens_body.ndim == 1 else lens_body
        origin = base_pos + quat_rotate_batch(base_quat_wxyz, lens)   # [B, 3]
        q_exp = base_quat_wxyz.unsqueeze(1).expand(b, r, 4)
        dirs = quat_rotate_batch(q_exp, rays)                          # [B, R, 3]

        ox, oy, oz = origin[:, None, 0:1], origin[:, None, 1:2], origin[:, None, 2:3]
        dx_r, dy_r, dz_r = dirs[..., 0:1], dirs[..., 1:2], dirs[..., 2:3]

        # 1. Intersect against profile polyline segments across y in [-half_w, +half_w].
        x0 = self.seg_x0[patch_ids][:, None, :]
        z0 = self.seg_z0[patch_ids][:, None, :]
        sdx = self.seg_dx[patch_ids][:, None, :]
        sdz = self.seg_dz[patch_ids][:, None, :]
        svalid = self.seg_valid[patch_ids][:, None, :]

        det = dz_r * sdx - dx_r * sdz
        rx = x0 - ox
        rz = z0 - oz
        non_parallel = svalid & (det.abs() > 1e-8)
        safe_det = torch.where(non_parallel, det, torch.ones_like(det))
        t_seg = (-rx * sdz + rz * sdx) / safe_det
        u_seg = (dx_r * rz - dz_r * rx) / safe_det
        y_hit = oy + t_seg * dy_r
        hit_seg = (
            non_parallel
            & (u_seg >= -1e-5) & (u_seg <= 1.0 + 1e-5)
            & (t_seg >= near_m) & (t_seg <= far_m)
            & (y_hit.abs() <= self.half_width + 1e-5)
        )
        t_best = t_seg.masked_fill(~hit_seg, torch.inf).amin(dim=-1)  # [B, R]

        # 2. Intersect against side walls at y = +-half_w (vertical faces under raised profile).
        dy_flat = dirs[..., 1]
        non_par_y = dy_flat.abs() > 1e-8
        safe_dy = torch.where(non_par_y, dy_flat, torch.ones_like(dy_flat))
        for side_y in (-self.half_width, self.half_width):
            t_side = (side_y - origin[:, None, 1]) / safe_dy
            x_side = origin[:, None, 0] + t_side * dirs[..., 0]
            z_side = origin[:, None, 2] + t_side * dirs[..., 2]
            z_prof = self.query_height(patch_ids, x_side, torch.zeros_like(x_side))
            hit_side = (
                non_par_y
                & (t_side >= near_m) & (t_side <= far_m)
                & (z_side >= -1e-4) & (z_side <= z_prof + 1e-4)
                & (z_prof > 1e-4)
            )
            t_best = torch.minimum(t_best, t_side.masked_fill(~hit_side, torch.inf))

        # 3. Intersect against outer floor z = 0 outside the corridor |y| > half_w.
        dz_flat = dirs[..., 2]
        down = dz_flat < -1e-8
        safe_dz = torch.where(down, dz_flat, -torch.ones_like(dz_flat))
        t_floor = -origin[:, None, 2] / safe_dz
        x_fl = origin[:, None, 0] + t_floor * dirs[..., 0]
        y_fl = origin[:, None, 1] + t_floor * dirs[..., 1]
        hit_floor = (
            down
            & (t_floor >= near_m) & (t_floor <= far_m)
            & (y_fl.abs() >= self.half_width - 1e-5)
            & (y_fl.abs() <= self.y_max_floor)
            & (x_fl >= self.x_min_floor) & (x_fl <= self.x_max_floor)
        )
        t_best = torch.minimum(t_best, t_floor.masked_fill(~hit_floor, torch.inf))
        return t_best
