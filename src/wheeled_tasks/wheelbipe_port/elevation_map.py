"""Deterministic onboard egocentric elevation map for V101 training and RMCS C++ parity.

Zero learnable parameters. Maintains a body-centered 2.5D grid (height, confidence, age)
shifted by wheel/IMU odometry and updated whenever a ToF frame arrives.

Uses exact integer-cell translation with sub-cell offset tracking (zero cumulative diffusion
on straight motion so sharp step risers remain crisp all the way under the wheels), falling
back to confidence-weighted bilinear warping only when yaw rotates.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class ElevationMapConfig:
    x_min_m: float = -0.40
    x_max_m: float = 2.20
    y_min_m: float = -0.30
    y_max_m: float = 0.30
    resolution_m: float = 0.04
    confidence_half_life_s: float = 2.5
    slip_decay_rate: float = 0.5
    airborne_decay_rate: float = 2.0
    height_ema_alpha: float = 0.65
    max_age_s: float = 4.5
    height_scale_m: float = 0.5
    wheel_y_m: tuple[float, float] = (0.22, -0.22)
    profile_x_min_m: float = -0.15
    profile_x_max_m: float = 1.80
    profile_step_m: float = 0.05

    @classmethod
    def from_contract(cls, spec: dict) -> "ElevationMapConfig":
        em = spec["elevation_map"]
        return cls(
            x_min_m=float(em["x_range_m"][0]),
            x_max_m=float(em["x_range_m"][1]),
            y_min_m=float(em["y_range_m"][0]),
            y_max_m=float(em["y_range_m"][1]),
            resolution_m=float(em["resolution_m"]),
            confidence_half_life_s=float(em["confidence_half_life_s"]),
            slip_decay_rate=float(em["slip_decay_rate"]),
            airborne_decay_rate=float(em["airborne_decay_rate"]),
            height_ema_alpha=float(em["height_ema_alpha"]),
            max_age_s=float(em["max_age_s"]),
            wheel_y_m=(float(em["wheel_y_m"][0]), float(em["wheel_y_m"][1])),
            profile_x_min_m=float(em["profile_x_range_m"][0]),
            profile_x_max_m=float(em["profile_x_range_m"][1]),
            profile_step_m=float(em["profile_step_m"]),
        )

    @property
    def nx(self) -> int:
        return int(round((self.x_max_m - self.x_min_m) / self.resolution_m))

    @property
    def ny(self) -> int:
        return int(round((self.y_max_m - self.y_min_m) / self.resolution_m))

    @property
    def profile_points(self) -> int:
        return int(round((self.profile_x_max_m - self.profile_x_min_m) / self.profile_step_m)) + 1

    @property
    def map_dim(self) -> int:
        return 3 * self.nx * self.ny

    @property
    def profile_dim(self) -> int:
        return 2 * self.profile_points * 3

    @property
    def decay_tau_s(self) -> float:
        return self.confidence_half_life_s / math.log(2.0)


class EgocentricElevationMap:
    """Body-centered 2.5D elevation grid with zero-diffusion integer shifting and wheel-track sampling."""

    def __init__(self, count: int, device: torch.device | str, cfg: ElevationMapConfig | None = None):
        self.count = count
        self.device = torch.device(device)
        self.cfg = cfg or ElevationMapConfig()
        nx, ny = self.cfg.nx, self.cfg.ny
        self.height = torch.zeros((count, nx, ny), device=self.device)
        self.confidence = torch.zeros((count, nx, ny), device=self.device)
        self.age = torch.full((count, nx, ny), self.cfg.max_age_s, device=self.device)
        # Sub-cell offset of the grid origin relative to current body frame (kept in [-res/2, +res/2]).
        self.sub_xy = torch.zeros((count, 2), device=self.device)

        xs = self.cfg.x_min_m + (torch.arange(nx, device=self.device, dtype=torch.float32) + 0.5) * self.cfg.resolution_m
        ys = self.cfg.y_min_m + (torch.arange(ny, device=self.device, dtype=torch.float32) + 0.5) * self.cfg.resolution_m
        gx, gy = torch.meshgrid(xs, ys, indexing="ij")
        self._cell_x = gx  # [nx, ny]
        self._cell_y = gy  # [nx, ny]
        self._ix_grid = torch.arange(nx, device=self.device, dtype=torch.long)[:, None].expand(nx, ny)
        self._iy_grid = torch.arange(ny, device=self.device, dtype=torch.long)[None, :].expand(nx, ny)
        self._x_span = max(float(xs[-1] - xs[0]), 1e-6)
        self._y_span = max(float(ys[-1] - ys[0]), 1e-6)
        self._x0 = float(xs[0])
        self._y0 = float(ys[0])

        self.profile_x = torch.linspace(
            self.cfg.profile_x_min_m, self.cfg.profile_x_max_m,
            self.cfg.profile_points, device=self.device,
        )
        self._profile_y = torch.tensor(self.cfg.wheel_y_m, device=self.device, dtype=torch.float32)

    def reset(self, ids: torch.Tensor):
        if len(ids) == 0:
            return
        self.height[ids] = 0.0
        self.confidence[ids] = 0.0
        self.age[ids] = self.cfg.max_age_s
        self.sub_xy[ids] = 0.0

    def _integer_shift(self, sx: torch.Tensor, sy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Shift height/confidence/age by exact integer cells (sx, sy) with zero diffusion."""
        b = self.count
        nx, ny = self.cfg.nx, self.cfg.ny
        src_x = self._ix_grid[None] + sx[:, None, None]
        src_y = self._iy_grid[None] + sy[:, None, None]
        in_b = (src_x >= 0) & (src_x < nx) & (src_y >= 0) & (src_y < ny)
        flat_src = src_x.clamp(0, nx - 1) * ny + src_y.clamp(0, ny - 1)
        flat_src = flat_src.reshape(b, nx * ny)
        h = torch.gather(self.height.reshape(b, nx * ny), 1, flat_src).view(b, nx, ny)
        c = torch.gather(self.confidence.reshape(b, nx * ny), 1, flat_src).view(b, nx, ny)
        a = torch.gather(self.age.reshape(b, nx * ny), 1, flat_src).view(b, nx, ny)
        h = torch.where(in_b, h, torch.zeros_like(h))
        c = torch.where(in_b, c, torch.zeros_like(c))
        a = torch.where(in_b, a, torch.full_like(a, self.cfg.max_age_s))
        return h, c, a

    def _bilinear_warp(self, dx_body: torch.Tensor, dy_body: torch.Tensor,
                       dyaw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Confidence-weighted rigid warp when yaw changes (absorbs sub_xy cleanly)."""
        c_yaw = dyaw.cos()[:, None, None]
        s_yaw = dyaw.sin()[:, None, None]
        cx = self._cell_x[None]
        cy = self._cell_y[None]
        # New body point p_new -> old body point -> old grid point (adding old sub_xy).
        x_old = c_yaw * cx - s_yaw * cy + dx_body[:, None, None] + self.sub_xy[:, 0:1, None]
        y_old = s_yaw * cx + c_yaw * cy + dy_body[:, None, None] + self.sub_xy[:, 1:2, None]
        u = 2.0 * (y_old - self._y0) / self._y_span - 1.0
        v = 2.0 * (x_old - self._x0) / self._x_span - 1.0
        sample_grid = torch.stack((u, v), dim=-1)
        conf = self.confidence
        packed = torch.stack((conf * self.height, conf, conf * self.age), dim=1)
        warped = F.grid_sample(packed, sample_grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        w_h, w_c, w_a = warped[:, 0], warped[:, 1], warped[:, 2]
        known = w_c > 1e-3
        safe_c = w_c.clamp_min(1e-6)
        h = torch.where(known, w_h / safe_c, torch.zeros_like(w_h))
        a = torch.where(known, w_a / safe_c, torch.full_like(w_a, self.cfg.max_age_s))
        c = torch.where(known, w_c, torch.zeros_like(w_c))
        return h, c, a

    def predict_motion(self, dx_body: torch.Tensor, dy_body: torch.Tensor, dyaw: torch.Tensor,
                       dt: float, slip_mag: torch.Tensor | None = None,
                       airborne: torch.Tensor | None = None,
                       dz_support: torch.Tensor | None = None):
        """Shift and rotate map from previous body frame into new body frame."""
        res = self.cfg.resolution_m
        rot_mask = dyaw.abs() > 1e-3

        # Pure translation path: exact integer-cell roll + sub-cell residual (0 diffusion).
        tot_x = self.sub_xy[:, 0] + dx_body
        tot_y = self.sub_xy[:, 1] + dy_body
        sx = torch.round(tot_x / res).long()
        sy = torch.round(tot_y / res).long()
        new_h, new_c, new_a = self._integer_shift(sx, sy)
        new_sub_x = tot_x - sx.float() * res
        new_sub_y = tot_y - sy.float() * res

        if rot_mask.any():
            rh, rc, ra = self._bilinear_warp(dx_body, dy_body, dyaw)
            m3 = rot_mask[:, None, None]
            new_h = torch.where(m3, rh, new_h)
            new_c = torch.where(m3, rc, new_c)
            new_a = torch.where(m3, ra, new_a)
            new_sub_x = torch.where(rot_mask, torch.zeros_like(new_sub_x), new_sub_x)
            new_sub_y = torch.where(rot_mask, torch.zeros_like(new_sub_y), new_sub_y)

        self.sub_xy[:, 0] = new_sub_x
        self.sub_xy[:, 1] = new_sub_y

        known = new_c > 1e-3
        if dz_support is not None:
            new_h = torch.where(known, new_h - dz_support[:, None, None], torch.zeros_like(new_h))
        new_a = torch.where(known, (new_a + dt).clamp(max=self.cfg.max_age_s),
                            torch.full_like(new_a, self.cfg.max_age_s))

        decay_arg = torch.full((self.count,), dt / self.cfg.decay_tau_s, device=self.device)
        if slip_mag is not None:
            decay_arg = decay_arg + self.cfg.slip_decay_rate * slip_mag.clamp_min(0.0) * dt
        if airborne is not None:
            decay_arg = decay_arg + self.cfg.airborne_decay_rate * airborne.float() * dt
        decay = torch.exp(-decay_arg)[:, None, None]
        new_c = torch.where(known, (new_c * decay).clamp(0.0, 1.0), torch.zeros_like(new_c))
        still_known = new_c > 1e-3
        self.height = torch.where(still_known, new_h, torch.zeros_like(new_h))
        self.confidence = torch.where(still_known, new_c, torch.zeros_like(new_c))
        self.age = torch.where(still_known, new_a, torch.full_like(new_a, self.cfg.max_age_s))

    def _clear_along_rays(self, xy_hit: torch.Tensor, z_hit: torch.Tensor, in_bounds_or_valid: torch.Tensor,
                          ray_origin: torch.Tensor):
        """Decay stale floating/plateau cells traversed below their stored height by an active ray."""
        b = self.count
        nx, ny = self.cfg.nx, self.cfg.ny
        ox = (ray_origin[:, 0] + self.sub_xy[:, 0])[:, None, None]
        oy = (ray_origin[:, 1] + self.sub_xy[:, 1])[:, None, None]
        oz = ray_origin[:, 2][:, None, None]
        dx = xy_hit[..., 0:1] - ox
        dy = xy_hit[..., 1:2] - oy
        dz = z_hit.unsqueeze(-1) - oz
        dist_xy = torch.hypot(dx, dy)
        ray_ok = in_bounds_or_valid.unsqueeze(-1) & (dist_xy > 0.16)
        t = torch.linspace(0.15, 0.85, 48, device=self.device, dtype=z_hit.dtype).view(1, 1, 48)
        sx = ox + t * dx
        sy = oy + t * dy
        sz = oz + t * dz
        ix = torch.floor((sx - self.cfg.x_min_m) / self.cfg.resolution_m).long()
        iy = torch.floor((sy - self.cfg.y_min_m) / self.cfg.resolution_m).long()
        sample_ok = ray_ok & (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        if not sample_ok.any():
            return
        flat_idx = (ix.clamp(0, nx - 1) * ny + iy.clamp(0, ny - 1)).reshape(b, -1)
        stored_h = torch.gather(self.height.reshape(b, nx * ny), 1, flat_idx)
        stored_c = torch.gather(self.confidence.reshape(b, nx * ny), 1, flat_idx)
        clear = sample_ok.reshape(b, -1) & (stored_c > 0.05) & (stored_h > sz.reshape(b, -1) + 0.07)
        if not clear.any():
            return
        cleared_mask = torch.zeros((b, nx * ny), dtype=torch.bool, device=self.device)
        cleared_mask.scatter_(1, flat_idx, clear)
        cleared_grid = cleared_mask.view(b, nx, ny)
        self.confidence = torch.where(cleared_grid, self.confidence * 0.25, self.confidence)
        still_known = self.confidence > 1e-3
        self.height = torch.where(still_known, self.height, torch.zeros_like(self.height))
        self.confidence = torch.where(still_known, self.confidence, torch.zeros_like(self.confidence))

    def update_points(self, xy_body: torch.Tensor, z_rel: torch.Tensor, valid: torch.Tensor,
                      env_mask: torch.Tensor | None = None, point_age_s: torch.Tensor | None = None,
                      ray_origin: torch.Tensor | None = None):
        """Fuse newly delivered registered points `[B, ..., 2]` and `[B, ...]` into the grid."""
        b = self.count
        nx, ny = self.cfg.nx, self.cfg.ny
        xy = xy_body.reshape(b, -1, 2) + self.sub_xy[:, None, :]
        z = z_rel.reshape(b, -1)
        val = valid.reshape(b, -1) & torch.isfinite(z) & torch.isfinite(xy).all(dim=-1)
        if env_mask is not None:
            val = val & env_mask[:, None]
        if not val.any():
            return

        if ray_origin is not None:
            self._clear_along_rays(xy, z, val, ray_origin)

        fx = (xy[..., 0] - self.cfg.x_min_m) / self.cfg.resolution_m - 0.5
        fy = (xy[..., 1] - self.cfg.y_min_m) / self.cfg.resolution_m - 0.5
        ix0 = torch.floor(fx).long()
        iy0 = torch.floor(fy).long()
        wx = (fx - ix0.float()).clamp(0.0, 1.0)
        wy = (fy - iy0.float()).clamp(0.0, 1.0)
        ncells = nx * ny
        z_sum = torch.zeros((b, ncells), device=self.device, dtype=z.dtype)
        z_cnt = torch.zeros((b, ncells), device=self.device, dtype=z.dtype)
        any_in = False
        # Sub-pixel 2x2 bilinear splatting reflects beam footprint and avoids 15 Hz stride holes.
        for ox, wx_part in ((0, 1.0 - wx), (1, wx)):
            ix = ix0 + ox
            vx = val & (ix >= 0) & (ix < nx)
            for oy, wy_part in ((0, 1.0 - wy), (1, wy)):
                iy = iy0 + oy
                ok = vx & (iy >= 0) & (iy < ny)
                if ok.any():
                    any_in = True
                    w = torch.where(ok, wx_part * wy_part, torch.zeros_like(wx))
                    flat_cell = ix.clamp(0, nx - 1) * ny + iy.clamp(0, ny - 1)
                    z_sum.scatter_add_(1, flat_cell, w * z)
                    z_cnt.scatter_add_(1, flat_cell, w)
        if not any_in:
            return

        z_sum = z_sum.view(b, nx, ny)
        z_cnt = z_cnt.view(b, nx, ny)
        hit = z_cnt > 1e-4
        meas = z_sum / z_cnt.clamp_min(1e-4)

        alpha = self.cfg.height_ema_alpha * z_cnt.clamp(0.0, 1.0)
        old_c = self.confidence
        w_new = alpha / (alpha + (1.0 - alpha) * old_c).clamp_min(1e-6)
        blended = (1.0 - w_new) * self.height + w_new * meas
        self.height = torch.where(hit, blended.clamp(-1.0, 1.0), self.height)
        self.confidence = torch.where(hit, torch.maximum(old_c, z_cnt.clamp(0.0, 1.0)), old_c)
        if point_age_s is not None:
            fresh_age = point_age_s.view(b, 1, 1).clamp(0.0, self.cfg.max_age_s).expand_as(self.age)
        else:
            fresh_age = torch.zeros_like(self.age)
        self.age = torch.where(hit, fresh_age, self.age)

    def sample_wheel_profiles(self) -> torch.Tensor:
        """Sample (height_norm, confidence, age_norm) along left/right wheel tracks: [B, 2, P, 3]."""
        b = self.count
        p = self.cfg.profile_points
        px = self.profile_x.view(1, 1, p).expand(b, 2, p) + self.sub_xy[:, 0:1, None]
        py = self._profile_y.view(1, 2, 1).expand(b, 2, p) + self.sub_xy[:, 1:2, None]
        u_col = 2.0 * (py - self._y0) / self._y_span - 1.0
        v_row = 2.0 * (px - self._x0) / self._x_span - 1.0
        grid = torch.stack((u_col, v_row), dim=-1)  # [B, 2, P, 2]

        conf = self.confidence
        packed = torch.stack((conf * self.height, conf, conf * self.age), dim=1)
        sampled = F.grid_sample(packed, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        w_h, w_c, w_a = sampled[:, 0], sampled[:, 1], sampled[:, 2]
        known = w_c > 1e-3
        safe_c = w_c.clamp_min(1e-6)
        h = torch.where(known, w_h / safe_c / self.cfg.height_scale_m, torch.zeros_like(w_h)).clamp(-2.0, 2.0)
        c = torch.where(known, w_c, torch.zeros_like(w_c)).clamp(0.0, 1.0)
        a = torch.where(known, w_a / safe_c / self.cfg.max_age_s, torch.ones_like(w_a)).clamp(0.0, 1.0)
        return torch.stack((h, c, a), dim=-1)

    def as_tensor(self) -> torch.Tensor:
        """Return normalized [B, 3, nx, ny] map tensor for CNN input."""
        h = (self.height / self.cfg.height_scale_m).clamp(-2.0, 2.0)
        c = self.confidence.clamp(0.0, 1.0)
        a = (self.age / self.cfg.max_age_s).clamp(0.0, 1.0)
        return torch.stack((h, c, a), dim=1)

    def flatten_observation(self) -> torch.Tensor:
        """Flatten [map (3*nx*ny), wheel_profiles (2*P*3)] into 1D actor exteroception vector."""
        return torch.cat((self.as_tensor().flatten(1), self.sample_wheel_profiles().flatten(1)), dim=-1)

    def inject_map_perturbation(self, *, dropout_prob: float = 0.0, shift_cells: int = 0,
                                generator: torch.Generator | None = None) -> torch.Tensor:
        """Return perturbed flattened observation (for Miki-style gated robustness training)."""
        grid = self.as_tensor()
        prof = self.sample_wheel_profiles()
        if dropout_prob > 0.0:
            drop = torch.rand(self.count, device=self.device, generator=generator) < dropout_prob
            grid = grid.masked_fill(drop[:, None, None, None], 0.0)
            prof = prof.masked_fill(drop[:, None, None, None], 0.0)
        if shift_cells > 0:
            shift = int(torch.randint(-shift_cells, shift_cells + 1, (1,), device=grid.device, generator=generator).item())
            if shift != 0:
                grid = torch.roll(grid, shifts=shift, dims=2)
                if shift > 0:
                    grid[:, :, :shift, :] = 0.0
                else:
                    grid[:, :, shift:, :] = 0.0
        return torch.cat((grid.flatten(1), prof.flatten(1)), dim=-1)
