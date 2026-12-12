"""V101 shared multi-level terrain bank, game-style per-env curriculum, and numerical safety guard."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch

from .perceptive_tof import AnalyticProfileRaycaster


TERRAIN_KINDS = ("flat", "flat_jump", "slope_up", "slope_down", "step_down", "step_up")
FLAT, FLAT_JUMP, SLOPE_UP, SLOPE_DOWN, STEP_DOWN, STEP_UP = range(len(TERRAIN_KINDS))


@dataclass(frozen=True)
class TerrainPatch:
    patch_id: int
    kind: str
    kind_idx: int
    level: int
    difficulty: float
    rise_m: float
    profile: tuple[tuple[float, float], ...]
    origin_xy: tuple[float, float]
    has_edge: bool
    edge_x_m: float


def build_profile(kind: str, difficulty: float, ramp_length_m: float, deck_depth_m: float) -> tuple[float, tuple[tuple[float, float], ...]]:
    """Return (rise_m, 2D top polyline) for a V101 terrain kind."""
    if kind in ("flat", "flat_jump"):
        return 0.0, ((-13.0, 0.0), (4.0, 0.0))
    if kind == "slope_up":
        h = ramp_length_m * math.tan(math.radians(difficulty))
        return h, ((-13.0, 0.0), (0.0, 0.0), (ramp_length_m, h), (4.0, h))
    if kind == "slope_down":
        h = ramp_length_m * math.tan(math.radians(difficulty))
        return h, ((-13.0, 0.0), (-4.0, 0.0), (-4.0, h), (0.0, h), (ramp_length_m, 0.0), (4.0, 0.0))
    if kind == "step_down":
        h = float(difficulty)
        return h, ((-13.0, 0.0), (-4.0, 0.0), (-4.0, h), (0.0, h), (0.0, 0.0), (4.0, 0.0))
    if kind == "step_up":
        h = float(difficulty)
        return h, ((-13.0, 0.0), (0.0, 0.0), (0.0, h), (deck_depth_m, h), (deck_depth_m, 0.0), (4.0, 0.0))
    raise ValueError(f"Unknown terrain kind: {kind}")


def patch_mesh(patch: TerrainPatch, terrain_width_m: float, *, include_floor: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Generate watertight triangle mesh for a TerrainPatch matching AnalyticProfileRaycaster."""
    half = terrain_width_m / 2.0
    profile = patch.profile
    vertices = [(x, y, z) for x, z in profile for y in (-half, half)]
    faces: list[tuple[int, int, int]] = []
    for i, ((x0, z0), (x1, z1)) in enumerate(zip(profile, profile[1:])):
        a, b = 2 * i, 2 * i + 1
        if include_floor or z0 > 0.0 or z1 > 0.0:
            faces.extend(((a, a + 2, b), (a + 2, b + 2, b)))
        if x0 != x1 and (z0 > 0.0 or z1 > 0.0):
            base = len(vertices)
            vertices.extend(((x0, -half, 0.0), (x1, -half, 0.0), (x0, half, 0.0), (x1, half, 0.0)))
            if z0 > 0.0:
                faces.extend(((a, base, a + 2), (b, b + 2, base + 2)))
            if z1 > 0.0:
                faces.extend(((base, base + 1, a + 2), (base + 2, b + 2, base + 3)))
    if include_floor:
        for lo, hi in ((-3.0, -half), (half, 3.0)):
            a = len(vertices)
            vertices.extend(((-13.0, lo, 0.0), (4.0, lo, 0.0), (-13.0, hi, 0.0), (4.0, hi, 0.0)))
            faces.extend(((a, a + 1, a + 2), (a + 1, a + 3, a + 2)))
    return np.asarray(vertices, dtype=np.float32), np.asarray(faces, dtype=np.int32).reshape(-1, 3)


class TerrainBank:
    """Shared bank of `(kind, level)` terrain tracks with analytic raycasting and exact GT queries."""

    def __init__(self, spec: dict, device: torch.device | str):
        self.spec = spec
        self.device = torch.device(device)
        self.levels = int(spec["curriculum_levels"])
        self.width_m = float(spec["terrain_width_m"])
        self.deck_depth_m = float(spec["deck_depth_m"])
        self.ramp_length_m = float(spec["ramp_length_m"])
        self.patches: list[TerrainPatch] = []
        self.lookup = np.zeros((len(TERRAIN_KINDS), self.levels), dtype=np.int64)

        row_spacing = 24.0
        col_spacing = 7.0
        pid = 0
        for kind_idx, kind in enumerate(TERRAIN_KINDS):
            lo, hi = spec["terrain"][kind]
            for lv in range(self.levels):
                frac = lv / max(self.levels - 1, 1)
                diff = float(lo + (hi - lo) * frac)
                rise, profile = build_profile(kind, diff, self.ramp_length_m, self.deck_depth_m)
                ox = lv * row_spacing
                oy = kind_idx * col_spacing
                has_edge = kind in ("slope_up", "slope_down", "step_down", "step_up")
                self.patches.append(TerrainPatch(
                    patch_id=pid, kind=kind, kind_idx=kind_idx, level=lv,
                    difficulty=diff, rise_m=rise, profile=profile,
                    origin_xy=(ox, oy), has_edge=has_edge, edge_x_m=0.0,
                ))
                self.lookup[kind_idx, lv] = pid
                pid += 1

        self.lookup_t = torch.from_numpy(self.lookup).to(self.device)
        self.origins = torch.tensor(
            [[p.origin_xy[0], p.origin_xy[1], 0.0] for p in self.patches],
            dtype=torch.float32, device=self.device,
        )
        self.rises = torch.tensor([p.rise_m for p in self.patches], dtype=torch.float32, device=self.device)
        signed = [
            (-p.rise_m if p.kind in ("slope_down", "step_down") else p.rise_m if p.has_edge else 0.0)
            for p in self.patches
        ]
        self.signed_rises = torch.tensor(signed, dtype=torch.float32, device=self.device)
        self.difficulties = torch.tensor([p.difficulty for p in self.patches], dtype=torch.float32, device=self.device)
        self.has_edge = torch.tensor([p.has_edge for p in self.patches], dtype=torch.bool, device=self.device)
        self.edge_x = torch.tensor([p.edge_x_m for p in self.patches], dtype=torch.float32, device=self.device)
        self.raycaster = AnalyticProfileRaycaster(
            [p.profile for p in self.patches], self.width_m / 2.0, self.device
        )

    def patch_ids(self, kind_idx: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
        return self.lookup_t[kind_idx, level.clamp(0, self.levels - 1)]

    def query_wheel_profiles_gt(
        self,
        patch_ids: torch.Tensor,
        root_xy_local: torch.Tensor,
        root_yaw: torch.Tensor,
        support_z: torch.Tensor,
        wheel_y_m: tuple[float, float],
        profile_x: torch.Tensor,
        height_scale_m: float = 0.5,
    ) -> torch.Tensor:
        """Exact zero-delay ground-truth elevation along both wheel tracks in body frame: [B, 2*P]."""
        b = len(patch_ids)
        p = len(profile_x)
        c = root_yaw.cos()[:, None, None]
        s = root_yaw.sin()[:, None, None]
        lx = profile_x.view(1, 1, p).expand(b, 2, p)
        ly = torch.tensor(wheel_y_m, device=self.device, dtype=torch.float32).view(1, 2, 1).expand(b, 2, p)
        wx = root_xy_local[:, 0:1, None] + c * lx - s * ly
        wy = root_xy_local[:, 1:2, None] + s * lx + c * ly
        z_world = self.raycaster.query_height(patch_ids, wx, wy)
        z_rel = ((z_world - support_z[:, None, None]) / height_scale_m).clamp(-2.0, 2.0)
        return z_rel.reshape(b, 2 * p)

    def query_edge_targets(self, patch_ids: torch.Tensor, wheel_x_local: torch.Tensor) -> torch.Tensor:
        """Return [left_dist/2, right_dist/2, signed_rise/0.5, has_edge] for auxiliary loss."""
        has = self.has_edge[patch_ids]
        ex = self.edge_x[patch_ids][:, None]
        dist = ((ex - wheel_x_local) / 2.0).clamp(-1.5, 1.5)
        dist = torch.where(has[:, None], dist, torch.zeros_like(dist))
        rise = (self.signed_rises[patch_ids] / 0.5).clamp(-1.5, 1.5)
        rise = torch.where(has, rise, torch.zeros_like(rise))
        return torch.cat((dist, rise[:, None], has.float()[:, None]), dim=-1)


class GameCurriculum:
    """Rudin 2021 style per-environment level-up / level-down terrain curriculum."""

    def __init__(self, num_envs: int, active_kinds: tuple[str, ...], levels: int,
                 device: torch.device | str, seed: int = 0, *,
                 initial_level: int = 0, fixed_level: int | None = None):
        self.num_envs = num_envs
        self.levels = levels
        self.device = torch.device(device)
        self.fixed_level = fixed_level
        self.generator = torch.Generator(device=self.device).manual_seed(seed + 4219)
        kind_indices = [TERRAIN_KINDS.index(k) for k in active_kinds]
        assigned = [kind_indices[i % len(kind_indices)] for i in range(num_envs)]
        self.kind = torch.tensor(assigned, dtype=torch.long, device=self.device)
        if fixed_level is not None:
            self.level = torch.full((num_envs,), int(fixed_level), dtype=torch.long, device=self.device)
        else:
            self.level = torch.full((num_envs,), int(initial_level), dtype=torch.long, device=self.device)
        self.max_reached = self.level.clone()

    def update(self, env_ids: torch.Tensor, promote: torch.Tensor, demote: torch.Tensor):
        if self.fixed_level is not None or len(env_ids) == 0:
            return
        cur = self.level[env_ids]
        up = promote.bool()
        down = demote.bool() & ~up
        nxt = cur + up.long() - down.long()
        # Wrap mastered envs to a random level in [0, levels - 1] to preserve broad competency.
        mastered = nxt >= self.levels
        if mastered.any():
            rand_lv = torch.randint(0, self.levels, (len(env_ids),), device=self.device, generator=self.generator)
            nxt = torch.where(mastered, rand_lv, nxt)
        nxt = nxt.clamp(0, self.levels - 1)
        self.level[env_ids] = nxt
        self.max_reached[env_ids] = torch.maximum(self.max_reached[env_ids], nxt)

    def metrics(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for idx, name in enumerate(TERRAIN_KINDS):
            mask = self.kind == idx
            if mask.any():
                out[f"V101/{name}/mean_level"] = float(self.level[mask].float().mean().item())
                out[f"V101/{name}/max_level"] = float(self.max_reached[mask].float().mean().item())
        return out


class NumericalSafetyGuard:
    """Detects simulation explosions (excessive speeds, gaps, NaNs) before they poison rollouts."""

    def __init__(self, spec: dict):
        g = spec["safety_guard"]
        self.max_joint_speed = float(g["max_joint_speed_rad_s"])
        self.max_slider_speed = float(g["max_slider_speed_m_s"])
        self.max_body_ang_vel = float(g["max_body_ang_vel_rad_s"])
        self.max_constraint_gap = float(g["max_constraint_gap_m"])
        self.total_explosions = 0

    def check(self, rotary_vel: torch.Tensor, slider_vel: torch.Tensor,
              body_ang_vel: torch.Tensor, constraint_gaps: torch.Tensor,
              root_pos: torch.Tensor) -> torch.Tensor:
        bad = (
            ~torch.isfinite(rotary_vel).all(dim=-1)
            | ~torch.isfinite(slider_vel).all(dim=-1)
            | ~torch.isfinite(body_ang_vel).all(dim=-1)
            | ~torch.isfinite(constraint_gaps).all(dim=-1)
            | ~torch.isfinite(root_pos).all(dim=-1)
            | (rotary_vel.abs().amax(dim=-1) > self.max_joint_speed)
            | (slider_vel.abs().amax(dim=-1) > self.max_slider_speed)
            | (body_ang_vel.norm(dim=-1) > self.max_body_ang_vel)
            | (constraint_gaps.amax(dim=-1) > self.max_constraint_gap)
        )
        self.total_explosions += int(bad.sum().item())
        return bad


def corridor_motion_factors(
    is_corridor: torch.Tensor,
    heading_w: torch.Tensor,
    root_ang_vel_z: torch.Tensor,
    yaw_cmd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute corridor alignment gate, combined heading reward, and excess spin penalty."""
    corridor_align = torch.where(is_corridor, torch.cos(heading_w).clamp(0.0, 1.0), torch.ones_like(heading_w))
    desired_wz = torch.where(is_corridor, (-1.5 * heading_w).clamp(-1.0, 1.0), yaw_cmd)
    wz_err = root_ang_vel_z - desired_wz
    yaw_sq = torch.where(
        is_corridor,
        (heading_w / 0.35).square() + (wz_err / 0.65).square(),
        (wz_err / 0.45).square(),
    )
    heading_factor = torch.exp(-yaw_sq)
    yaw_rate_excess = ((wz_err.abs() - 0.5).clamp(0.0, 3.0) / 3.0).square()
    return corridor_align, heading_factor, yaw_rate_excess
