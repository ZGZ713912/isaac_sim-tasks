"""V102 multi-step stair terrain bank (extends the V101 analytic profile bank).

Stairs are 2D profiles extruded across the corridor, so the V101 analytic raycaster
and exact ground-truth queries apply unchanged. Each (kind, level) owns several
variants with independent tread depth, step count, and per-step height jitter.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch

from .perceptive_curriculum import TERRAIN_KINDS, TerrainBank, TerrainPatch, build_profile
from .perceptive_tof import AnalyticProfileRaycaster


STAIR_KINDS = ("stairs_up", "stairs_down")
V102_TERRAIN_KINDS = TERRAIN_KINDS + STAIR_KINDS
STAIRS_UP, STAIRS_DOWN = len(TERRAIN_KINDS), len(TERRAIN_KINDS) + 1
FLOOR_X_MIN = -13.0
CLOSING_RUN_M = 0.5


@dataclass(frozen=True)
class StairShape:
    heights_m: tuple[float, ...]
    treads_m: tuple[float, ...]
    landing_m: float


def build_stair_profile(kind: str, shape: StairShape) -> tuple[float, tuple[tuple[float, float], ...], tuple[tuple[float, float, float], ...], float]:
    """Return (total_rise, polyline, edges[(x, z_before, z_after)], finish_x) for a stair kind.

    stairs_up: floor until x=0, then N risers; the last tread is the top landing.
    stairs_down: start platform on x in [-4, 0] at total height H, then N drops to floor.
    """
    n = len(shape.heights_m)
    if n < 1 or len(shape.treads_m) != n - 1:
        raise ValueError("Stairs need N heights and N-1 intermediate treads")
    total = float(sum(shape.heights_m))
    edges: list[tuple[float, float, float]] = []
    if kind == "stairs_up":
        pts: list[tuple[float, float]] = [(FLOOR_X_MIN, 0.0), (0.0, 0.0)]
        x, z = 0.0, 0.0
        for i, h in enumerate(shape.heights_m):
            edges.append((x, z, z + h))
            z += h
            pts.append((x, z))
            x += shape.treads_m[i] if i < n - 1 else shape.landing_m
            pts.append((x, z))
        last_riser = edges[-1][0]
        pts.extend(((x, 0.0), (x + CLOSING_RUN_M, 0.0)))
        return total, tuple(pts), tuple(edges), last_riser
    if kind == "stairs_down":
        pts = [(FLOOR_X_MIN, 0.0), (-4.0, 0.0), (-4.0, total), (0.0, total)]
        x, z = 0.0, total
        for i, h in enumerate(shape.heights_m):
            edges.append((x, z, z - h))
            z -= h
            pts.append((x, z))
            x += shape.treads_m[i] if i < n - 1 else shape.landing_m
            pts.append((x, z))
        last_edge = edges[-1][0]
        pts.append((x + CLOSING_RUN_M, 0.0))
        return total, tuple(pts), tuple(edges), last_edge
    raise ValueError(f"Unknown stair kind: {kind}")


def sample_stair_shape(rng: np.random.Generator, step_height_m: float, steps_range: tuple[int, int],
                       tread_range_m: tuple[float, float], height_jitter: float, landing_m: float) -> StairShape:
    n = int(rng.integers(steps_range[0], steps_range[1] + 1))
    jitter = 1.0 + rng.uniform(-height_jitter, height_jitter, size=n)
    heights = tuple(float(max(0.01, step_height_m * j)) for j in jitter)
    tread = float(rng.uniform(*tread_range_m))
    treads = tuple(float(tread * (1.0 + rng.uniform(-0.03, 0.03))) for _ in range(n - 1))
    return StairShape(heights, treads, float(landing_m))


class StairTerrainBank(TerrainBank):
    """TerrainBank over V101 kinds plus `stairs_up` / `stairs_down` with per-level variants.

    Exposes the same API as `TerrainBank` (patch_ids, query_wheel_profiles_gt,
    query_edge_targets, raycaster, origins, rises, ...) plus multi-edge stair geometry.
    """

    def __init__(self, spec: dict, device: torch.device | str, *, seed: int = 0):
        self.spec = spec
        self.device = torch.device(device)
        self.kinds = V102_TERRAIN_KINDS
        self.levels = int(spec["curriculum_levels"])
        self.width_m = float(spec["terrain_width_m"])
        self.deck_depth_m = float(spec["deck_depth_m"])
        self.ramp_length_m = float(spec["ramp_length_m"])
        stairs = spec["stairs"]
        self.variants = int(stairs["variants_per_level"])
        rng = np.random.default_rng(int(stairs.get("layout_seed", 102)) + seed * 0)  # layout fixed by contract

        self.patches: list[TerrainPatch] = []
        self.patch_edges: list[tuple[tuple[float, float, float], ...]] = []
        self.patch_finish: list[float] = []
        self.lookup = np.zeros((len(self.kinds), self.levels, self.variants), dtype=np.int64)
        row_spacing, col_spacing = 24.0, max(7.0, self.width_m + 2.0)
        pid, column = 0, 0
        for kind_idx, kind in enumerate(self.kinds):
            n_var = self.variants if kind in STAIR_KINDS else 1
            for var in range(n_var):
                for lv in range(self.levels):
                    frac = lv / max(self.levels - 1, 1)
                    if kind in STAIR_KINDS:
                        h_lo, h_hi = stairs["step_height_m"]
                        diff = float(h_lo + (h_hi - h_lo) * frac)
                        s_lo, s_hi = stairs["steps_start"], stairs["steps_final"]
                        n_hi = int(round(s_hi[1] * frac + s_lo[1] * (1.0 - frac)))
                        n_lo = int(round(s_hi[0] * frac + s_lo[0] * (1.0 - frac)))
                        shape = sample_stair_shape(
                            rng, diff, (max(1, n_lo), max(n_lo, n_hi)), tuple(stairs["tread_m"]),
                            float(stairs["height_jitter"]), float(stairs["landing_m"]),
                        )
                        rise, profile, edges, finish = build_stair_profile(kind, shape)
                    else:
                        lo, hi = spec["terrain"][kind]
                        diff = float(lo + (hi - lo) * frac)
                        rise, profile = build_profile(kind, diff, self.ramp_length_m, self.deck_depth_m)
                        has_edge = kind in ("slope_up", "slope_down", "step_down", "step_up")
                        signed = -rise if kind in ("slope_down", "step_down") else rise
                        edges = ((0.0, 0.0, signed),) if has_edge else ()
                        finish = 0.0
                    self.patches.append(TerrainPatch(
                        patch_id=pid, kind=kind, kind_idx=kind_idx, level=lv, difficulty=diff,
                        rise_m=rise, profile=profile, origin_xy=(lv * row_spacing, column * col_spacing),
                        has_edge=len(edges) > 0, edge_x_m=0.0,
                    ))
                    self.patch_edges.append(edges)
                    self.patch_finish.append(finish)
                    self.lookup[kind_idx, lv, var] = pid
                    pid += 1
                column += 1
            for var in range(n_var, self.variants):
                self.lookup[kind_idx, :, var] = self.lookup[kind_idx, :, 0]

        dev = self.device
        self.lookup_t = torch.from_numpy(self.lookup).to(dev)
        self.origins = torch.tensor([[p.origin_xy[0], p.origin_xy[1], 0.0] for p in self.patches], dtype=torch.float32, device=dev)
        self.rises = torch.tensor([p.rise_m for p in self.patches], dtype=torch.float32, device=dev)
        signed = [(-p.rise_m if p.kind in ("slope_down", "step_down", "stairs_down") else p.rise_m if p.has_edge else 0.0)
                  for p in self.patches]
        self.signed_rises = torch.tensor(signed, dtype=torch.float32, device=dev)
        self.difficulties = torch.tensor([p.difficulty for p in self.patches], dtype=torch.float32, device=dev)
        self.has_edge = torch.tensor([p.has_edge for p in self.patches], dtype=torch.bool, device=dev)
        self.edge_x = torch.zeros(len(self.patches), dtype=torch.float32, device=dev)
        self.finish_x = torch.tensor(self.patch_finish, dtype=torch.float32, device=dev)

        k_max = max(1, max(len(e) for e in self.patch_edges))
        ex = np.zeros((len(self.patches), k_max), dtype=np.float32)
        ez0 = np.zeros_like(ex)
        ez1 = np.zeros_like(ex)
        ev = np.zeros(ex.shape, dtype=bool)
        for i, edges in enumerate(self.patch_edges):
            for k, (x, z0, z1) in enumerate(edges):
                ex[i, k], ez0[i, k], ez1[i, k], ev[i, k] = x, z0, z1, True
        self.edges_x = torch.from_numpy(ex).to(dev)
        self.edges_z0 = torch.from_numpy(ez0).to(dev)
        self.edges_z1 = torch.from_numpy(ez1).to(dev)
        self.edges_valid = torch.from_numpy(ev).to(dev)
        self.edge_count = self.edges_valid.sum(-1)
        self.max_edges = k_max
        slopes = []
        for p, edges, fin in zip(self.patches, self.patch_edges, self.patch_finish):
            if p.kind in STAIR_KINDS and fin > 1e-4:
                signed_h = -p.rise_m if p.kind == "stairs_down" else p.rise_m
                slopes.append(math.atan2(signed_h, fin))
            elif p.kind == "slope_up":
                slopes.append(math.radians(p.difficulty))
            elif p.kind == "slope_down":
                slopes.append(-math.radians(p.difficulty))
            else:
                slopes.append(0.0)
        self.mean_slope_rad = torch.tensor(slopes, dtype=torch.float32, device=dev)

        max_x = max(p.profile[-1][0] for p in self.patches)
        self.raycaster = AnalyticProfileRaycaster(
            [p.profile for p in self.patches], self.width_m / 2.0, dev,
            floor_bounds=(FLOOR_X_MIN, max(4.0, max_x), 3.0),
        )
        self._build_segment_edges()
        self.generator = torch.Generator(device=dev).manual_seed(int(stairs.get("layout_seed", 102)) + 17 + seed)

    def _build_segment_edges(self):
        """Map each profile segment to a riser edge index (vertical segments only, else -1)."""
        rc = self.raycaster
        seg_edge = torch.full(rc.seg_x0.shape, -1, dtype=torch.long, device=self.device)
        vertical = rc.seg_valid & (rc.seg_dx.abs() < 1e-6) & (rc.seg_dz.abs() > 1e-6)
        for k in range(self.max_edges):
            match = vertical & self.edges_valid[:, k:k + 1] & ((rc.seg_x0 - self.edges_x[:, k:k + 1]).abs() < 1e-5)
            seg_edge = torch.where(match & (seg_edge < 0), torch.full_like(seg_edge, k), seg_edge)
        self.seg_edge = seg_edge

    def patch_ids(self, kind_idx: torch.Tensor, level: torch.Tensor, variant: torch.Tensor | None = None) -> torch.Tensor:
        if variant is None:
            variant = torch.randint(0, self.variants, kind_idx.shape, device=self.device, generator=self.generator)
        return self.lookup_t[kind_idx, level.clamp(0, self.levels - 1), variant.clamp(0, self.variants - 1)]

    def terrain_height(self, patch_ids: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return self.raycaster.query_height(patch_ids, x, torch.zeros_like(x))

    def step_index_at(self, patch_ids: torch.Tensor, x: torch.Tensor, margin_m: float = 0.0) -> torch.Tensor:
        """Count of valid edges strictly behind `x - margin_m` for each wheel [B, W] (int64)."""
        ex = self.edges_x[patch_ids][:, None, :]
        valid = self.edges_valid[patch_ids][:, None, :]
        passed = valid & (x[..., None] - margin_m > ex)
        return passed.sum(dim=-1)

    def nearest_edge_distance(self, patch_ids: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Minimum horizontal distance |x - edge_x| across valid edges [B, W] (+inf if no edge)."""
        ex = self.edges_x[patch_ids][:, None, :]
        valid = self.edges_valid[patch_ids][:, None, :]
        dist = (x[..., None] - ex).abs().masked_fill(~valid, torch.inf)
        return dist.amin(dim=-1)

    def next_edge(self, patch_ids: torch.Tensor, x: torch.Tensor, lookbehind_m: float = 0.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Next edge ahead of `x` [B, W]: returns (edge_x, signed_rise, exists). Falls back to the last edge."""
        w = x.shape[1]
        ex = self.edges_x[patch_ids][:, None, :].expand(-1, w, -1)
        rise = (self.edges_z1 - self.edges_z0)[patch_ids][:, None, :].expand(-1, w, -1)
        valid = self.edges_valid[patch_ids][:, None, :].expand(-1, w, -1)
        ahead = valid & (ex > x[..., None] - lookbehind_m)
        k_next = torch.where(ahead, ex, torch.full_like(ex, 1e6)).argmin(-1)
        last = (self.edge_count[patch_ids] - 1).clamp_min(0)[:, None].expand_as(k_next)
        k = torch.where(ahead.any(-1), k_next, last)[..., None]
        exists = valid.any(-1)
        return torch.gather(ex, -1, k).squeeze(-1), torch.gather(rise, -1, k).squeeze(-1), exists

    def query_edge_targets(self, patch_ids: torch.Tensor, wheel_x_local: torch.Tensor) -> torch.Tensor:
        """[left_dist/2, right_dist/2, signed_rise_of_leading_wheel_next_edge/0.5, has_edge]."""
        ex, rise, exists = self.next_edge(patch_ids, wheel_x_local, lookbehind_m=0.06)
        dist = ((ex - wheel_x_local) / 2.0).clamp(-1.5, 1.5)
        dist = torch.where(exists, dist, torch.zeros_like(dist))
        lead = wheel_x_local.argmax(-1, keepdim=True)
        lead_rise = (torch.gather(rise, -1, lead).squeeze(-1) / 0.5).clamp(-1.5, 1.5)
        has = exists.any(-1)
        lead_rise = torch.where(has, lead_rise, torch.zeros_like(lead_rise))
        return torch.cat((dist, lead_rise[:, None], has.float()[:, None]), dim=-1)
