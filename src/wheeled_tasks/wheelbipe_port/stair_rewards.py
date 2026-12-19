"""V102 clean stair-climbing reward suite (open-source-derived, independent of V2x/V101 rewards).

References:
- legged_gym / extreme-parkour: horizontal-vs-vertical `wheel_stumble`, `riser_contact`, `edge_contact`.
- Wheel-Legged-Lab: active `swing_clearance` over step edge + distance-ratio curriculum.
- Ascento / alternating biped stepping: dense `stair_progress`, `alternating_step` (retract + forward swing),
  and prolonged `double_flight` suppression on stairs.
- Optional `--allow-leg-support`: exempts leg links from forbidden contact while bounding peak impact.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class StairRewardConfig:
    vel_sigma_m_s: float = 0.35
    heading_sigma_rad: float = 0.35
    yaw_rate_sigma_rad_s: float = 0.55
    height_sigma_m: float = 0.06
    stumble_ratio: float = 2.5
    stumble_min_xy_force_n: float = 6.0
    stumble_force_scale_n: float = 40.0
    riser_force_x_n: float = 6.0
    riser_clearance_tol_m: float = 0.008
    edge_contact_margin_m: float = 0.03
    edge_contact_min_fz_n: float = 8.0
    target_swing_clearance_m: float = 0.035
    clearance_window_before_m: float = 0.16
    clearance_window_after_m: float = 0.06
    max_double_flight_s: float = 0.06
    double_flight_ramp_s: float = 0.10
    pitch_slope_gain: float = 0.0
    attitude_sigma_rad: float = 0.25
    forbidden_force_n: float = 8.0
    leg_support_soft_force_n: float = 120.0
    leg_support_scale_force_n: float = 150.0
    torque_scale_nm: float = 40.0
    joint_acc_scale_rad_s2: float = 400.0
    allow_leg_support: bool = False

    @classmethod
    def from_contract(cls, spec: dict, *, allow_leg_support: bool | None = None,
                      max_double_flight_s: float | None = None) -> "StairRewardConfig":
        rc = spec.get("reward_config", {})
        data = {f.name: rc[f.name] for f in cls.__dataclass_fields__.values() if f.name in rc}
        if allow_leg_support is not None:
            data["allow_leg_support"] = bool(allow_leg_support)
        if max_double_flight_s is not None:
            data["max_double_flight_s"] = float(max_double_flight_s)
        return cls(**data)


@dataclass
class StairStepSignals:
    is_flat: torch.Tensor
    is_flat_jump: torch.Tensor
    is_stairs_up: torch.Tensor
    is_stairs_down: torch.Tensor
    is_step_up: torch.Tensor
    is_step_down: torch.Tensor
    is_slope: torch.Tensor
    jump_permit: torch.Tensor
    must_stop: torch.Tensor
    base_vel_b: torch.Tensor          # [B, 3]
    base_vel_w: torch.Tensor          # [B, 3]
    base_ang_vel_b: torch.Tensor      # [B, 3]
    heading_w: torch.Tensor           # [B]
    projected_gravity_b: torch.Tensor # [B, 3]
    target_speed: torch.Tensor        # [B]
    yaw_cmd: torch.Tensor             # [B]
    target_height: torch.Tensor       # [B]
    dx_world: torch.Tensor            # [B]
    base_z_local: torch.Tensor        # [B]
    ground_z_under_wheels: torch.Tensor  # [B, 2]
    wheel_xyz: torch.Tensor           # [B, 2, 3]
    wheel_bottom_z: torch.Tensor      # [B, 2]
    wheel_extent_x: torch.Tensor      # [B, 2]
    wheel_force_w: torch.Tensor       # [B, 2, 3]
    wheel_body_x: torch.Tensor        # [B, 2]
    next_edge_x: torch.Tensor         # [B, 2]
    next_edge_z0: torch.Tensor        # [B, 2]
    next_edge_z1: torch.Tensor        # [B, 2]
    next_edge_exists: torch.Tensor    # [B, 2]
    nearest_edge_dist: torch.Tensor   # [B, 2]
    mean_slope_rad: torch.Tensor      # [B]
    forbidden_force_max: torch.Tensor # [B]
    leg_support_force_max: torch.Tensor  # [B]
    both_air_s: torch.Tensor          # [B]
    action_delta_sq: torch.Tensor     # [B]
    torque_sq: torch.Tensor           # [B]
    joint_acc_sq: torch.Tensor        # [B]
    step_advance_clean: torch.Tensor  # [B]
    step_advance_scuffed: torch.Tensor  # [B]
    flat_jump_air_delta: torch.Tensor # [B]
    ev_stair_complete: torch.Tensor   # [B] bool
    ev_step_up_complete: torch.Tensor # [B] bool
    ev_flat_jump_complete: torch.Tensor  # [B] bool
    ev_safe_stop: torch.Tensor        # [B] bool
    ev_terminated: torch.Tensor       # [B] bool
    exploded: torch.Tensor            # [B] bool
    step_dt: float
    scuff_curriculum_scale: float = 1.0


def detect_riser_scuff(
    wheel_x: torch.Tensor,
    wheel_extent_x: torch.Tensor,
    wheel_bottom_z: torch.Tensor,
    wheel_force_x: torch.Tensor,
    edge_x: torch.Tensor,
    edge_z0: torch.Tensor,
    edge_z1: torch.Tensor,
    edge_exists: torch.Tensor,
    cfg: StairRewardConfig,
) -> torch.Tensor:
    """Per-wheel boolean mask `[B, 2]` indicating a wheel scraping an upward vertical riser."""
    upward = edge_exists & (edge_z1 > edge_z0 + 0.02)
    at_riser = (wheel_x + wheel_extent_x >= edge_x - 0.02) & (wheel_x <= edge_x + 0.02)
    below_lip = wheel_bottom_z < (edge_z1 - cfg.riser_clearance_tol_m)
    pushed_back = wheel_force_x < -cfg.riser_force_x_n
    return upward & at_riser & below_lip & pushed_back


def body_roll_pitch_from_gravity(projected_gravity_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute body (roll, pitch) in radians from normalized gravity vector in base_link frame.

    When upright, g_b = (0, 0, -1). Nose-down pitch gives g_bx > 0 -> pitch > 0;
    nose-up pitch gives g_bx < 0 -> pitch < 0. Right-wing-down roll gives g_by < 0 -> roll > 0.
    """
    gx, gy, gz = projected_gravity_b.unbind(-1)
    denom = (-gz).clamp_min(1e-4)
    roll = torch.atan2(-gy, denom)
    pitch = torch.atan2(gx, torch.hypot(gy, denom))
    return roll, pitch


class StairRewardComputer:
    """Computes unweighted per-second reward terms for V102 (weights & step_dt applied by env)."""

    def __init__(self, cfg: StairRewardConfig):
        self.cfg = cfg

    def compute(self, s: StairStepSignals) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Return (reward_terms, diagnostics) where diagnostics holds per-wheel scuff & clearance."""
        c = self.cfg
        valid = (~s.exploded).float()
        is_stairs = s.is_stairs_up | s.is_stairs_down
        is_corridor = ~s.is_flat

        # 1. Task tracking: forward speed, yaw/heading alignment, dense corridor progress.
        corridor_align = torch.where(is_corridor, s.heading_w.cos().clamp(0.0, 1.0), torch.ones_like(s.heading_w))
        v_cmd = torch.where(s.must_stop, torch.zeros_like(s.target_speed), s.target_speed)
        v_actual = torch.where(is_corridor, s.base_vel_w[:, 0], s.base_vel_b[:, 0])
        vel_err = v_actual - v_cmd
        vel_tracking = torch.exp(-(vel_err / c.vel_sigma_m_s).square()) * corridor_align

        desired_wz = torch.where(is_corridor, (-1.5 * s.heading_w).clamp(-1.0, 1.0), s.yaw_cmd)
        wz_err = s.base_ang_vel_b[:, 2] - desired_wz
        yaw_sq = torch.where(
            is_corridor,
            (s.heading_w / c.heading_sigma_rad).square() + (wz_err / c.yaw_rate_sigma_rad_s).square(),
            (wz_err / c.yaw_rate_sigma_rad_s).square(),
        )
        yaw_tracking = torch.exp(-yaw_sq)

        progress_norm = (s.dx_world / max(s.step_dt, 1e-4) / 0.6).clamp(-1.0, 1.5)
        stair_progress = progress_norm * ((is_stairs | s.is_step_up | s.is_step_down | s.is_slope) & ~s.must_stop).float()

        # 2. Zero-scuff / anti-riser contact penalties (legged_gym + extreme-parkour).
        f_xy = torch.hypot(s.wheel_force_w[..., 0], s.wheel_force_w[..., 1])
        f_z = s.wheel_force_w[..., 2]
        stumble_excess = (f_xy - c.stumble_ratio * f_z.abs()).clamp_min(0.0)
        stumble_active = (f_xy > c.stumble_min_xy_force_n) & (is_stairs | s.is_step_up)[:, None]
        wheel_stumble = torch.where(
            stumble_active,
            (stumble_excess / c.stumble_force_scale_n).clamp(0.0, 1.0),
            torch.zeros_like(f_xy),
        ).mean(dim=-1)

        riser_scuff = detect_riser_scuff(
            s.wheel_xyz[..., 0], s.wheel_extent_x, s.wheel_bottom_z, s.wheel_force_w[..., 0],
            s.next_edge_x, s.next_edge_z0, s.next_edge_z1, s.next_edge_exists, c,
        )
        riser_contact = riser_scuff.float().mean(dim=-1)

        on_edge = (
            (is_stairs | s.is_step_up | s.is_step_down)[:, None]
            & (f_z > c.edge_contact_min_fz_n)
            & (s.nearest_edge_dist < c.edge_contact_margin_m)
        )
        edge_contact = on_edge.float().mean(dim=-1)

        # 3. Active swing-wheel clearance over upward riser edge (Wheel-Legged-Lab).
        wx = s.wheel_xyz[..., 0]
        upward_edge = s.next_edge_exists & (s.next_edge_z1 > s.next_edge_z0 + 0.02)
        in_clear_win = (
            upward_edge
            & (wx >= s.next_edge_x - c.clearance_window_before_m)
            & (wx <= s.next_edge_x + c.clearance_window_after_m)
            & (s.is_stairs_up | (s.is_step_up & s.jump_permit))[:, None]
        )
        clearance = s.wheel_bottom_z - s.next_edge_z1
        swinging = f_z < 8.0
        pos_clear = (clearance / c.target_swing_clearance_m).clamp(0.0, 1.0) * swinging.float()
        close_riser = (wx >= s.next_edge_x - 0.09) & swinging
        neg_clear = (clearance / 0.10).clamp(-1.0, 0.0) * close_riser.float()
        swing_clearance = torch.where(in_clear_win, pos_clear + neg_clear, torch.zeros_like(clearance)).mean(dim=-1)

        # 4. Human-like alternating retract + forward-swing gait reward on stairs.
        loaded = f_z > 20.0
        unloaded = f_z < 5.0
        left_swing = unloaded[:, 0] & loaded[:, 1]
        right_swing = unloaded[:, 1] & loaded[:, 0]
        dz_l = (s.wheel_bottom_z[:, 0] - s.wheel_bottom_z[:, 1]).clamp(0.0, 0.25) / 0.15
        dz_r = (s.wheel_bottom_z[:, 1] - s.wheel_bottom_z[:, 0]).clamp(0.0, 0.25) / 0.15
        fwd_l = (s.wheel_body_x[:, 0] - s.wheel_body_x[:, 1]).clamp(0.0, 0.20) / 0.10
        fwd_r = (s.wheel_body_x[:, 1] - s.wheel_body_x[:, 0]).clamp(0.0, 0.20) / 0.10
        alt_score = (
            left_swing.float() * (0.5 * dz_l.clamp(0.0, 1.0) + 0.5 * fwd_l.clamp(0.0, 1.0))
            + right_swing.float() * (0.5 * dz_r.clamp(0.0, 1.0) + 0.5 * fwd_r.clamp(0.0, 1.0))
        )
        alternating_step = alt_score * (is_stairs & ~s.must_stop).float()

        # 5. Prolonged double-flight penalty (suppressed on flat_jump & jump-permitted step_up).
        no_jump_lane = is_stairs | s.is_flat | s.is_slope | (s.is_step_up & ~s.jump_permit)
        double_flight = (
            no_jump_lane.float()
            * ((s.both_air_s - c.max_double_flight_s) / max(c.double_flight_ramp_s, 1e-3)).clamp(0.0, 1.0)
        )

        # 6. Attitude (gimbal-like roll + slope-relative pitch), terrain-relative height, smoothness.
        # Gate attitude & height by forward motion when speed command > 0.05 so standing still cannot farm points.
        motion_gate = torch.where(
            v_cmd > 0.05,
            (v_actual / (0.35 * v_cmd).clamp_min(0.05)).clamp(0.15, 1.0),
            torch.ones_like(v_cmd),
        )
        roll, pitch = body_roll_pitch_from_gravity(s.projected_gravity_b)
        target_pitch = -c.pitch_slope_gain * s.mean_slope_rad  # slope up -> slight nose-up if gain > 0
        att_err_sq = (roll / c.attitude_sigma_rad).square() + ((pitch - target_pitch) / c.attitude_sigma_rad).square()
        attitude = torch.exp(-att_err_sq) * corridor_align * motion_gate

        rel_h = s.base_z_local - s.ground_z_under_wheels.mean(dim=-1)
        height_err = (rel_h - s.target_height).abs()
        base_height = torch.exp(-(height_err / c.height_sigma_m).square()) * (~s.is_flat_jump).float() * motion_gate

        action_rate = s.action_delta_sq.clamp(0.0, 1.0)
        joint_torque = (s.torque_sq / (c.torque_scale_nm ** 2)).clamp(0.0, 1.0)
        joint_acc = (s.joint_acc_sq / (c.joint_acc_scale_rad_s2 ** 2)).clamp(0.0, 1.0)
        forbidden_contact = (s.forbidden_force_max > c.forbidden_force_n).float()
        if c.allow_leg_support:
            leg_support_impact = (
                ((s.leg_support_force_max - c.leg_support_soft_force_n) / c.leg_support_scale_force_n).clamp(0.0, 1.0)
            )
        else:
            leg_support_impact = torch.zeros_like(s.leg_support_force_max)

        # 7. Step & episode milestone events (normalized by step_dt so weights equal per-event value).
        inv_dt = 1.0 / max(s.step_dt, 1e-4)
        terms = dict(
            vel_tracking=valid * vel_tracking,
            yaw_tracking=valid * yaw_tracking,
            stair_progress=valid * stair_progress,
            wheel_stumble=valid * wheel_stumble * s.scuff_curriculum_scale,
            riser_contact=valid * riser_contact * s.scuff_curriculum_scale,
            edge_contact=valid * edge_contact * s.scuff_curriculum_scale,
            swing_clearance=valid * swing_clearance,
            alternating_step=valid * alternating_step,
            double_flight=valid * double_flight,
            attitude=valid * attitude,
            base_height=valid * base_height,
            action_rate=valid * action_rate,
            joint_torque=valid * joint_torque,
            joint_acc=valid * joint_acc,
            forbidden_contact=valid * forbidden_contact,
            leg_support_impact=valid * leg_support_impact,
            flat_jump_air=valid * s.flat_jump_air_delta * inv_dt,
            stair_step_clean=valid * s.step_advance_clean * inv_dt,
            stair_step_scuffed=valid * s.step_advance_scuffed * inv_dt,
            stair_complete=valid * s.ev_stair_complete.float() * inv_dt,
            step_up_complete=valid * s.ev_step_up_complete.float() * inv_dt,
            flat_jump_complete=valid * s.ev_flat_jump_complete.float() * inv_dt,
            safe_stop=valid * s.ev_safe_stop.float() * inv_dt,
            termination=valid * (s.ev_terminated & ~s.exploded).float() * inv_dt,
        )
        diag = dict(
            riser_scuff=riser_scuff,
            swing_clearance_m=torch.where(in_clear_win, clearance, torch.full_like(clearance, math.nan)),
            roll_rad=roll,
            pitch_rad=pitch,
        )
        return terms, diag
