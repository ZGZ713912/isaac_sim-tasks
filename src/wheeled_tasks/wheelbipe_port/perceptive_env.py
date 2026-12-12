"""V101 unified perceptive locomotion environment (no FSM; jump_permit protocol; 15 Hz/1 ms ToF)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import isaaclab.sim as sim
from isaaclab.utils.math import quat_apply, quat_from_euler_xyz
import torch

from .auto_jump import support_geometry
from .auto_jump_landing import LANDING, LandingMonitor
from .elevation_map import EgocentricElevationMap, ElevationMapConfig
from .environment import WheelbipePortEnv
from .motion import PolicyHistory
from .perceptive_curriculum import (
    FLAT, FLAT_JUMP, SLOPE_DOWN, SLOPE_UP, STEP_DOWN, STEP_UP, TERRAIN_KINDS,
    GameCurriculum, NumericalSafetyGuard, TerrainBank, corridor_motion_factors, patch_mesh,
)
from .perceptive_networks import PerceptiveObsLayout
from .perceptive_tof import (
    AsyncToFTransport, PerceptiveToFConfig, measure_noisy_ranges, register_tof_frame, register_tof_origin,
)
from .tof_array import rolling_twist, rotate_planar


V101_CONTRACT_FILE = Path(__file__).resolve().parents[3]/"contracts/wheelbipe_perceptive_v101.json"
V101_SPEC = json.loads(V101_CONTRACT_FILE.read_text())


class PerceptiveTerrainEnv(WheelbipePortEnv):
    """End-to-end perceptive wheel-legged environment without a step-jump state machine."""

    def __init__(
        self,
        cfg,
        spec: dict,
        tof_cfg: PerceptiveToFConfig,
        layout: PerceptiveObsLayout,
        active_kinds: tuple[str, ...],
        *,
        fixed_level: int | None = None,
        blind: bool = False,
        map_dropout_prob: float = 0.0,
        map_shift_cells: int = 0,
        record_episodes: bool = False,
        render_mode: str | None = None,
    ):
        self.v101_spec = spec
        self.tof_cfg = tof_cfg
        self.layout = layout
        self.active_kinds = active_kinds
        self.fixed_level = fixed_level
        self.blind = blind
        self.map_dropout_prob = map_dropout_prob
        self.map_shift_cells = map_shift_cells
        self.episodes = [] if record_episodes else None
        self._v101_ready = False
        self.bank = None
        super().__init__(cfg, render_mode=render_mode)

        self.bank = TerrainBank(spec, self.device)
        self.curriculum = GameCurriculum(
            self.num_envs, active_kinds, self.bank.levels, self.device,
            seed=cfg.seed, fixed_level=fixed_level,
        )
        self.safety_guard = NumericalSafetyGuard(spec)
        self.map_cfg = layout.map_cfg
        self.elevation_map = EgocentricElevationMap(self.num_envs, self.device, self.map_cfg)
        self.proprio_history = PolicyHistory(
            self.num_envs, layout.proprio_frames, layout.proprio_frame_dim, self.device
        )
        self.transport = AsyncToFTransport(self.num_envs, self.device, tof_cfg, seed=cfg.seed)
        self.generator = torch.Generator(device=self.device).manual_seed(cfg.seed + 7717)

        # Per-env mounting pitch perturbation (zero in ideal/nominal stages, active in P4).
        if tof_cfg.pitch_error_deg > 0.0:
            offsets = (torch.rand(self.num_envs, device=self.device, generator=self.generator) * 2.0 - 1.0) * tof_cfg.pitch_error_deg
            rays_list = [tof_cfg.rays(float(d)) for d in offsets.cpu().tolist()]
            self.rays_body = torch.tensor(rays_list, dtype=torch.float32, device=self.device).reshape(self.num_envs, -1, 3)
        else:
            self.rays_body = torch.from_numpy(tof_cfg.rays()).to(self.device).reshape(-1, 3)
        self.rays_grid = torch.from_numpy(tof_cfg.rays()).to(self.device)  # Nominal calibration rays for registration.
        self.lens_body = torch.tensor(tof_cfg.position_m, dtype=torch.float32, device=self.device)

        self.encoder = self.asset.encoder_geometry(self.device)
        self.hip_axes = torch.stack((self.encoder.side0_hip_axis_b, self.encoder.side1_hip_axis_b))
        self.wheel_axes = torch.stack((self.encoder.side0_wheel_axis_b, self.encoder.side1_wheel_axis_b))
        self.encoder_ids = [self.motor_ids[i] for i in (0, 1, 3, 4)]
        self.wheel_obs_ids = [4 + i for i in self.wheel_target_order]
        self.wheel_sensor_ids = [self._find_contact_sensor_indices(n)[0] for n in ("left_wheel_link", "right_wheel_link")]
        self.body_sensor_ids = [i for i in range(len(self.contact_sensor.body_names)) if i not in self.wheel_sensor_ids]
        names = ("L_link3", "R_link3")
        self.wheel_body_ids = [self.robot.cad_body_names.index(n) for n in names]
        shapes = {b["name"]: b["collisions"][0] for b in self.asset.spec["bodies"]}
        transforms = torch.tensor([shapes[n]["origin"] for n in names], dtype=torch.float32, device=self.device)
        self.wheel_offset, self.wheel_axis = transforms[:, :3, 3], transforms[:, :3, 2]
        self.radius = torch.tensor([shapes[n]["radius"] for n in names], dtype=torch.float32, device=self.device)
        self.half_width = torch.tensor([shapes[n]["length"] / 2.0 for n in names], dtype=torch.float32, device=self.device)
        axes = {joint["name"]: joint["axis"] for joint in self.asset.spec["joints"]}
        self.wheel_sign = torch.tensor([1.0 if axes[n][2] > 0.0 else -1.0 for n in ("L_joint3", "R_joint3")],
                                       dtype=torch.float32, device=self.device)
        self.landing = LandingMonitor(
            self.num_envs, self.device, self.physics_dt,
            float(spec["deck_depth_m"]), float(spec["terrain_width_m"]),
        )
        self.speed_ranges = torch.tensor(
            [spec["course"]["approach_speed_m_s"][k] for k in TERRAIN_KINDS],
            dtype=torch.float32, device=self.device,
        )

        # Per-env dynamic state.
        z = torch.zeros(self.num_envs, device=self.device)
        b_false = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.patch_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.sim_time_s = z.clone()
        self.speed = z.clone()
        self.yaw_cmd = z.clone()
        self.target_height = torch.full_like(z, float(spec["standing_height_m"]))
        self.jump_permit = b_false.clone()
        self.flat_jump_active = b_false.clone()
        self.flat_jump_apex = z.clone()
        self.flat_jump_peak_clearance = z.clone()
        self.spawn_x = z.clone()
        self.last_x = z.clone()
        self.travel = z.clone()
        self.air_ticks = z.clone()
        self.support_ticks = z.clone()
        self.stop_ticks = z.clone()
        self.best_clearance = z.clone()
        self.clearance_delta = z.clone()
        self.flat_air_delta = z.clone()
        self.landing_force = z.clone()
        self.step_landing_impact = z.clone()
        self.airborne = b_false.clone()
        self.collision = b_false.clone()
        self.exploded = b_false.clone()
        self.succeeded = b_false.clone()
        self.safe_stopped = b_false.clone()
        self.paid_touchdown = b_false.clone()
        self.paid_collision = b_false.clone()
        self.paid_success = b_false.clone()
        self.paid_safe_stop = b_false.clone()
        self.paid_flat_jump = b_false.clone()
        self.wheel_force = torch.zeros((self.num_envs, 2), device=self.device)
        self.wheel_xyz = torch.zeros((self.num_envs, 2, 3), device=self.device)
        self.odom = torch.zeros((self.num_envs, 3), device=self.device)
        self.prev_odom = torch.zeros((self.num_envs, 3), device=self.device)
        self.prev_twist = torch.zeros((self.num_envs, 3), device=self.device)
        self.last_odom_time = z.clone()
        self.last_support_height = torch.full_like(z, float(spec["standing_height_m"]))
        self.odom_gyro_bias = torch.zeros(self.num_envs, device=self.device)
        self.ctrl_slots = torch.zeros((self.num_envs, 7), device=self.device)
        self._v101_ready = True

    def _spawn_task_terrain(self):
        from pxr import Gf, UsdGeom, UsdPhysics, Vt

        material = "/World/V101TerrainMaterial"
        self.cfg.terrain.physics_material.func(material, self.cfg.terrain.physics_material)
        stage = self.sim.stage
        bank = TerrainBank(self.v101_spec, "cpu")
        root_path = self.cfg.terrain.prim_path + "/V101TerrainBank"
        UsdGeom.Xform.Define(stage, root_path)
        for patch in bank.patches:
            if patch.rise_m <= 0.0:
                continue
            points, faces = patch_mesh(patch, bank.width_m, include_floor=False)
            path = f"{root_path}/patch_{patch.patch_id:03d}_{patch.kind}_L{patch.level}"
            mesh = UsdGeom.Mesh.Define(stage, path)
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
            mesh.CreateFaceVertexCountsAttr([3] * len(faces))
            mesh.CreateFaceVertexIndicesAttr(faces.flatten().tolist())
            mesh.CreateSubdivisionSchemeAttr("none")
            mesh.CreateDisplayColorAttr([(0.44, 0.42, 0.36)])
            mesh.AddTranslateOp().Set(Gf.Vec3d(patch.origin_xy[0], patch.origin_xy[1], 0.0))
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("none")
            sim.bind_physics_material(path, material, stage=stage)

    def _on_command_updated(self):
        super()._on_command_updated()
        if not self._v101_ready:
            return
        self.command.zero_()
        self.command[:, 0] = self.speed
        self.command[:, 2] = self.yaw_cmd
        self.height_cmd.copy_(self.target_height)
        self.command_generator.is_standing_env.copy_(
            (self.command[:, 0].abs() < 1e-4) & (self.command[:, 2].abs() < 1e-4)
        )
        self.command_generator.is_heading_env.zero_()
        self.command_generator.special_mode_id.fill_(-1)
        self.ctrl_slots.zero_()
        self.ctrl_slots[:, 0] = (~self.jump_permit).float()
        self.ctrl_slots[:, 1] = self.jump_permit.float()
        self.ctrl_slots[:, 2] = self.flat_jump_active.float()
        self.ctrl_slots[:, 3] = self.flat_jump_apex

    def _get_ctrl_mode_obs_raw(self):
        if not self._v101_ready:
            return torch.zeros((self.num_envs, 7), device=self.device)
        return self.ctrl_slots.clone()

    def _custom_reset_random(self, ids):
        super()._custom_reset_random(ids)
        if not self._v101_ready or len(ids) == 0:
            return
        kinds = self.curriculum.kind[ids]
        levels = self.curriculum.level[ids]
        pids = self.bank.patch_ids(kinds, levels)
        self.patch_ids[ids] = pids
        origins = self.bank.origins[pids]
        self.terrain.env_origins[ids] = origins

        n = len(ids)
        r = torch.rand((n, 6), device=self.device, generator=self.generator)
        low, high = self.speed_ranges[kinds].unbind(-1)
        speed = torch.lerp(low, high, r[:, 0])
        speed = speed.masked_fill((kinds == FLAT) & (r[:, 0] < 0.15), 0.0)
        self.speed[ids] = speed

        # Sample yaw command on flat lanes; keep straight command on narrow corridors.
        yaw_cmd = ((2.0 * r[:, 1] - 1.0) * 0.6) * (kinds == FLAT).float()
        self.yaw_cmd[ids] = yaw_cmd

        # Standing height variation on flat; nominal on obstacles.
        base_h = float(self.v101_spec["standing_height_m"])
        h_cmd = torch.where(kinds == FLAT, 0.25 + 0.09 * r[:, 2], torch.full_like(speed, base_h))
        self.target_height[ids] = h_cmd

        # Jump permit protocol (no FSM): permitted on flat_jump and most step_up; forbidden on a fraction of tall step_up.
        rise = self.bank.rises[pids]
        tall_step = (kinds == STEP_UP) & (rise > float(self.v101_spec["rollable_step_limit_m"]))
        forbid = tall_step & (r[:, 3] < float(self.v101_spec["course"]["no_permit_step_fraction"]))
        permit = (kinds == FLAT_JUMP) | ((kinds == STEP_UP) & ~forbid)
        self.jump_permit[ids] = permit
        self.flat_jump_active[ids] = (kinds == FLAT_JUMP)
        self.flat_jump_apex[ids] = torch.where(kinds == FLAT_JUMP, 0.14 + 0.12 * r[:, 4], torch.zeros_like(speed))

        start_lo, start_hi = self.v101_spec["course"]["start_distance_m"]
        non_flat = (kinds != FLAT) & (kinds != FLAT_JUMP)
        x = torch.where(non_flat, -start_lo - (start_hi - start_lo) * r[:, 4], -8.0 + 2.0 * r[:, 4])
        y = (r[:, 5] - 0.5) * 0.16
        self.spawn_x[ids] = x
        self.last_x[ids] = x
        leg_h = (h_cmd - self.radius.mean()).clamp(0.16, 0.30)
        joints = self.reset_lookup.sample(leg_h[:, None].expand(-1, 2), torch.zeros((n, 2), device=self.device))
        root = self.robot.data.default_root_state[ids].clone()
        root[:, :3] = origins
        root[:, 0] += x
        root[:, 1] += y
        yaw_deg = float(self.v101_spec["course"]["spawn_yaw_deg"])
        spawn_yaw = (2.0 * r[:, 1] - 1.0) * math.radians(yaw_deg) * (kinds == STEP_UP).float()
        root[:, 3:7] = quat_from_euler_xyz(torch.zeros_like(spawn_yaw), torch.zeros_like(spawn_yaw), spawn_yaw)
        raised = (kinds == SLOPE_DOWN) | (kinds == STEP_DOWN)
        root[:, 2] += torch.where(raised, rise, torch.zeros_like(rise)) - self.collision_support.minimum_z(joints, root[:, 3:7]) + 0.002
        root[:, 7:] = 0.0
        self.robot.write_joint_state_to_sim(joints, torch.zeros_like(joints), None, ids)
        self.robot.write_root_state_to_sim(root, ids)
        self.predefined_reset_ground_zero_torque_until_time[ids] = 0.0

        self.proprio_history.reset(ids)
        self.elevation_map.reset(ids)
        self.transport.reset(ids)
        self.landing.reset(ids)
        self.sim_time_s[ids] = 0.0
        self.last_odom_time[ids] = 0.0
        self.odom[ids] = 0.0
        self.prev_odom[ids] = 0.0
        self.prev_twist[ids] = 0.0
        self.last_support_height[ids] = h_cmd
        if self.tof_cfg.gyro_bias_std > 0.0:
            self.odom_gyro_bias[ids] = torch.randn(n, device=self.device, generator=self.generator) * self.tof_cfg.gyro_bias_std
        else:
            self.odom_gyro_bias[ids] = 0.0

        for name in (
            "travel", "air_ticks", "support_ticks", "stop_ticks", "best_clearance",
            "clearance_delta", "flat_air_delta", "flat_jump_peak_clearance",
            "landing_force", "step_landing_impact", "airborne", "collision", "exploded",
            "succeeded", "safe_stopped", "paid_touchdown", "paid_collision",
            "paid_success", "paid_safe_stop", "paid_flat_jump", "wheel_force", "wheel_xyz",
        ):
            getattr(self, name)[ids] = 0
        self._on_command_updated()

    def _compute_odometry_and_support(self):
        q = self.obs_joint_pos[:, self.leg_target_order] + self.default_joint_pos[:, self.encoder_ids]
        dq = self.obs_joint_vel[:, self.leg_target_order]
        geometry = self.encoder(q, dq)
        gyro = self.obs_root_ang_vel_b
        gravity, height, _ = support_geometry(
            self.obs_projected_gravity_b, geometry["wheel_body_m"],
            geometry["wheel_body_velocity_m_s"], gyro, self.radius,
        )
        valid = geometry["valid"].all(-1) & (gravity[:, 2] < -0.55)
        twist = rolling_twist(
            geometry, gravity, gyro, self.hip_axes, self.wheel_axes, dq,
            self.obs_joint_vel[:, self.wheel_obs_ids], self.radius,
        )
        if self.tof_cfg.odom_slip_std > 0.0:
            slip_noise = torch.randn((self.num_envs, 2), device=self.device, generator=self.generator) * self.tof_cfg.odom_slip_std
            twist = twist.clone()
            twist[:, :2] = twist[:, :2] * (1.0 + slip_noise)
        if self.tof_cfg.gyro_bias_std > 0.0:
            twist = twist.clone()
            twist[:, 2] = twist[:, 2] + self.odom_gyro_bias
        return gravity, height.mean(-1), twist, valid

    def _integrate_odometry(self, twist: torch.Tensor, valid: torch.Tensor):
        dt = (self.sim_time_s - self.last_odom_time).clamp_min(0.0)
        safe_twist = torch.where(valid[:, None] & torch.isfinite(twist).all(-1, keepdim=True),
                                 twist, torch.zeros_like(twist))
        motion = 0.5 * (self.prev_twist + safe_twist) * dt[:, None]
        yaw_mid = self.odom[:, 2] + 0.5 * motion[:, 2]
        self.odom[:, :2] += rotate_planar(motion[:, :2], yaw_mid)
        self.odom[:, 2] += motion[:, 2]
        self.prev_twist.copy_(safe_twist)
        self.last_odom_time.copy_(self.sim_time_s)

    def _step_tof_substep(self):
        """Asynchronous 15 Hz ToF sampling & 1 ms delivery inside physics substep."""
        due = self.transport.due_mask(self.sim_time_s)
        if due.any():
            gravity, sup_h, twist, valid = self._compute_odometry_and_support()
            self._integrate_odometry(twist, valid)
            root = self.robot.data.root_link_pose_w
            base_local = root[:, :3] - self.terrain.env_origins
            radial = self.bank.raycaster.cast_rays(
                self.patch_ids, base_local, root[:, 3:7], self.rays_body,
                self.lens_body, self.tof_cfg.near_m, self.tof_cfg.far_m,
            ).reshape(self.num_envs, self.tof_cfg.rows, self.tof_cfg.columns)
            measured = measure_noisy_ranges(radial, self.tof_cfg, self.generator)
            pose = torch.cat((self.odom, sup_h[:, None], gravity), dim=-1)
            self.transport.enqueue(due, self.sim_time_s, measured, pose, root, valid)
        self.transport.deliver(self.sim_time_s)

    def _apply_action(self):
        super()._apply_action()
        if not self._v101_ready:
            return
        self.sim_time_s += self.physics_dt
        self._step_tof_substep()

        data = self.robot.data
        q = data.body_link_quat_w[:, self.wheel_body_ids]
        centers = (
            data.body_link_pos_w[:, self.wheel_body_ids] - self.terrain.env_origins[:, None]
            + quat_apply(q, self.wheel_offset.expand(self.num_envs, -1, -1))
        )
        axis = quat_apply(q, self.wheel_axis.expand(self.num_envs, -1, -1))
        extent = (
            self.radius[:, None] * (1.0 - axis.square()).clamp_min(0.0).sqrt()
            + self.half_width[:, None] * axis.abs()
        )
        self.wheel_xyz = centers
        force = self.contact_sensor.data.net_forces_w
        self.wheel_force = force[:, self.wheel_sensor_ids, 2]
        air = (self.wheel_force < 3.0).all(-1)
        self.air_ticks = torch.where(air, self.air_ticks + 1.0, torch.zeros_like(self.air_ticks))
        self.airborne |= (self.air_ticks >= 3.0) & (data.root_lin_vel_w[:, 2] > 0.08)

        kinds = self.curriculum.kind
        rise = self.bank.rises[self.patch_ids]
        step = kinds == STEP_UP
        drop = kinds == STEP_DOWN
        fjump = kinds == FLAT_JUMP
        x = centers[..., 0]
        bottom = centers[..., 2] - extent[..., 2]
        clearance = bottom - rise[:, None]

        # Riser collision check for step_up.
        strikes = (
            (x + extent[..., 0] >= -0.02) & (x < 0.015) & (clearance < -0.005)
            & (force[:, self.wheel_sensor_ids, 0] < -8.0)
        ).any(-1)
        age = self.sim_time_s
        self.collision |= (age > 0.12) & (
            (force[:, self.body_sensor_ids].norm(dim=-1).amax(-1) > 8.0) | (step & strikes)
        )
        calm = (data.projected_gravity_b[:, 2] < -0.97) & (data.root_lin_vel_w[:, 2].abs() < 0.28)

        # Step-up landing monitor (only when jump_permit or rollable step).
        self.landing.observe(
            age=age, active=step & self.jump_permit, airborne=self.airborne,
            wheel_xy=centers[..., :2], extent_xy=extent[..., :2],
            height_error=clearance, force_z=self.wheel_force, calm=calm,
        )
        # Rollable step_up (<= rollable_step_limit_m) can succeed without going airborne.
        rollable = step & (rise <= float(self.v101_spec["rollable_step_limit_m"]))
        on_upper_deck = (
            (x - extent[..., 0] >= 0.06).all(-1)
            & (x + extent[..., 0] <= float(self.v101_spec["deck_depth_m"]) - 0.04).all(-1)
            & (clearance.abs() < 0.03).all(-1)
        )
        rolled_ok = rollable & on_upper_deck & (self.wheel_force > 4.0).all(-1) & calm
        jumped_ok = (
            step & self.jump_permit & self.landing.clears_edge
            & self.landing.safe_touchdown & self.landing.stable_inside
        )
        self.succeeded |= (jumped_ok | rolled_ok) & ~self.collision

        # Safe-stop detection when jump_permit == 0 before an unrollable step_up.
        must_stop = step & ~self.jump_permit & (rise > float(self.v101_spec["rollable_step_limit_m"]))
        in_stop_zone = (x.amax(-1) > -0.90) & (x.amax(-1) < -0.04) & (data.root_lin_vel_b[:, 0].abs() < 0.15) & calm
        self.stop_ticks = torch.where(must_stop & in_stop_zone & ~self.collision, self.stop_ticks + 1.0, torch.zeros_like(self.stop_ticks))
        self.safe_stopped |= (self.stop_ticks * self.physics_dt >= 0.30)
        self.succeeded |= self.safe_stopped & ~self.collision

        # Flat-jump clearance & calm landing success.
        flat_clear = bottom.amin(-1).clamp_min(0.0) * fjump.float() * (~self.collision).float()
        next_flat_peak = torch.maximum(self.flat_jump_peak_clearance, flat_clear)
        self.flat_air_delta += (next_flat_peak - self.flat_jump_peak_clearance) / self.flat_jump_apex.clamp_min(0.10)
        self.flat_jump_peak_clearance = next_flat_peak
        flat_landed = (
            fjump & (self.flat_jump_peak_clearance >= 0.75 * self.flat_jump_apex)
            & (self.wheel_force > 4.0).all(-1) & calm & ~self.collision
        )
        self.succeeded |= flat_landed

        # Step-down & ramps.
        on_lower_deck = drop & (x - extent[..., 0] >= 0.06).all(-1) & (bottom.abs() < 0.03).all(-1)
        peak_f = self.wheel_force.sum(-1)
        self.landing_force = torch.where(on_lower_deck, torch.maximum(self.landing_force, peak_f), self.landing_force)
        self.step_landing_impact = torch.maximum(self.step_landing_impact, torch.where(on_lower_deck, peak_f, torch.zeros_like(peak_f)))
        stable_drop = on_lower_deck & (self.wheel_force > 4.0).all(-1) & calm
        self.support_ticks = torch.where(stable_drop, self.support_ticks + 1.0, torch.zeros_like(self.support_ticks))
        self.succeeded |= (self.support_ticks * self.physics_dt >= LANDING["minimum_stable_support_s"]) & ~self.collision

        ramp = (kinds == SLOPE_UP) | (kinds == SLOPE_DOWN)
        self.succeeded |= (
            ramp & (x - extent[..., 0] > float(self.v101_spec["ramp_length_m"]) + 0.15).all(-1)
            & (self.wheel_force > 4.0).all(-1) & ~self.collision
        )

        # Dense step-up clearance progress.
        approach = ((x.amin(-1) + 0.55) / 0.60).clamp(0.0, 1.0)
        fraction = ((bottom.amin(-1) + 0.015) / (rise + 0.015).clamp_min(0.03)).clamp(0.0, 1.0)
        next_clearance = torch.maximum(
            self.best_clearance,
            approach * fraction * (step & self.jump_permit).float() * (~self.collision).float(),
        )
        self.clearance_delta += next_clearance - self.best_clearance
        self.best_clearance = next_clearance

    def _build_tof_history_obs(self, gravity: torch.Tensor) -> torch.Tensor:
        h = self.layout.active_tof_frames
        depth = self.transport.history[:, :h]
        poses = self.transport.pose_history[:, :h]
        times = self.transport.history_times[:, :h]
        xy, z, valid = register_tof_frame(depth, self.rays_grid, self.lens_body, poses, self.odom, gravity)
        slot = times >= 0.0
        age = torch.where(slot, (self.sim_time_s[:, None] - times).clamp(0.0, 3.0), torch.zeros_like(times))
        valid = valid & slot[..., None, None]
        feats = torch.stack((
            depth.masked_fill(~valid, 0.0) / self.tof_cfg.far_m,
            valid.float(),
            xy[..., 0].masked_fill(~valid, 0.0) / self.tof_cfg.far_m,
            xy[..., 1].masked_fill(~valid, 0.0) / self.tof_cfg.far_m,
            z.masked_fill(~valid, 0.0) / 0.5,
        ), dim=2).clamp(-2.0, 2.0)
        return torch.cat((feats.flatten(2), (age / 2.0)[..., None], slot.float()[..., None]), dim=-1).flatten(1)

    def _get_observations(self):
        obs = super()._get_observations()
        if not self._v101_ready:
            return obs

        # Update odometry & egocentric elevation map on policy boundary.
        gravity, sup_h, twist, odom_ok = self._compute_odometry_and_support()
        self._integrate_odometry(twist, odom_ok)
        delta_world = self.odom[:, :2] - self.prev_odom[:, :2]
        delta_body = rotate_planar(delta_world, -self.prev_odom[:, 2])
        dyaw = self.odom[:, 2] - self.prev_odom[:, 2]
        dz_sup = sup_h - self.last_support_height
        wheel_speed = self.robot.data.joint_vel[:, [self.motor_ids[i] for i in (2, 5)]] * self.radius * self.wheel_sign
        slip_mag = (wheel_speed.mean(-1) - twist[:, 0]).abs()
        self.elevation_map.predict_motion(
            delta_body[:, 0], delta_body[:, 1], dyaw, self.step_dt,
            slip_mag=slip_mag, airborne=self.airborne, dz_support=dz_sup,
        )
        self.prev_odom.copy_(self.odom)
        self.last_support_height.copy_(sup_h)

        fresh = self.transport.consume_fresh()
        if fresh.any():
            xy0, z0, val0 = register_tof_frame(
                self.transport.history[:, 0], self.rays_grid, self.lens_body,
                self.transport.pose_history[:, 0], self.odom, gravity,
            )
            ray_orig0 = register_tof_origin(self.lens_body, self.transport.pose_history[:, 0], self.odom)
            age0 = self.transport.newest_age(self.sim_time_s)
            self.elevation_map.update_points(
                xy0, z0, val0, env_mask=fresh, point_age_s=age0, ray_origin=ray_orig0,
            )

        proprio = self.proprio_history.update(obs["policy"], self.common_step_counter)
        extero_parts: list[torch.Tensor] = []
        if self.layout.uses_map:
            if self.map_dropout_prob > 0.0 or self.map_shift_cells > 0:
                extero_parts.append(self.elevation_map.inject_map_perturbation(
                    dropout_prob=self.map_dropout_prob, shift_cells=self.map_shift_cells,
                    generator=self.generator,
                ))
            else:
                extero_parts.append(self.elevation_map.flatten_observation())
        if self.layout.active_tof_frames > 0:
            extero_parts.append(self._build_tof_history_obs(gravity))
        extero = torch.cat(extero_parts, dim=-1) if len(extero_parts) > 1 else extero_parts[0]
        if self.blind:
            extero = torch.zeros_like(extero)
        obs["policy"] = torch.cat((proprio, extero), dim=-1)

        # Build privileged critic observation + ground-truth auxiliary targets at the tail.
        data = self.robot.data
        root_local = data.root_link_pos_w - self.terrain.env_origins
        support_z_gt = self.wheel_xyz[..., 2].mean(-1) - self.radius.mean()
        gt_profiles = self.bank.query_wheel_profiles_gt(
            self.patch_ids, root_local[:, :2], data.heading_w, support_z_gt,
            self.map_cfg.wheel_y_m, self.elevation_map.profile_x, self.map_cfg.height_scale_m,
        )
        gt_vel = data.root_lin_vel_b.clamp(-5.0, 5.0)
        gt_edge = self.bank.query_edge_targets(self.patch_ids, self.wheel_xyz[..., 0])
        gt_contact = (self.wheel_force > 4.0).float()
        aux_targets = torch.cat((gt_profiles, gt_vel, gt_edge, gt_contact), dim=-1)

        kinds_oh = torch.nn.functional.one_hot(self.curriculum.kind, len(TERRAIN_KINDS)).float()
        extra_priv = torch.column_stack((
            self.curriculum.level.float() / max(self.bank.levels - 1, 1),
            self.bank.rises[self.patch_ids],
            self.wheel_force.clamp(0.0, 300.0) / 100.0,
            self.wheel_xyz[..., 0].clamp(-3.0, 3.0),
            self.jump_permit.float(),
            self.airborne.float(),
            self.succeeded.float(),
        ))
        obs["critic"] = torch.cat((obs["critic"], kinds_oh, extra_priv, aux_targets), dim=-1)

        # Sanitize any numerical anomalies before returning to PPO.
        obs["policy"] = torch.nan_to_num(obs["policy"], nan=0.0, posinf=0.0, neginf=0.0)
        obs["critic"] = torch.nan_to_num(obs["critic"], nan=0.0, posinf=0.0, neginf=0.0)

        logs = self.extras.setdefault("log", {})
        logs.update({
            "V101/ToF/map_known_fraction": (self.elevation_map.confidence > 0.05).float().mean(),
            "V101/ToF/newest_age_s": self.transport.newest_age(self.sim_time_s).clamp(max=1.0).mean(),
            "V101/Safety/explosion_reset_total": float(self.safety_guard.total_explosions),
        })
        logs.update(self.curriculum.metrics())
        return obs

    def _get_dones(self):
        terminated, timed_out = super()._get_dones()
        if not self._v101_ready:
            return terminated, timed_out
        data = self.robot.data
        self.exploded = self.safety_guard.check(
            data.joint_vel[:, self._port_rotary_ids],
            data.joint_vel[:, self.spring_ids],
            data.root_ang_vel_w,
            self.constraint_gaps(),
            data.root_link_pos_w,
        )
        local_xy = (data.root_link_pos_w - self.terrain.env_origins)[:, :2]
        x, y = local_xy.unbind(-1)
        boundary = (y.abs() > float(self.v101_spec["terrain_width_m"]) / 2.0 - 0.12) | (x < self.spawn_x - 1.2)
        kinds = self.curriculum.kind
        finished = torch.where((kinds == FLAT) | (kinds == FLAT_JUMP), x >= -4.0, x >= 3.2)
        done_success = ((kinds == STEP_UP) | (kinds == FLAT_JUMP)) & self.succeeded
        return terminated | boundary | self.exploded, timed_out | finished | done_success

    def _postprocess_reward_terms(self, terms):
        terms = super()._postprocess_reward_terms(terms)
        if not self._v101_ready:
            return terms
        data = self.robot.data
        x = (data.root_link_pos_w - self.terrain.env_origins)[:, 0]
        dx = x - self.last_x
        self.last_x.copy_(x)
        self.travel.copy_(x - self.spawn_x)
        progress = (dx / self.step_dt / 1.4).clamp(-1.0, 1.0)
        ground = (self.wheel_force > 4.0).all(-1)
        kinds = self.curriculum.kind
        step, drop, fjump = kinds == STEP_UP, kinds == STEP_DOWN, kinds == FLAT_JUMP
        rise = self.bank.rises[self.patch_ids]
        must_stop = step & ~self.jump_permit & (rise > float(self.v101_spec["rollable_step_limit_m"])) & (x > -1.0)
        traversal = ((step | drop) & (x > -0.75) & ~self.succeeded) | fjump

        target_speed = torch.where(must_stop, torch.zeros_like(self.speed), self.speed)
        speed_error = data.root_lin_vel_b[:, 0] - target_speed
        movement = torch.where(target_speed > 0.05, (data.root_lin_vel_b[:, 0] / 0.25).clamp(0.0, 1.0), 1.0)
        corridor_align, heading_factor, yaw_rate_excess = corridor_motion_factors(
            kinds != FLAT, data.heading_w, data.root_ang_vel_b[:, 2], self.yaw_cmd,
        )
        action_rate = (self._actions - self._previous_actions).square().mean(-1).clamp(max=1.0)
        grounded_posture = (-data.projected_gravity_b[:, 2] - 0.85).clamp(0.0, 0.15) / 0.15
        root_z_local = data.root_link_pos_w[:, 2] - self.terrain.env_origins[:, 2]
        rel_h = (root_z_local - self.wheel_xyz[..., 2].mean(-1) + self.radius.mean()).clamp(0.0, 1.0)
        height_err = (rel_h - self.target_height).abs()

        wheel_speed = data.joint_vel[:, [self.motor_ids[i] for i in (2, 5)]] * self.radius * self.wheel_sign
        rolling_error = (wheel_speed - data.root_lin_vel_b[:, :1]).abs().mean(-1).clamp(max=1.0)
        risk = drop & (x > -0.35) & ~ground & ~self.succeeded
        vertical_speed = data.root_lin_vel_w[:, 2]
        both_down = self.landing.first_touchdown_s.isfinite().all(-1)
        margin = self.landing.first_touchdown_margin.amin(-1).nan_to_num()

        touchdown = step & self.jump_permit & both_down & ~self.paid_touchdown
        success = self.succeeded & ~self.paid_success & ~self.reset_terminated & ~self.exploded
        safe_stop = self.safe_stopped & ~self.paid_safe_stop & ~self.collision & ~self.exploded
        flat_jump_ok = fjump & self.succeeded & ~self.paid_flat_jump & ~self.exploded
        collision = self.collision & ~self.paid_collision
        self.paid_touchdown |= touchdown
        self.paid_success |= success
        self.paid_safe_stop |= safe_stop
        self.paid_flat_jump |= flat_jump_ok
        self.paid_collision |= collision

        no_air_lane = (kinds == FLAT) | (kinds == SLOPE_UP) | (kinds == SLOPE_DOWN)
        valid_step = (~self.exploded).float()
        terms.update(
            tracking=valid_step * torch.exp(-(speed_error / 0.40).square()) * movement * corridor_align * torch.where(traversal, 0.35, 1.0),
            heading=valid_step * torch.where(target_speed > 0.05, movement, 1.0) * heading_factor,
            progress=valid_step * progress * ((target_speed > 0.05) & ~must_stop).float(),
            posture=valid_step * grounded_posture * ground.float() * movement * corridor_align * (~traversal).float(),
            height_tracking=valid_step * torch.exp(-(height_err / 0.06).square()) * ground.float() * (~traversal).float(),
            action_rate=valid_step * action_rate,
            effort=valid_step * (self.motor_effort.square().mean(-1) / 36.0).clamp(max=1.0),
            projection=valid_step * self._leg_target_projection_cost().clamp(max=1.0),
            yaw_rate_excess=valid_step * yaw_rate_excess,
            clearance_progress=valid_step * self.clearance_delta / self.step_dt,
            flat_jump_air=valid_step * self.flat_air_delta / self.step_dt,
            down_descent=valid_step * risk.float() * ((-vertical_speed - 0.45) / 0.6).clamp(0.0, 1.0),
            down_impact=valid_step * drop.float() * ((self.step_landing_impact - 180.0) / 150.0).clamp(0.0, 1.0),
            slope_slip=valid_step * ((kinds == SLOPE_UP) | (kinds == SLOPE_DOWN)).float() * ground.float() * rolling_error,
            unwanted_air=valid_step * (no_air_lane & (self.air_ticks * self.physics_dt > 0.035)).float(),
            touchdown_margin=valid_step * (touchdown & self.landing.first_touchdown_deck.all(-1) & ~self.collision).float()
                * (margin / float(self.v101_spec["landing_target_m"])).clamp(0.0, 1.0) / self.step_dt,
            edge_risk=valid_step * touchdown.float()
                * ((LANDING["minimum_tire_to_edge_m"] - margin) / LANDING["minimum_tire_to_edge_m"]).clamp(0.0, 1.0) / self.step_dt,
            safe_stop=valid_step * safe_stop.float() / self.step_dt,
            flat_jump_success=valid_step * flat_jump_ok.float() / self.step_dt,
            success=valid_step * success.float() / self.step_dt,
            collision=valid_step * collision.float() / self.step_dt,
            failure=valid_step * (self.reset_terminated & ~self.exploded).float() / self.step_dt,
        )
        self.clearance_delta.zero_()
        self.flat_air_delta.zero_()
        self.step_landing_impact.zero_()
        return terms

    def _reset_idx(self, ids):
        logs = {}
        if self._v101_ready and ids is not None and len(ids) > 0:
            ended = ids[self.episode_length_buf[ids] > 0]
            if len(ended) > 0:
                safe = ~self.collision[ended] & ~self.reset_terminated[ended] & ~self.exploded[ended]
                ep_success = self.succeeded[ended].clone()
                is_flat = self.curriculum.kind[ended] == FLAT
                if is_flat.any():
                    stat = self.speed[ended] < 0.05
                    target_travel = (self.speed[ended] * self.episode_length_buf[ended] * self.step_dt).clamp(max=2.0)
                    flat_ok = (~self.airborne[ended]) & torch.where(
                        stat, self.travel[ended].abs() < 0.15, self.travel[ended] >= 0.6 * target_travel
                    )
                    ep_success = torch.where(is_flat, flat_ok, ep_success)

                passed = ep_success & safe
                demote = ~passed & (self.collision[ended] | self.reset_terminated[ended] | (self.travel[ended] < 0.35))
                self.curriculum.update(ended, passed, demote)

                for index, name in enumerate(TERRAIN_KINDS):
                    lanes = ended[self.curriculum.kind[ended] == index]
                    if len(lanes) == 0:
                        continue
                    prefix = f"V101/{name}/"
                    mask_in_ended = self.curriculum.kind[ended] == index
                    lanes_passed = passed[mask_in_ended]
                    logs[prefix + "episodes"] = float(len(lanes))
                    logs[prefix + "success_rate"] = lanes_passed.float().mean()
                    logs[prefix + "collision_rate"] = self.collision[lanes].float().mean()
                    if index == FLAT:
                        logs[prefix + "unexpected_jump_rate"] = self.airborne[lanes].float().mean()
                    if index == STEP_DOWN:
                        logs[prefix + "lower_landing_force_peak_N"] = self.landing_force[lanes].mean()
                    if index == STEP_UP:
                        perm = self.jump_permit[lanes]
                        if perm.any():
                            logs[prefix + "permit_success_rate"] = lanes_passed[perm].float().mean()
                            logs[prefix + "interior_touchdown_rate"] = self.landing.safe_touchdown[lanes[perm]].float().mean()
                        if (~perm).any():
                            logs[prefix + "safe_stop_rate"] = self.safe_stopped[lanes[~perm]].float().mean()
                    if self.episodes is not None:
                        margins = self.landing.first_touchdown_margin[lanes].tolist()
                        for lane, lv, spd, trv, ok, hit, perm_v, pair in zip(
                            lanes.tolist(), self.curriculum.level[lanes].tolist(),
                            self.speed[lanes].tolist(), self.travel[lanes].tolist(),
                            lanes_passed.tolist(), self.collision[lanes].tolist(),
                            self.jump_permit[lanes].tolist(), margins, strict=True,
                        ):
                            self.episodes.append(dict(
                                lane=lane, terrain=name, level=lv,
                                difficulty=float(self.bank.difficulties[self.patch_ids[lane]].item()),
                                command_m_s=spd, travel_m=trv, jump_permit=perm_v,
                                success=ok, collision=hit,
                                first_touchdown_margin_m=[v if v == v else None for v in pair],
                            ))
        super()._reset_idx(ids)
        self.extras.setdefault("log", {}).update(logs)
