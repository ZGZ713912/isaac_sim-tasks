"""V102 multi-step stair-climbing depth-camera perceptive environment (V31 identified plant).

Uses a 640x480 @ 30 Hz depth camera (downsampled to 64x48 portrait for StairDepthCNN)
mounted at the M_link2 pose from conversation f69c929b (20 deg downward).
Fixes V102-v1 findings:
- Anti-farming motion gate on attitude & base_height when forward speed command > 0.05
- Soft-scuff curriculum ramping riser_contact / wheel_stumble from 0.25 -> 1.0
- Landing completion on stairs_down / stairs_up / step_down without requiring standstill dwell
- Flat micro-bounce tolerance (>= 25 ms & vz > 0.15 m/s before flagging airborne)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import isaaclab.sim as sim
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_from_euler_xyz
import numpy as np
import torch

from .auto_jump_landing import LandingMonitor
from .depth_stair_net import DepthStairObsLayout
from .environment import WheelbipePortEnv
from .motion import PolicyHistory
from .perceptive_curriculum import (
    FLAT, FLAT_JUMP, SLOPE_DOWN, SLOPE_UP, STEP_DOWN, STEP_UP,
    NumericalSafetyGuard, patch_mesh,
)
from .perceptive_depth import (
    AsyncDepthTransport, PerceptiveDepthConfig, measure_noisy_depth,
)
from .stair_rewards import (
    StairRewardComputer, StairRewardConfig, StairStepSignals,
    body_roll_pitch_from_gravity, detect_riser_scuff,
)
from .stair_terrain import (
    STAIRS_DOWN, STAIRS_UP, V102_TERRAIN_KINDS, StairTerrainBank,
)


V102_CONTRACT_FILE = Path(__file__).resolve().parents[3] / "contracts/wheelbipe_stair_v102.json"
V102_SPEC = json.loads(V102_CONTRACT_FILE.read_text())


class StairGameCurriculum:
    """Per-env level-up / level-down terrain curriculum across V102 terrain kinds."""

    def __init__(self, num_envs: int, active_kinds: tuple[str, ...], levels: int,
                 device: torch.device | str, seed: int = 0, *,
                 initial_level: int = 0, fixed_level: int | None = None):
        self.num_envs = num_envs
        self.levels = levels
        self.device = torch.device(device)
        self.fixed_level = fixed_level
        self.generator = torch.Generator(device=self.device).manual_seed(seed + 5219)
        kind_indices = [V102_TERRAIN_KINDS.index(k) for k in active_kinds]
        assigned = [kind_indices[i % len(kind_indices)] for i in range(num_envs)]
        self.kind = torch.tensor(assigned, dtype=torch.long, device=self.device)
        init_lv = int(fixed_level) if fixed_level is not None else int(initial_level)
        self.level = torch.full((num_envs,), init_lv, dtype=torch.long, device=self.device)
        self.max_reached = self.level.clone()

    def update(self, env_ids: torch.Tensor, promote: torch.Tensor, demote: torch.Tensor):
        if self.fixed_level is not None or len(env_ids) == 0:
            return
        cur = self.level[env_ids]
        up = promote.bool()
        down = demote.bool() & ~up
        nxt = cur + up.long() - down.long()
        mastered = nxt >= self.levels
        if mastered.any():
            rand_lv = torch.randint(0, self.levels, (len(env_ids),), device=self.device, generator=self.generator)
            nxt = torch.where(mastered, rand_lv, nxt)
        nxt = nxt.clamp(0, self.levels - 1)
        self.level[env_ids] = nxt
        self.max_reached[env_ids] = torch.maximum(self.max_reached[env_ids], nxt)

    def metrics(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for idx, name in enumerate(V102_TERRAIN_KINDS):
            mask = self.kind == idx
            if mask.any():
                out[f"V102/{name}/mean_level"] = float(self.level[mask].float().mean().item())
                out[f"V102/{name}/max_level"] = float(self.max_reached[mask].float().mean().item())
        return out


class StairPerceptiveEnv(WheelbipePortEnv):
    """V102 depth-camera stair environment running on the V31 identified/delayed robot model."""

    def __init__(
        self,
        cfg,
        spec: dict,
        depth_cfg: PerceptiveDepthConfig,
        layout: DepthStairObsLayout,
        active_kinds: tuple[str, ...],
        *,
        allow_leg_support: bool = False,
        max_double_flight_s: float | None = None,
        fixed_level: int | None = None,
        blind: bool = False,
        flatten_depth: bool = False,
        use_soft_scuff_curriculum: bool = True,
        record_episodes: bool = False,
        train_balance: bool = False,
        render_mode: str | None = None,
    ):
        self.v102_spec = spec
        self.memory_mode = "memory" in spec
        self.depth_cfg = depth_cfg
        self.layout = layout
        self.active_kinds = active_kinds
        self.allow_leg_support = bool(allow_leg_support)
        self.fixed_level = fixed_level
        self.blind = bool(blind)
        self.flatten_depth = bool(flatten_depth)
        self.use_soft_scuff_curriculum = bool(use_soft_scuff_curriculum)
        self.train_balance = train_balance
        self.episodes = [] if record_episodes else None
        self._v102_ready = False
        self.bank = None
        super().__init__(cfg, render_mode=render_mode)

        self.bank = StairTerrainBank(spec, self.device, seed=cfg.seed)
        self.curriculum = StairGameCurriculum(
            self.num_envs, active_kinds, self.bank.levels, self.device,
            seed=cfg.seed, fixed_level=fixed_level,
        )
        self.safety_guard = NumericalSafetyGuard(spec)
        self.reward_cfg = StairRewardConfig.from_contract(
            spec, allow_leg_support=self.allow_leg_support, max_double_flight_s=max_double_flight_s,
        )
        self.reward_computer = StairRewardComputer(self.reward_cfg)
        self.proprio_history = PolicyHistory(
            self.num_envs, layout.proprio_frames, layout.proprio_frame_dim, self.device,
        )
        self.transport = AsyncDepthTransport(self.num_envs, self.device, depth_cfg, seed=cfg.seed)
        self.generator = torch.Generator(device=self.device).manual_seed(cfg.seed + 8817)

        dp = spec["depth_profile"]
        self.profile_x = torch.linspace(
            float(dp["x_range_m"][0]), float(dp["x_range_m"][1]),
            int(dp["points"]), device=self.device,
        )
        self.wheel_y_m = (float(dp["wheel_y_m"][0]), float(dp["wheel_y_m"][1]))
        self.height_scale_m = float(dp.get("height_scale_m", 0.5))

        # Per-env depth-camera extrinsic perturbations (pitch + optical center offset).
        if depth_cfg.pitch_error_deg > 0.0:
            offsets = (torch.rand(self.num_envs, device=self.device, generator=self.generator) * 2.0 - 1.0) * depth_cfg.pitch_error_deg
            rays_list = [depth_cfg.rays(float(d)) for d in offsets.cpu().tolist()]
            self.rays_body = torch.from_numpy(np.stack(rays_list, axis=0)).to(self.device).reshape(self.num_envs, -1, 3)
        else:
            self.rays_body = torch.from_numpy(depth_cfg.rays()).to(self.device).reshape(-1, 3)
        self.lens_body_nom = torch.tensor(depth_cfg.position_m, dtype=torch.float32, device=self.device)
        if depth_cfg.pos_error_m > 0.0:
            pos_err = (torch.rand((self.num_envs, 3), device=self.device, generator=self.generator) * 2.0 - 1.0) * depth_cfg.pos_error_m
            self.lens_body_sim = self.lens_body_nom[None, :] + pos_err
        else:
            self.lens_body_sim = self.lens_body_nom

        # Separate wheel, leg-support, and always-forbidden (chassis/gimbal/gas-spring) contact sensors.
        self.wheel_sensor_ids = [self._find_contact_sensor_indices(n)[0] for n in ("left_wheel_link", "right_wheel_link")]
        self.leg_support_sensor_ids = self._find_contact_sensor_indices([".*_rear[12]_link", ".*_front[1-4]_link"])
        all_sensor_ids = range(len(self.contact_sensor.body_names))
        self.always_forbidden_sensor_ids = [
            i for i in all_sensor_ids if i not in self.wheel_sensor_ids and i not in self.leg_support_sensor_ids
        ]
        self.forbidden_sensor_ids = (
            list(self.always_forbidden_sensor_ids)
            if self.allow_leg_support
            else sorted(set(self.always_forbidden_sensor_ids + self.leg_support_sensor_ids))
        )

        names = ("L_link3", "R_link3")
        self.wheel_body_ids = [self.robot.cad_body_names.index(n) for n in names]
        shapes = {b["name"]: b["collisions"][0] for b in self.asset.spec["bodies"]}
        transforms = torch.tensor([shapes[n]["origin"] for n in names], dtype=torch.float32, device=self.device)
        self.wheel_offset, self.wheel_axis = transforms[:, :3, 3], transforms[:, :3, 2]
        self.radius = torch.tensor([shapes[n]["radius"] for n in names], dtype=torch.float32, device=self.device)
        self.half_width = torch.tensor([shapes[n]["length"] / 2.0 for n in names], dtype=torch.float32, device=self.device)
        self.landing = LandingMonitor(
            self.num_envs, self.device, self.physics_dt,
            float(spec["deck_depth_m"]), float(spec["terrain_width_m"]),
        )
        self.speed_ranges = torch.tensor(
            [spec["course"]["approach_speed_m_s"][k] for k in V102_TERRAIN_KINDS],
            dtype=torch.float32, device=self.device,
        )

        z = torch.zeros(self.num_envs, device=self.device)
        b_false = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.challenge = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.patch_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.sim_time_s = z.clone()
        self.speed = z.clone()
        self.course_yaw = z.clone()
        self.yaw_cmd = z.clone()
        self.target_height = torch.full_like(z, float(spec["standing_height_m"]))
        self.jump_permit = b_false.clone()
        self.flat_jump_active = b_false.clone()
        self.flat_jump_apex = z.clone()
        self.flat_jump_peak_clearance = z.clone()
        self.flat_air_delta = z.clone()
        self.spawn_x = z.clone()
        self.last_x = z.clone()
        self.max_x_reached = z.clone()
        self.travel = z.clone()
        self.air_ticks = z.clone()
        self.double_air_steps = z.clone()
        self.total_phys_steps = z.clone()
        self.stop_ticks = z.clone()
        self.airborne = b_false.clone()
        self.collision = b_false.clone()
        self.exploded = b_false.clone()
        self.succeeded = b_false.clone()
        self.safe_stopped = b_false.clone()
        self.paid_success = b_false.clone()
        self.paid_safe_stop = b_false.clone()
        self.paid_flat_jump = b_false.clone()
        self.paid_step_up = b_false.clone()
        self.wheel_force_w = torch.zeros((self.num_envs, 2, 3), device=self.device)
        self.wheel_force = torch.zeros((self.num_envs, 2), device=self.device)
        self.wheel_xyz = torch.zeros((self.num_envs, 2, 3), device=self.device)
        self.wheel_bottom_z = torch.zeros((self.num_envs, 2), device=self.device)
        self.wheel_extent_x = torch.zeros((self.num_envs, 2), device=self.device)
        self.wheel_body_x = torch.zeros((self.num_envs, 2), device=self.device)
        self.forbidden_force_max = z.clone()
        self.leg_support_force_max = z.clone()
        self.leg_support_touched = b_false.clone()
        self.leg_support_peak_force = z.clone()
        self.prev_joint_vel = torch.zeros((self.num_envs, len(self.motor_ids)), device=self.device)
        self.joint_acc_sq = z.clone()
        self.scuffed_steps_l = torch.zeros((self.num_envs, self.bank.max_edges), dtype=torch.bool, device=self.device)
        self.scuffed_steps_r = torch.zeros((self.num_envs, self.bank.max_edges), dtype=torch.bool, device=self.device)
        self.highest_step_both = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.step_advance_clean = z.clone()
        self.step_advance_scuffed = z.clone()
        self.min_swing_clearance = torch.full_like(z, math.inf)
        self.abs_pitch_sum = z.clone()
        self.abs_pitch_peak = z.clone()
        self.abs_roll_sum = z.clone()
        self.abs_roll_peak = z.clone()
        self.ctrl_slots = torch.zeros((self.num_envs, 7), device=self.device)
        self._v102_ready = True

    def _spawn_task_terrain(self):
        from pxr import Gf, UsdGeom, UsdPhysics, Vt

        material = "/World/V102TerrainMaterial"
        self.cfg.terrain.physics_material.func(material, self.cfg.terrain.physics_material)
        stage = self.sim.stage
        bank = StairTerrainBank(self.v102_spec, "cpu")
        root_path = self.cfg.terrain.prim_path + "/V102TerrainBank"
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
            color = (0.38, 0.46, 0.54) if patch.kind in ("stairs_up", "stairs_down") else (0.44, 0.42, 0.36)
            mesh.CreateDisplayColorAttr([color])
            mesh.AddTranslateOp().Set(Gf.Vec3d(patch.origin_xy[0], patch.origin_xy[1], 0.0))
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("none")
            sim.bind_physics_material(path, material, stage=stage)

    def _on_command_updated(self):
        super()._on_command_updated()
        if not self._v102_ready:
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
        if self.memory_mode:
            # Ordinary terrain commands must not label terrain or request jumping.
            self.ctrl_slots[:, 0] = (~self.flat_jump_active).float()
            self.ctrl_slots[:, 1] = self.flat_jump_active.float()
        self.ctrl_slots[:, 2] = self.flat_jump_active.float()
        self.ctrl_slots[:, 3] = self.flat_jump_apex

    def _get_ctrl_mode_obs_raw(self):
        if not self._v102_ready:
            return torch.zeros((self.num_envs, 7), device=self.device)
        return self.ctrl_slots.clone()

    def _scuff_curriculum_scale(self) -> float:
        if not self.use_soft_scuff_curriculum:
            return 1.0
        warm = float(self.v102_spec["course"].get("soft_scuff_warmup_updates", 1500))
        start = float(self.v102_spec["course"].get("soft_scuff_start_scale", 0.25))
        if warm <= 0.0:
            return 1.0
        steps_per_iter = float(self.v102_spec["ppo"]["steps_per_env"])
        updates = float(self.common_step_counter) / max(steps_per_iter, 1.0)
        frac = min(1.0, max(0.0, updates / warm))
        return start + (1.0 - start) * frac

    def _custom_reset_random(self, ids):
        super()._custom_reset_random(ids)
        if not self._v102_ready or len(ids) == 0:
            return
        kinds = self.curriculum.kind[ids]
        levels = self.curriculum.level[ids]
        balance = self.v102_spec.get("balance")
        train_balance = balance and self.train_balance and self.curriculum.fixed_level is None
        if train_balance:
            # Sample high-contrast steps without promoting the normal curriculum.
            sample = torch.rand(len(ids), device=self.device, generator=self.generator)
            probe = (kinds == STEP_UP) & (sample < balance["contrast_lane_fraction"])
            self.challenge[ids] = probe
            levels = torch.where(probe, self.bank.levels - 1, levels)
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

        yaw_cmd = ((2.0 * r[:, 1] - 1.0) * 0.6) * (kinds == FLAT).float()
        if self.memory_mode:
            flat = kinds == FLAT
            spin = flat & (r[:, 3] < .18)
            reverse = flat & (r[:, 3] > .65)
            self.speed[ids] = torch.where(spin, 0., torch.where(reverse, -speed, speed))
            # Retain a modest bidirectional rotation task during early balancing.
            yaw_cmd = torch.where(spin, torch.sign(r[:, 1]-.5)*(1.25+1.89*r[:, 4]), yaw_cmd)
        self.yaw_cmd[ids] = yaw_cmd

        base_h = float(self.v102_spec["standing_height_m"])
        stair_h = float(self.v102_spec["stair_standing_height_m"])
        is_stairs = (kinds == STAIRS_UP) | (kinds == STAIRS_DOWN)
        h_cmd = torch.where(
            kinds == FLAT,
            0.25 + 0.12 * r[:, 2],
            torch.where(is_stairs, torch.full_like(speed, stair_h), torch.full_like(speed, base_h)),
        )
        if self.memory_mode:
            h_cmd = .27 + .09*r[:, 2]
        if train_balance:
            steps = balance["warmup_updates"] * self.v102_spec["ppo"]["steps_per_env"]
            warm = min(self.common_step_counter / steps, 1.)
            self.speed[ids] *= .65 + .35*warm
            self.yaw_cmd[ids] *= .35 + .65*warm
            h_cmd = .32 + (.35 + .65*warm)*(h_cmd-.32)
        self.target_height[ids] = h_cmd

        rise = self.bank.rises[pids]
        tall_step = (kinds == STEP_UP) & (rise > float(self.v102_spec["rollable_step_limit_m"]))
        forbid = tall_step & (r[:, 3] < float(self.v102_spec["course"]["no_permit_step_fraction"]))
        permit = (kinds == FLAT_JUMP) | (kinds == STAIRS_UP) | ((kinds == STEP_UP) & ~forbid)
        self.jump_permit[ids] = permit
        self.flat_jump_active[ids] = (kinds == FLAT_JUMP)
        self.flat_jump_apex[ids] = torch.where(kinds == FLAT_JUMP, 0.14 + 0.12 * r[:, 4], torch.zeros_like(speed))

        start_lo, start_hi = self.v102_spec["course"]["start_distance_m"]
        non_flat = (kinds != FLAT) & (kinds != FLAT_JUMP)
        x = torch.where(non_flat, -start_lo - (start_hi - start_lo) * r[:, 4], -8.0 + 2.0 * r[:, 4])
        y = (r[:, 5] - 0.5) * 0.16
        self.spawn_x[ids] = x
        self.last_x[ids] = x
        self.max_x_reached[ids] = x

        leg_h = (h_cmd - self.radius.mean()).clamp(0.16, 0.34)
        joints = self.reset_lookup.sample(leg_h[:, None].expand(-1, 2), torch.zeros((n, 2), device=self.device))
        root = self.robot.data.default_root_state[ids].clone()
        root[:, :3] = origins
        root[:, 0] += x
        root[:, 1] += y
        yaw_deg = float(self.v102_spec["course"]["spawn_yaw_deg"])
        oblique = is_stairs | (kinds == STEP_UP)
        spawn_yaw = (2.0 * r[:, 1] - 1.0) * math.radians(yaw_deg) * oblique.float()
        if self.memory_mode:
            ramp = (kinds == SLOPE_UP) | (kinds == SLOPE_DOWN)
            self.course_yaw[ids] = (2*r[:, 1]-1)*math.radians(self.v102_spec["memory"]["max_oblique_deg"])*ramp
            spawn_yaw += self.course_yaw[ids]
        root[:, 3:7] = quat_from_euler_xyz(torch.zeros_like(spawn_yaw), torch.zeros_like(spawn_yaw), spawn_yaw)
        raised = (kinds == SLOPE_DOWN) | (kinds == STEP_DOWN) | (kinds == STAIRS_DOWN)
        root[:, 2] += torch.where(raised, rise, torch.zeros_like(rise)) - self.collision_support.minimum_z(joints, root[:, 3:7]) + 0.002
        root[:, 7:] = 0.0
        self.robot.write_joint_state_to_sim(joints, torch.zeros_like(joints), None, ids)
        self.robot.write_root_state_to_sim(root, ids)
        self.predefined_reset_ground_zero_torque_until_time[ids] = 0.0

        self.proprio_history.reset(ids)
        self.transport.reset(ids)
        self.landing.reset(ids)
        self.sim_time_s[ids] = 0.0
        self.prev_joint_vel[ids] = 0.0
        self.min_swing_clearance[ids] = math.inf
        for name in (
            "travel", "air_ticks", "double_air_steps", "total_phys_steps",
            "stop_ticks", "flat_jump_peak_clearance", "flat_air_delta",
            "airborne", "collision", "exploded", "succeeded", "safe_stopped",
            "paid_success", "paid_safe_stop", "paid_flat_jump", "paid_step_up",
            "wheel_force_w", "wheel_force", "wheel_xyz", "wheel_bottom_z", "wheel_extent_x",
            "wheel_body_x", "forbidden_force_max", "leg_support_force_max",
            "leg_support_touched", "leg_support_peak_force", "joint_acc_sq",
            "scuffed_steps_l", "scuffed_steps_r", "highest_step_both",
            "step_advance_clean", "step_advance_scuffed",
            "abs_pitch_sum", "abs_pitch_peak", "abs_roll_sum", "abs_roll_peak",
        ):
            getattr(self, name)[ids] = 0
        self._on_command_updated()

    def _step_depth_substep(self):
        due = self.transport.due_mask(self.sim_time_s)
        if due.any():
            root = self.robot.data.root_link_pose_w
            base_local = root[:, :3] - self.terrain.env_origins
            radial = self.bank.raycaster.cast_rays(
                self.patch_ids, base_local, root[:, 3:7], self.rays_body,
                self.lens_body_sim, self.depth_cfg.near_m, self.depth_cfg.far_m,
            ).reshape(self.num_envs, self.depth_cfg.rows, self.depth_cfg.columns)
            measured = measure_noisy_depth(radial, self.depth_cfg, self.generator)
            self.transport.enqueue(due, self.sim_time_s, measured)
        self.transport.deliver(self.sim_time_s)

    def _apply_action(self):
        super()._apply_action()
        if not self._v102_ready:
            return
        self.sim_time_s += self.physics_dt
        self.total_phys_steps += 1.0
        self._step_depth_substep()

        data = self.robot.data
        q = data.body_link_quat_w[:, self.wheel_body_ids]
        centers_w = data.body_link_pos_w[:, self.wheel_body_ids] + quat_apply(
            q, self.wheel_offset.expand(self.num_envs, -1, -1)
        )
        centers = centers_w - self.terrain.env_origins[:, None]
        axis = quat_apply(q, self.wheel_axis.expand(self.num_envs, -1, -1))
        extent = (
            self.radius[:, None] * (1.0 - axis.square()).clamp_min(0.0).sqrt()
            + self.half_width[:, None] * axis.abs()
        )
        rel_w = centers_w - data.root_link_pos_w[:, None]
        wheel_body = quat_apply_inverse(data.root_link_quat_w[:, None].expand(-1, 2, -1), rel_w)

        self.wheel_xyz = centers
        self.wheel_bottom_z = centers[..., 2] - extent[..., 2]
        self.wheel_extent_x = extent[..., 0]
        self.wheel_body_x = wheel_body[..., 0]

        force = self.contact_sensor.data.net_forces_w
        self.wheel_force_w = force[:, self.wheel_sensor_ids]
        self.wheel_force = self.wheel_force_w[..., 2]
        air = (self.wheel_force < 3.0).all(-1)
        self.air_ticks = torch.where(air, self.air_ticks + 1.0, torch.zeros_like(self.air_ticks))
        self.double_air_steps += air.float()
        # Require >= 25 ms (5 ticks @ 200 Hz) and vz > 0.15 m/s to ignore flat micro-bounces.
        self.airborne |= (self.air_ticks >= 5.0) & (data.root_lin_vel_w[:, 2] > 0.15)

        forb_f = force[:, self.forbidden_sensor_ids].norm(dim=-1).amax(-1) if self.forbidden_sensor_ids else torch.zeros_like(self.sim_time_s)
        leg_f = force[:, self.leg_support_sensor_ids].norm(dim=-1).amax(-1) if self.leg_support_sensor_ids else torch.zeros_like(self.sim_time_s)
        self.forbidden_force_max = torch.maximum(self.forbidden_force_max, forb_f)
        self.leg_support_force_max = torch.maximum(self.leg_support_force_max, leg_f)
        age = self.sim_time_s
        settled = age > 0.12
        self.collision |= settled & (forb_f > self.reward_cfg.forbidden_force_n)
        self.leg_support_touched |= settled & (leg_f > self.reward_cfg.forbidden_force_n)
        self.leg_support_peak_force = torch.maximum(self.leg_support_peak_force, torch.where(settled, leg_f, torch.zeros_like(leg_f)))

        roll_rad, pitch_rad = body_roll_pitch_from_gravity(data.projected_gravity_b)
        abs_p_deg = pitch_rad.abs() * (180.0 / math.pi)
        abs_r_deg = roll_rad.abs() * (180.0 / math.pi)
        self.abs_pitch_sum += abs_p_deg
        self.abs_pitch_peak = torch.maximum(self.abs_pitch_peak, abs_p_deg)
        self.abs_roll_sum += abs_r_deg
        self.abs_roll_peak = torch.maximum(self.abs_roll_peak, abs_r_deg)

        cur_dq = data.joint_vel[:, self.motor_ids]
        acc = (cur_dq - self.prev_joint_vel) / self.physics_dt
        self.joint_acc_sq = torch.maximum(self.joint_acc_sq, acc.square().mean(-1))
        self.prev_joint_vel.copy_(cur_dq)

        kinds = self.curriculum.kind
        x = centers[..., 0]
        bottom = self.wheel_bottom_z
        next_ex, next_rise, next_exists = self.bank.next_edge(self.patch_ids, x, lookbehind_m=0.05)
        next_z0 = self.bank.terrain_height(self.patch_ids, (next_ex - 0.02).clamp_min(-12.5))
        next_z1 = next_z0 + next_rise
        scuff = detect_riser_scuff(
            x, self.wheel_extent_x, bottom, self.wheel_force_w[..., 0],
            next_ex, next_z0, next_z1, next_exists, self.reward_cfg,
        )
        if (settled[:, None] & scuff).any():
            ex_all = self.bank.edges_x[self.patch_ids]
            ev_all = self.bank.edges_valid[self.patch_ids]
            for w_idx, buf in ((0, self.scuffed_steps_l), (1, self.scuffed_steps_r)):
                hit = settled & scuff[:, w_idx]
                if hit.any():
                    d_edge = (x[:, w_idx:w_idx + 1] - ex_all).abs().masked_fill(~ev_all, 1e6)
                    k_hit = d_edge.argmin(-1)
                    env_i = hit.nonzero(as_tuple=True)[0]
                    buf[env_i, k_hit[env_i]] = True

        is_stairs_up = kinds == STAIRS_UP
        is_stairs_down = kinds == STAIRS_DOWN
        is_stairs = is_stairs_up | is_stairs_down
        in_win = (
            is_stairs_up[:, None] & next_exists & (next_rise > 0.02)
            & (x >= next_ex - 0.06) & (x <= next_ex + 0.04)
            & (self.wheel_force < 8.0)
        )
        if in_win.any():
            clr = (bottom - next_z1).masked_fill(~in_win, math.inf).amin(-1)
            self.min_swing_clearance = torch.minimum(self.min_swing_clearance, clr)

        cur_step = self.bank.step_index_at(self.patch_ids, x, margin_m=0.04).amin(-1)
        adv = is_stairs & (cur_step > self.highest_step_both) & ~self.collision
        if adv.any():
            env_i = adv.nonzero(as_tuple=True)[0]
            for idx_e in env_i.tolist():
                prev_k = int(self.highest_step_both[idx_e].item())
                new_k = int(cur_step[idx_e].item())
                for k in range(prev_k, min(new_k, self.bank.max_edges)):
                    was_scuffed = bool(self.scuffed_steps_l[idx_e, k].item() or self.scuffed_steps_r[idx_e, k].item())
                    if was_scuffed:
                        self.step_advance_scuffed[idx_e] += 1.0
                    else:
                        self.step_advance_clean[idx_e] += 1.0
            self.highest_step_both[env_i] = cur_step[env_i]

        root_x = (data.root_link_pos_w - self.terrain.env_origins)[:, 0]
        self.max_x_reached = torch.maximum(self.max_x_reached, root_x)

        # Fix #2: completion checks do NOT force standstill dwell while forward velocity is commanded.
        upright = data.projected_gravity_b[:, 2] < -0.90
        calm = (data.projected_gravity_b[:, 2] < -0.95) & (data.root_lin_vel_w[:, 2].abs() < 0.30)
        rise = self.bank.rises[self.patch_ids]
        finish_x = self.bank.finish_x[self.patch_ids]

        landing_z = torch.where(is_stairs_up, rise, torch.zeros_like(rise))
        stair_done = (
            is_stairs
            & (x - self.wheel_extent_x >= finish_x[:, None] + 0.15).all(-1)
            & ((bottom - landing_z[:, None]).abs() < 0.055).all(-1)
            & (self.wheel_force > 4.0).all(-1)
            & upright
            & ~self.collision
        )
        self.succeeded |= stair_done

        step = kinds == STEP_UP
        clearance_step = bottom - rise[:, None]
        self.landing.observe(
            age=age, active=step & self.jump_permit, airborne=self.airborne,
            wheel_xy=centers[..., :2], extent_xy=extent[..., :2],
            height_error=clearance_step, force_z=self.wheel_force, calm=calm,
        )
        rollable = step & (rise <= float(self.v102_spec["rollable_step_limit_m"]))
        on_upper_deck = (
            (x - self.wheel_extent_x >= 0.08).all(-1)
            & (x + self.wheel_extent_x <= float(self.v102_spec["deck_depth_m"]) - 0.04).all(-1)
            & (clearance_step.abs() < 0.035).all(-1)
        )
        rolled_ok = rollable & on_upper_deck & (self.wheel_force > 4.0).all(-1) & upright
        jumped_ok = (
            step & self.jump_permit & self.landing.clears_edge
            & self.landing.safe_touchdown & self.landing.stable_inside
        )
        if self.memory_mode:
            rolled_ok = step & on_upper_deck & (self.wheel_force > 4.).all(-1) & upright
            jumped_ok = torch.zeros_like(rolled_ok)
        self.succeeded |= (jumped_ok | rolled_ok) & ~self.collision

        must_stop = step & ~self.jump_permit & (rise > float(self.v102_spec["rollable_step_limit_m"]))
        in_stop_zone = (x.amax(-1) > -0.90) & (x.amax(-1) < -0.04) & (data.root_lin_vel_b[:, 0].abs() < 0.15) & calm
        self.stop_ticks = torch.where(must_stop & in_stop_zone & ~self.collision, self.stop_ticks + 1.0, torch.zeros_like(self.stop_ticks))
        self.safe_stopped |= (self.stop_ticks * self.physics_dt >= 0.30)
        self.succeeded |= self.safe_stopped & ~self.collision

        fjump = kinds == FLAT_JUMP
        flat_clear = bottom.amin(-1).clamp_min(0.0) * fjump.float() * (~self.collision).float()
        next_flat_peak = torch.maximum(self.flat_jump_peak_clearance, flat_clear)
        self.flat_air_delta += (next_flat_peak - self.flat_jump_peak_clearance) / self.flat_jump_apex.clamp_min(0.10)
        self.flat_jump_peak_clearance = next_flat_peak
        self.succeeded |= (
            fjump & (self.flat_jump_peak_clearance >= 0.75 * self.flat_jump_apex)
            & (self.wheel_force > 4.0).all(-1) & upright & ~self.collision
        )

        drop = kinds == STEP_DOWN
        self.succeeded |= (
            drop
            & (x - self.wheel_extent_x >= 0.20).all(-1)
            & (bottom.abs() < 0.045).all(-1)
            & (self.wheel_force > 4.0).all(-1)
            & upright
            & ~self.collision
        )

        ramp = (kinds == SLOPE_UP) | (kinds == SLOPE_DOWN)
        self.succeeded |= (
            ramp & (x - self.wheel_extent_x > float(self.v102_spec["ramp_length_m"]) + 0.15).all(-1)
            & (self.wheel_force > 4.0).all(-1) & upright & ~self.collision
        )

    def _build_depth_obs(self) -> torch.Tensor:
        depth = self.transport.latest_depth  # [B, H, W]
        valid = torch.isfinite(depth)
        norm = (depth.masked_fill(~valid, 0.0) / self.depth_cfg.far_m).clamp(0.0, 1.0)
        if self.flatten_depth:
            norm = torch.zeros_like(norm)
        age = (self.transport.newest_age(self.sim_time_s).clamp(0.0, 1.0) / 1.0)[:, None]
        out = torch.cat((norm.flatten(1), age), dim=-1)
        if self.blind:
            out = torch.zeros_like(out)
        return out

    def _get_observations(self):
        obs = super()._get_observations()
        if not self._v102_ready:
            return obs

        proprio = self.proprio_history.update(obs["policy"], self.common_step_counter)
        depth_obs = self._build_depth_obs()
        obs["policy"] = torch.cat((proprio, depth_obs), dim=-1)

        data = self.robot.data
        root_local = data.root_link_pos_w - self.terrain.env_origins
        support_z_gt = self.wheel_xyz[..., 2].mean(-1) - self.radius.mean()
        gt_profiles = self.bank.query_wheel_profiles_gt(
            self.patch_ids, root_local[:, :2], data.heading_w, support_z_gt,
            self.wheel_y_m, self.profile_x, self.height_scale_m,
        )
        gt_vel = data.root_lin_vel_b.clamp(-5.0, 5.0)
        gt_edge = self.bank.query_edge_targets(self.patch_ids, self.wheel_xyz[..., 0])
        gt_contact = (self.wheel_force > 4.0).float()
        aux_targets = torch.cat((gt_profiles, gt_vel, gt_edge, gt_contact), dim=-1)

        kinds_oh = torch.nn.functional.one_hot(self.curriculum.kind, len(V102_TERRAIN_KINDS)).float()
        extra_priv = torch.column_stack((
            self.curriculum.level.float() / max(self.bank.levels - 1, 1),
            self.bank.rises[self.patch_ids],
            self.wheel_force.clamp(0.0, 300.0) / 100.0,
            self.wheel_xyz[..., 0].clamp(-3.0, 6.0),
            self.jump_permit.float(),
            self.airborne.float(),
            self.succeeded.float(),
        ))
        obs["critic"] = torch.cat((obs["critic"], kinds_oh, extra_priv, aux_targets), dim=-1)
        obs["policy"] = torch.nan_to_num(obs["policy"], nan=0.0, posinf=0.0, neginf=0.0)
        obs["critic"] = torch.nan_to_num(obs["critic"], nan=0.0, posinf=0.0, neginf=0.0)

        valid_frac = torch.isfinite(self.transport.latest_depth).float().mean()
        logs = self.extras.setdefault("log", {})
        logs.update({
            "V102/Depth/valid_fraction": valid_frac,
            "V102/Depth/newest_age_s": self.transport.newest_age(self.sim_time_s).clamp(max=1.0).mean(),
            "V102/Curriculum/scuff_scale": self._scuff_curriculum_scale(),
            "V102/Safety/explosion_reset_total": float(self.safety_guard.total_explosions),
        })
        logs.update(self.curriculum.metrics())
        return obs

    def _get_dones(self):
        terminated, timed_out = super()._get_dones()
        if not self._v102_ready:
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
        boundary = (y.abs() > float(self.v102_spec["terrain_width_m"]) / 2.0 - 0.12) | (x < self.spawn_x - 1.2)
        kinds = self.curriculum.kind
        if self.memory_mode:
            reverse = (kinds == FLAT) & (self.speed < 0)
            boundary = torch.where(reverse, (y.abs() > 4.3) | (x > self.spawn_x+1.2), boundary)
        is_stairs = (kinds == STAIRS_UP) | (kinds == STAIRS_DOWN)
        stair_end = self.bank.finish_x[self.patch_ids] + float(self.v102_spec["stairs"]["landing_m"]) - 0.25
        finished = torch.where(
            (kinds == FLAT) | (kinds == FLAT_JUMP),
            x >= -4.0,
            torch.where(is_stairs, x >= stair_end, x >= 3.2),
        )
        if self.memory_mode:
            finished |= (kinds == FLAT) & (x <= -11.)
        done_success = ((kinds == STEP_UP) | (kinds == FLAT_JUMP) | is_stairs) & self.succeeded
        if "balance" in self.v102_spec:
            terminated = terminated | self.collision | (data.projected_gravity_b[:, 2] > -.70)
        return terminated | boundary | self.exploded, timed_out | finished | done_success

    def _postprocess_reward_terms(self, terms):
        terms = super()._postprocess_reward_terms(terms)
        if not self._v102_ready:
            return terms
        data = self.robot.data
        root_local = data.root_link_pos_w - self.terrain.env_origins
        x = root_local[:, 0]
        dx = x - self.last_x
        self.last_x.copy_(x)
        self.travel.copy_(x - self.spawn_x)

        kinds = self.curriculum.kind
        is_flat = kinds == FLAT
        is_fjump = kinds == FLAT_JUMP
        is_stairs_up = kinds == STAIRS_UP
        is_stairs_down = kinds == STAIRS_DOWN
        is_step_up = kinds == STEP_UP
        is_step_down = kinds == STEP_DOWN
        is_slope = (kinds == SLOPE_UP) | (kinds == SLOPE_DOWN)
        rise = self.bank.rises[self.patch_ids]
        must_stop = is_step_up & ~self.jump_permit & (rise > float(self.v102_spec["rollable_step_limit_m"])) & (x > -1.0)

        next_ex, next_rise, next_exists = self.bank.next_edge(self.patch_ids, self.wheel_xyz[..., 0], lookbehind_m=0.05)
        next_z0 = self.bank.terrain_height(self.patch_ids, (next_ex - 0.02).clamp_min(-12.5))
        next_z1 = next_z0 + next_rise
        nearest_dist = self.bank.nearest_edge_distance(self.patch_ids, self.wheel_xyz[..., 0])
        ground_z = self.bank.terrain_height(self.patch_ids, self.wheel_xyz[..., 0])

        is_stairs = is_stairs_up | is_stairs_down
        ev_stair_ok = is_stairs & self.succeeded & ~self.paid_success & ~self.reset_terminated & ~self.exploded
        ev_step_up_ok = is_step_up & self.succeeded & ~self.safe_stopped & ~self.paid_step_up & ~self.reset_terminated & ~self.exploded
        ev_flat_jump_ok = is_fjump & self.succeeded & ~self.paid_flat_jump & ~self.exploded
        ev_safe_stop = self.safe_stopped & ~self.paid_safe_stop & ~self.collision & ~self.exploded
        self.paid_success |= ev_stair_ok
        self.paid_step_up |= ev_step_up_ok
        self.paid_flat_jump |= ev_flat_jump_ok
        self.paid_safe_stop |= ev_safe_stop

        signals = StairStepSignals(
            is_flat=is_flat,
            is_flat_jump=is_fjump,
            is_stairs_up=is_stairs_up | (is_step_up & self.memory_mode),
            is_stairs_down=is_stairs_down,
            is_step_up=is_step_up,
            is_step_down=is_step_down,
            is_slope=is_slope,
            jump_permit=self.jump_permit,
            must_stop=must_stop,
            base_vel_b=data.root_lin_vel_b,
            base_vel_w=data.root_lin_vel_b if self.memory_mode else data.root_lin_vel_w,
            base_ang_vel_b=data.root_ang_vel_b,
            heading_w=data.heading_w - self.course_yaw,
            projected_gravity_b=data.projected_gravity_b,
            target_speed=self.speed,
            yaw_cmd=self.yaw_cmd,
            target_height=self.target_height,
            dx_world=dx,
            base_z_local=root_local[:, 2],
            ground_z_under_wheels=ground_z,
            wheel_xyz=self.wheel_xyz,
            wheel_bottom_z=self.wheel_bottom_z,
            wheel_extent_x=self.wheel_extent_x,
            wheel_force_w=self.wheel_force_w,
            wheel_body_x=self.wheel_body_x,
            next_edge_x=next_ex,
            next_edge_z0=next_z0,
            next_edge_z1=next_z1,
            next_edge_exists=next_exists,
            nearest_edge_dist=nearest_dist,
            mean_slope_rad=self.bank.mean_slope_rad[self.patch_ids],
            forbidden_force_max=self.forbidden_force_max,
            leg_support_force_max=self.leg_support_force_max,
            both_air_s=self.air_ticks * self.physics_dt,
            action_delta_sq=(self._actions - self._previous_actions).square().mean(-1),
            torque_sq=self.motor_effort.square().mean(-1),
            joint_acc_sq=self.joint_acc_sq,
            step_advance_clean=self.step_advance_clean,
            step_advance_scuffed=self.step_advance_scuffed,
            flat_jump_air_delta=self.flat_air_delta,
            ev_stair_complete=ev_stair_ok,
            ev_step_up_complete=ev_step_up_ok,
            ev_flat_jump_complete=ev_flat_jump_ok,
            ev_safe_stop=ev_safe_stop,
            ev_terminated=self.reset_terminated,
            exploded=self.exploded,
            step_dt=self.step_dt,
            scuff_curriculum_scale=self._scuff_curriculum_scale(),
        )
        new_terms, _ = self.reward_computer.compute(signals)
        if "balance" in self.v102_spec:
            upright = (-data.projected_gravity_b[:, 2]).clamp(0., 1.)
            support = (self.wheel_force.amax(-1) > 4.) & ~self.collision & ~self.exploded
            new_terms["stable_support"] = support.float() * torch.exp(-18.*(1.-upright))
            new_terms["leg_request"] = self._actions[:, :4].square().mean(-1)
            new_terms["alternating_step"] *= (nearest_dist.amin(-1) < .30).float()
            self.extras.setdefault("log", {}).update({
                "V102/Balance/clean_support_fraction": support.float().mean(),
                "V102/Balance/tilt_deg": torch.rad2deg(torch.acos(upright)).mean(),
                "V102/Balance/travel_m": self.travel.mean(),
                "V102/Balance/leg_action_rms": new_terms["leg_request"].mean().sqrt(),
                "V102/Balance/high_step_fraction": (is_step_up & (rise >= .19)).float().mean(),
            })
        terms.update(new_terms)

        self.forbidden_force_max.zero_()
        self.leg_support_force_max.zero_()
        self.joint_acc_sq.zero_()
        self.step_advance_clean.zero_()
        self.step_advance_scuffed.zero_()
        self.flat_air_delta.zero_()
        return terms

    def _reset_idx(self, ids):
        logs = {}
        if self._v102_ready and ids is not None and len(ids) > 0:
            ended = ids[self.episode_length_buf[ids] > 0]
            if len(ended) > 0:
                safe = ~self.collision[ended] & ~self.reset_terminated[ended] & ~self.exploded[ended]
                ep_success = self.succeeded[ended].clone()
                kinds_e = self.curriculum.kind[ended]
                is_flat = kinds_e == FLAT
                if is_flat.any():
                    stat = self.speed[ended].abs() < 0.05
                    target_travel = (self.speed[ended].abs() * self.episode_length_buf[ended] * self.step_dt).clamp(max=2.0)
                    flat_ok = (~self.airborne[ended]) & torch.where(
                        stat, self.travel[ended].abs() < 0.15, self.travel[ended]*self.speed[ended].sign() >= 0.6 * target_travel,
                    )
                    ep_success = torch.where(is_flat, flat_ok, ep_success)

                passed = ep_success & safe
                is_stairs = (kinds_e == STAIRS_UP) | (kinds_e == STAIRS_DOWN)
                pids_e = self.patch_ids[ended]
                flight_len = (self.bank.finish_x[pids_e] + 0.12).clamp_min(0.4)
                stair_prog = (self.max_x_reached[ended] / flight_len).clamp(0.0, 1.0)
                n_edges = self.bank.edge_count[pids_e].clamp_min(1).float()
                scuff_any = (self.scuffed_steps_l[ended] | self.scuffed_steps_r[ended]).sum(-1).float()
                scuff_ratio = (scuff_any / n_edges).clamp(0.0, 1.0)

                prom_thr = float(self.v102_spec["course"]["stair_promote_progress"])
                promote = torch.where(
                    is_stairs,
                    passed | (safe & (stair_prog >= prom_thr) & (scuff_ratio <= 0.25)),
                    passed,
                )
                demote = ~promote & (
                    self.collision[ended] | self.reset_terminated[ended]
                    | torch.where(is_stairs, stair_prog < 0.35, self.travel[ended] < 0.35)
                )
                regular = ~self.challenge[ended]
                self.curriculum.update(ended[regular], promote[regular], demote[regular])

                steps_e = self.total_phys_steps[ended].clamp_min(1.0)
                double_air_frac = self.double_air_steps[ended] / steps_e
                pitch_mean = self.abs_pitch_sum[ended] / steps_e
                roll_mean = self.abs_roll_sum[ended] / steps_e

                for index, name in enumerate(V102_TERRAIN_KINDS):
                    mask_e = kinds_e == index
                    lanes = ended[mask_e]
                    if len(lanes) == 0:
                        continue
                    prefix = f"V102/{name}/"
                    lanes_passed = passed[mask_e]
                    logs[prefix + "episodes"] = float(len(lanes))
                    logs[prefix + "success_rate"] = lanes_passed.float().mean()
                    logs[prefix + "collision_rate"] = self.collision[lanes].float().mean()
                    logs[prefix + "double_flight_fraction"] = double_air_frac[mask_e].mean()
                    logs[prefix + "abs_pitch_mean_deg"] = pitch_mean[mask_e].mean()
                    logs[prefix + "abs_pitch_peak_deg"] = self.abs_pitch_peak[lanes].mean()
                    logs[prefix + "abs_roll_mean_deg"] = roll_mean[mask_e].mean()
                    logs[prefix + "leg_support_contact_rate"] = self.leg_support_touched[lanes].float().mean()
                    logs[prefix + "leg_support_peak_force_N"] = self.leg_support_peak_force[lanes].mean()
                    if index in (STAIRS_UP, STAIRS_DOWN):
                        logs[prefix + "progress_ratio"] = stair_prog[mask_e].mean()
                        logs[prefix + "scuffed_step_ratio"] = scuff_ratio[mask_e].mean()
                        logs[prefix + "left_scuffed_steps"] = self.scuffed_steps_l[lanes].sum(-1).float().mean()
                        logs[prefix + "right_scuffed_steps"] = self.scuffed_steps_r[lanes].sum(-1).float().mean()
                        logs[prefix + "zero_scuff_success_rate"] = (lanes_passed & (scuff_any[mask_e] == 0)).float().mean()
                        finite_clr = self.min_swing_clearance[lanes]
                        finite_clr = finite_clr[torch.isfinite(finite_clr)]
                        if len(finite_clr) > 0:
                            logs[prefix + "min_swing_clearance_m"] = finite_clr.mean()
                    if self.episodes is not None:
                        for i_loc, lane in enumerate(lanes.tolist()):
                            g_idx = mask_e.nonzero(as_tuple=True)[0][i_loc].item()
                            clr_v = float(self.min_swing_clearance[lane].item())
                            self.episodes.append(dict(
                                lane=lane,
                                terrain=name,
                                level=int(self.curriculum.level[lane].item()),
                                step_height_m=float(self.bank.difficulties[self.patch_ids[lane]].item()),
                                total_steps=int(self.bank.edge_count[self.patch_ids[lane]].item()),
                                command_m_s=float(self.speed[lane].item()),
                                travel_m=float(self.travel[lane].item()),
                                progress_ratio=float(stair_prog[g_idx].item()),
                                success=bool(passed[g_idx].item()),
                                collision=bool(self.collision[lane].item()),
                                left_scuffed_steps=int(self.scuffed_steps_l[lane].sum().item()),
                                right_scuffed_steps=int(self.scuffed_steps_r[lane].sum().item()),
                                min_swing_clearance_m=clr_v if math.isfinite(clr_v) else None,
                                double_flight_fraction=float(double_air_frac[g_idx].item()),
                                abs_pitch_mean_deg=float(pitch_mean[g_idx].item()),
                                abs_pitch_peak_deg=float(self.abs_pitch_peak[lane].item()),
                                abs_roll_mean_deg=float(roll_mean[g_idx].item()),
                                leg_support_touched=bool(self.leg_support_touched[lane].item()),
                                leg_support_peak_force_N=float(self.leg_support_peak_force[lane].item()),
                            ))
        super()._reset_idx(ids)
        self.extras.setdefault("log", {}).update(logs)
