"""V100 end-to-end locomotion on matched collision and ToF terrain meshes."""
from dataclasses import dataclass

import isaaclab.sim as sim
from isaaclab.utils.math import quat_apply, quat_from_euler_xyz
import torch

from .auto_jump import support_geometry
from .auto_jump_landing import LANDING, LandingMonitor
from .auto_jump_sensor import JumpToFStream
from .environment import WheelbipePortEnv
from .motion import PolicyHistory
from .step_jump_fsm import StepJumpFSM, estimate_step
from .terrain_perception import FRAMES, SPEC, TERRAINS, TOF_FRAME_DIM, sensor_observation, surface_mesh
from .tof_array import ToFConfig, rolling_twist


@dataclass(frozen=True)
class LocomotionToF(ToFConfig):
    history_frames = SPEC["history_frames"]


FLAT, UPHILL, DOWNHILL, DROP, STEP = range(len(TERRAINS))


class TerrainPerceptionEnv(WheelbipePortEnv):
    def __init__(self, cfg, surfaces, course_updates, *, unlock_all=False, record_episodes=False, render_mode=None):
        self.surfaces = surfaces
        self.course_updates = course_updates
        self.unlock_all = unlock_all
        self.episodes = [] if record_episodes else None
        self.sensor = None
        self.last_tof_tick = None
        self.building_observation = False
        super().__init__(cfg, render_mode=render_mode)
        self.tof = LocomotionToF()
        self.history = PolicyHistory(self.num_envs, 5, 35, self.device)
        self.encoder = self.asset.encoder_geometry(self.device)
        self.hip_axes = torch.stack((self.encoder.side0_hip_axis_b, self.encoder.side1_hip_axis_b))
        self.wheel_axes = torch.stack((self.encoder.side0_wheel_axis_b, self.encoder.side1_wheel_axis_b))
        self.encoder_ids = [self.motor_ids[i] for i in (0, 1, 3, 4)]
        self.wheel_obs_ids = [4+i for i in self.wheel_target_order]
        self.kinds = torch.tensor([TERRAINS.index(s.kind) for s in surfaces], device=self.device)
        self.role = torch.zeros_like(self.kinds)
        self.rise = torch.tensor([s.rise for s in surfaces], device=self.device)
        self.required_updates = self.rise.new_tensor(list(SPEC["course"]["unlock_fraction"].values()))*course_updates
        self.speed_ranges = self.rise.new_tensor(list(SPEC["course"]["approach_speed_m_s"].values()))
        self.generator = torch.Generator(device=self.device).manual_seed(cfg.seed+391)
        self.speed = torch.zeros_like(self.rise)
        self.spawn_x = torch.zeros_like(self.rise)
        self.wheel_sensor_ids = [self._find_contact_sensor_indices(n)[0] for n in ("left_wheel_link", "right_wheel_link")]
        self.body_sensor_ids = [i for i in range(len(self.contact_sensor.body_names)) if i not in self.wheel_sensor_ids]
        names = ("L_link3", "R_link3")
        self.wheel_body_ids = [self.robot.cad_body_names.index(n) for n in names]
        shapes = {b["name"]: b["collisions"][0] for b in self.asset.spec["bodies"]}
        transforms = self.rise.new_tensor([shapes[n]["origin"] for n in names])
        self.wheel_offset, self.wheel_axis = transforms[:, :3, 3], transforms[:, :3, 2]
        self.radius = self.rise.new_tensor([shapes[n]["radius"] for n in names])
        self.half_width = self.rise.new_tensor([shapes[n]["length"]/2 for n in names])
        axes = {joint["name"]: joint["axis"] for joint in self.asset.spec["joints"]}
        self.wheel_sign = self.rise.new_tensor([1. if axes[n][2] > 0. else -1. for n in ("L_joint3", "R_joint3")])
        self.landing = LandingMonitor(self.num_envs, self.device, self.physics_dt,
                                      SPEC["deck_depth_m"], SPEC["terrain_width_m"])
        for name in ("air_ticks", "support_ticks", "best_clearance", "landing_force", "last_x"):
            setattr(self, name, torch.zeros_like(self.rise))
        for name in ("airborne", "collision", "succeeded", "paid_touchdown", "paid_collision", "paid_success"):
            setattr(self, name, torch.zeros_like(self.role, dtype=torch.bool))
        self.wheel_force = self.rise.new_zeros((self.num_envs, 2))
        self.wheel_xyz = self.rise.new_zeros((self.num_envs, 2, 3))
        self.travel = torch.zeros_like(self.rise)
        self.clearance_delta = torch.zeros_like(self.rise)
        self.sensor = JumpToFStream(self, self.tof, cfg.seed, dropout=cfg.port_tof_dropout,
                                    terrain=(surfaces, surface_mesh))
        self.jump_fsm = StepJumpFSM(self.num_envs, self.device, self.step_dt)
        self.step_visible = torch.zeros_like(self.succeeded)
        self.ever_step_visible = torch.zeros_like(self.succeeded)

    def _spawn_task_terrain(self):
        from pxr import Gf, Usd, UsdGeom, UsdPhysics, Vt

        material = "/World/V100TerrainMaterial"
        self.cfg.terrain.physics_material.func(material, self.cfg.terrain.physics_material)
        stage = self.sim.stage
        for i, surface in enumerate(self.surfaces):
            if not surface.rise:
                continue
            points, faces = surface_mesh(surface, include_floor=False)
            path = self.scene.env_prim_paths[i]+"/V100Terrain"
            mesh = UsdGeom.Mesh.Define(stage, path)
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
            mesh.CreateFaceVertexCountsAttr([3]*len(faces))
            mesh.CreateFaceVertexIndicesAttr(faces.flatten().tolist())
            mesh.CreateSubdivisionSchemeAttr("none")
            mesh.CreateDisplayColorAttr([(0.48, 0.42, 0.32)])
            parent = mesh.GetPrim().GetParent()
            origin = UsdGeom.Xformable(parent).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
            mesh.AddTranslateOp().Set(Gf.Vec3d(*(self.terrain.env_origins[i].tolist()))-origin)
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("none")
            sim.bind_physics_material(path, material, stage=stage)

    def _on_command_updated(self):
        super()._on_command_updated()
        if self.sensor is None:
            return
        if self.building_observation and self.common_step_counter != self.last_tof_tick:
            self._measure_tof()
        self.command.zero_()
        self.command[:, 0] = self.speed*self.jump_fsm.speed_scale
        self.command[:, 2] = self.jump_fsm.yaw
        self.height_cmd.fill_(SPEC["standing_height_m"])
        self.command_generator.is_standing_env.copy_(self.command[:, 0] == 0.)
        self.command_generator.is_heading_env.zero_()
        self.command_generator.special_mode_id.fill_(-1)

    def _get_ctrl_mode_obs_raw(self):
        if self.sensor is None:
            return torch.zeros((self.num_envs, 7), device=self.device)
        return self.jump_fsm.slots.clone()

    def _custom_reset_random(self, ids):
        super()._custom_reset_random(ids)
        if self.sensor is None:
            return
        update = self._get_training_iteration()
        kind = self.kinds[ids]
        unlocked = self.unlock_all | (update >= self.required_updates[kind])
        role = torch.where(unlocked, kind, FLAT)
        self.role[ids] = role
        random = torch.rand((len(ids), 4), device=self.device, generator=self.generator)
        low, high = self.speed_ranges[role].unbind(-1)
        self.speed[ids] = torch.lerp(low, high, random[:, 0])
        self.speed[ids] = self.speed[ids].masked_fill((role == FLAT) & (random[:, 0] < .12), 0.)
        start, end = SPEC["course"]["start_distance_m"]
        x = torch.where(unlocked & (kind != FLAT), -start-(end-start)*random[:, 1], -10.+random[:, 1])
        y = (random[:, 2]-.5)*.14
        self.spawn_x[ids] = self.last_x[ids] = x
        height = torch.full_like(x, SPEC["standing_height_m"])-self.radius.mean()
        joints = self.reset_lookup.sample(height[:, None].expand(-1, 2), x.new_zeros((len(ids), 2)))
        root = self.robot.data.default_root_state[ids].clone()
        root[:, :3] = self.terrain.env_origins[ids]
        root[:, 0] += x
        root[:, 1] += y
        yaw = (2.*random[:, 3]-1.)*torch.deg2rad(x.new_tensor(SPEC["step_jump"]["spawn_yaw_deg"]))*(role == STEP)
        root[:, 3:7] = quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)
        raised_start = (role == DOWNHILL) | (role == DROP)
        root[:, 2] += torch.where(raised_start, self.rise[ids], 0.)-self.collision_support.minimum_z(joints, root[:, 3:7])+.002
        root[:, 7:] = 0.
        self.robot.write_joint_state_to_sim(joints, torch.zeros_like(joints), None, ids)
        self.robot.write_root_state_to_sim(root, ids)
        self.predefined_reset_ground_zero_torque_until_time[ids] = 0.
        self.history.reset(ids)
        self.sensor.reset(ids)
        self.jump_fsm.reset(ids)
        self.step_visible[ids] = False
        self.ever_step_visible[ids] = False
        self.landing.reset(ids)
        for name in ("air_ticks", "support_ticks", "best_clearance", "landing_force", "airborne", "collision",
                     "succeeded", "paid_touchdown", "paid_collision", "paid_success", "clearance_delta",
                     "wheel_force", "wheel_xyz", "travel"):
            getattr(self, name)[ids] = 0
        self._on_command_updated()

    def _measure_tof(self):
        tick = self.common_step_counter
        q = self.obs_joint_pos[:, self.leg_target_order]+self.default_joint_pos[:, self.encoder_ids]
        dq = self.obs_joint_vel[:, self.leg_target_order]
        geometry = self.encoder(q, dq)
        gyro = self.obs_root_ang_vel_b
        gravity, height, _ = support_geometry(self.obs_projected_gravity_b, geometry["wheel_body_m"],
                                               geometry["wheel_body_velocity_m_s"], gyro, self.radius)
        valid = geometry["valid"].all(-1) & (gravity[:, 2] < -.6)
        twist = rolling_twist(geometry, gravity, gyro, self.hip_axes, self.wheel_axes, dq,
                              self.obs_joint_vel[:, self.wheel_obs_ids], self.radius)
        state = q.new_zeros((self.num_envs, 16))
        state[:, 2] = height.mean(-1)
        state[:, 4:7] = gravity
        self.sensor.sample(tick, self, state, twist, valid)
        self.last_tof_tick = tick
        xy, z, returns = self.sensor.point_history(gravity)
        transport = self.sensor.transport
        age = (tick-transport.history_ticks)/self.tof.rate_hz
        fresh = (transport.history_ticks >= 0) & (age < self.tof.max_age_s+.04-1e-5)
        visible, distance, angle, rise = estimate_step(xy, z, returns & fresh[..., None, None])
        self.step_visible.copy_(visible & (transport.age(tick) < self.tof.max_age_s-1e-5))
        self.ever_step_visible |= self.step_visible
        self.jump_fsm.update(visible=self.step_visible, distance=distance, angle=angle, rise=rise,
            frame=transport.newest, speed=twist[:, 0], gyro=gyro[:, 2], command=self.speed,
            upright=valid & (gravity[:, :2].norm(dim=-1) < .24))
        self.tof_xy, self.tof_z = xy, z

    def _get_observations(self):
        self.building_observation = True
        try:
            obs = super()._get_observations()
        finally:
            self.building_observation = False
        if self.sensor is None:
            return obs
        tick = self.common_step_counter
        transport = self.sensor.transport
        tof = sensor_observation(transport.history, self.tof_xy, self.tof_z, transport.history_ticks, tick, self.tof)
        obs["policy"] = torch.cat((self.history.update(obs["policy"], tick), tof), dim=-1)
        root_x = (self.robot.data.root_link_pos_w-self.terrain.env_origins)[:, 0]
        privileged = torch.column_stack((root_x.clamp(-3., 3.), self.rise*(self.role != FLAT),
            self.wheel_force.clamp(0., 300.)/100., self.wheel_xyz[..., 0].clamp(-3., 3.),
            self.airborne.float(), self.collision.float(), self.succeeded.float()))
        obs["critic"] = torch.cat((obs["critic"], torch.nn.functional.one_hot(self.role, len(TERRAINS)), privileged), dim=-1)
        frames = tof.reshape(self.num_envs, FRAMES, TOF_FRAME_DIM)
        self.extras.setdefault("log", {}).update({"V100/ToF/usable_frame_fraction": frames[..., -1].mean(),
            "V100/ToF/valid_zone_fraction": frames[..., 64:128].mean(),
            "V100/Jump/visible_fraction": self.step_visible.float().mean(),
            "V100/Jump/aligning_fraction": self.jump_fsm.slots[:, 1].mean(),
            "V100/Jump/request_active_fraction": self.jump_fsm.slots[:, 4].mean()})
        return obs

    def _apply_action(self):
        super()._apply_action()
        if self.sensor is None:
            return
        data = self.robot.data
        q = data.body_link_quat_w[:, self.wheel_body_ids]
        centers = (data.body_link_pos_w[:, self.wheel_body_ids]-self.terrain.env_origins[:, None]
                   +quat_apply(q, self.wheel_offset.expand(self.num_envs, -1, -1)))
        axis = quat_apply(q, self.wheel_axis.expand(self.num_envs, -1, -1))
        extent = self.radius[:, None]*(1.-axis.square()).clamp_min(0.).sqrt()+self.half_width[:, None]*axis.abs()
        self.wheel_xyz = centers
        force = self.contact_sensor.data.net_forces_w
        self.wheel_force = force[:, self.wheel_sensor_ids, 2]
        air = (self.wheel_force < 3.).all(-1)
        self.air_ticks = torch.where(air, self.air_ticks+1, 0.)
        self.airborne |= (self.air_ticks >= 3) & (data.root_lin_vel_w[:, 2] > .1)
        step = self.role == STEP
        drop = self.role == DROP
        x = centers[..., 0]
        bottom = centers[..., 2]-extent[..., 2]
        clearance = bottom-self.rise[:, None]
        strikes = ((x+extent[..., 0] >= -.02) & (x < .015) & (clearance < -.005)
                   & (force[:, self.wheel_sensor_ids, 0] < -8.)).any(-1)
        age = self.episode_length_buf*self.step_dt+(self.port_physics_calls-1)%self.cfg.decimation*self.physics_dt
        self.collision |= (age > .12) & ((force[:, self.body_sensor_ids].norm(dim=-1).amax(-1) > 8.) | (step & strikes))
        calm = (data.projected_gravity_b[:, 2] < -.975) & (data.root_lin_vel_w[:, 2].abs() < .25)
        self.landing.observe(age=age, active=step, airborne=self.airborne, wheel_xy=centers[..., :2],
                             extent_xy=extent[..., :2], height_error=clearance, force_z=self.wheel_force, calm=calm)
        self.succeeded |= (step & self.landing.clears_edge & self.landing.safe_touchdown
                           & self.landing.stable_inside & ~self.collision)
        on_lower_deck = drop & (x-extent[..., 0] >= .06).all(-1) & (bottom.abs() < .025).all(-1)
        self.landing_force = torch.where(on_lower_deck, torch.maximum(self.landing_force, self.wheel_force.sum(-1)), self.landing_force)
        stable = on_lower_deck & (self.wheel_force > 4.).all(-1) & calm
        self.support_ticks = torch.where(stable, self.support_ticks+1, 0.)
        self.succeeded |= (self.support_ticks*self.physics_dt >= LANDING["minimum_stable_support_s"]) & ~self.collision
        ramp = (self.role == UPHILL) | (self.role == DOWNHILL)
        self.succeeded |= (ramp & (x-extent[..., 0] > SPEC["ramp_length_m"]+.15).all(-1)
                           & (self.wheel_force > 4.).all(-1) & ~self.collision)
        # Pay only new progress toward wheel clearance at the front edge.
        approach = ((x.amin(-1)+.55)/.60).clamp(0., 1.)
        fraction = ((bottom.amin(-1)+.015)/(self.rise+.015)).clamp(0., 1.)
        next_clearance = torch.maximum(self.best_clearance, approach*fraction*step*~self.collision)
        self.clearance_delta += next_clearance-self.best_clearance
        self.best_clearance = next_clearance

    def _get_dones(self):
        terminated, timed_out = super()._get_dones()
        if self.sensor is None:
            return terminated, timed_out
        x, y = (self.robot.data.root_link_pos_w-self.terrain.env_origins)[:, :2].unbind(-1)
        boundary = (y.abs() > SPEC["terrain_width_m"]/2.-.12) | (x < self.spawn_x-1.1)
        finished_lane = torch.where(self.role == FLAT, x >= -6.8, x >= 3.3)
        # A timed end of the lane is separate from falling or leaving the corridor.
        return terminated | boundary, timed_out | finished_lane | ((self.role == STEP) & self.succeeded)

    def _postprocess_reward_terms(self, terms):
        terms = super()._postprocess_reward_terms(terms)
        if self.sensor is None:
            return terms
        data = self.robot.data
        x = (data.root_link_pos_w-self.terrain.env_origins)[:, 0]
        dx = x-self.last_x
        self.last_x.copy_(x)
        self.travel.copy_(x-self.spawn_x)
        progress = (dx/self.step_dt/1.4).clamp(-1., 1.)
        ground = (self.wheel_force > 4.).all(-1)
        step, drop = self.role == STEP, self.role == DROP
        traversal = ((step | drop) & (x > -.75) & ~self.succeeded)
        speed_error = data.root_lin_vel_b[:, 0]-self.command[:, 0]
        movement = torch.where(self.command[:, 0] > 0., (data.root_lin_vel_b[:, 0]/.25).clamp(0., 1.), 1.)
        yaw = torch.where(self.jump_fsm.slots[:, 1].bool(),
                          data.root_ang_vel_b[:, 2]-self.jump_fsm.yaw, data.heading_w)
        action_rate = (self._actions-self._previous_actions).square().mean(-1).clamp(max=1.)
        brake = traversal & (self.speed > 0.)
        grounded_posture = (-data.projected_gravity_b[:, 2]-.85).clamp(0., .15)/.15
        wheel_speed = data.joint_vel[:, [self.motor_ids[i] for i in (2, 5)]]*self.radius*self.wheel_sign
        rolling_error = (wheel_speed-data.root_lin_vel_b[:, :1]).abs().mean(-1).clamp(max=1.)
        risk = drop & (x > -.35) & ~ground & ~self.succeeded
        vertical_speed = data.root_lin_vel_w[:, 2]
        both_down = self.landing.first_touchdown_s.isfinite().all(-1)
        margin = self.landing.first_touchdown_margin.amin(-1).nan_to_num()
        touchdown = step & both_down & ~self.paid_touchdown
        success = self.succeeded & ~self.paid_success & ~self.reset_terminated
        collision = self.collision & ~self.paid_collision
        self.paid_touchdown |= touchdown
        self.paid_success |= success
        self.paid_collision |= collision
        terms.update(tracking=torch.exp(-(speed_error/.40).square())*movement*torch.where(brake, .35, 1.),
            heading=torch.where(self.speed > 0., movement, 1.)*torch.exp(-(yaw/.45).square()),
            progress=progress*(self.speed > 0.), posture=grounded_posture*ground*movement*~traversal,
            action_rate=action_rate, effort=(self.motor_effort.square().mean(-1)/36.).clamp(max=1.),
            projection=self._leg_target_projection_cost().clamp(max=1.),
            clearance_progress=self.clearance_delta/self.step_dt,
            down_descent=risk*((-vertical_speed-.45)/.6).clamp(0., 1.),
            slope_slip=((self.role == UPHILL) | (self.role == DOWNHILL))*ground*rolling_error,
            flat_air=(self.role == FLAT) & (self.air_ticks*self.physics_dt > .035),
            touchdown_margin=(touchdown & self.landing.first_touchdown_deck.all(-1) & ~self.collision)
                *(margin/SPEC["landing_target_m"]).clamp(0., 1.)/self.step_dt,
            edge_risk=touchdown*((LANDING["minimum_tire_to_edge_m"]-margin)/LANDING["minimum_tire_to_edge_m"]).clamp(0., 1.)/self.step_dt,
            success=success/self.step_dt, collision=collision/self.step_dt, failure=self.reset_terminated/self.step_dt)
        self.clearance_delta.zero_()
        return terms

    def _reset_idx(self, ids):
        logs = {}
        if self.sensor is not None and ids is not None:
            ended = ids[self.episode_length_buf[ids] > 0]
            for index, name in enumerate(TERRAINS):
                lanes = ended[self.role[ended] == index]
                if not len(lanes):
                    continue
                prefix = f"V100/{name}/"
                logs[prefix+"episodes"] = float(len(lanes))
                logs[prefix+"collision_rate"] = self.collision[lanes].float().mean()
                safe = ~self.collision[lanes] & ~self.reset_terminated[lanes]
                success = self.succeeded[lanes]
                if index == FLAT:
                    stationary = self.speed[lanes] == 0.
                    target_travel = (self.speed[lanes]*self.episode_length_buf[lanes]*self.step_dt).clamp(max=2.)
                    success = (~self.airborne[lanes]) & torch.where(stationary, self.travel[lanes].abs() < .10,
                                                                   self.travel[lanes] >= .6*target_travel)
                    logs[prefix+"unexpected_jump_rate"] = self.airborne[lanes].float().mean()
                logs[prefix+"success_rate"] = (success & safe).float().mean()
                logs[prefix+"step_detected_rate"] = self.ever_step_visible[lanes].float().mean()
                logs[prefix+"jump_request_rate"] = self.jump_fsm.fired[lanes].float().mean()
                if self.episodes is not None:
                    margins = self.landing.first_touchdown_margin[lanes].tolist()
                    for lane, speed, distance, passed, hit, requested, pair in zip(
                            lanes.tolist(), self.speed[lanes].tolist(), self.travel[lanes].tolist(),
                            (success & safe).tolist(), self.collision[lanes].tolist(),
                            self.jump_fsm.fired[lanes].tolist(), margins, strict=True):
                        self.episodes.append(dict(lane=lane, terrain=name, difficulty=self.surfaces[lane].difficulty,
                            command_m_s=speed, travel_m=distance, success=passed, collision=hit, jump_requested=requested,
                            first_touchdown_margin_m=[v if v == v else None for v in pair]))
                if index == DROP:
                    logs[prefix+"lower_landing_force_peak_N"] = self.landing_force[lanes].mean()
                if index == STEP:
                    for side, column in (("left", 0), ("right", 1)):
                        margin = self.landing.first_touchdown_margin[lanes, column]
                        if margin.isfinite().any():
                            logs[prefix+side+"_touchdown_margin_m"] = margin.nanmean()
                    logs[prefix+"interior_touchdown_rate"] = self.landing.safe_touchdown[lanes].float().mean()
        super()._reset_idx(ids)
        self.extras.setdefault("log", {}).update(logs)
