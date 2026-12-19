"""V100 physics fixture that drives the frozen V24 actor through its command ABI."""
import torch
import isaaclab.sim as sim
from isaaclab.utils.math import quat_apply, quat_from_euler_xyz

from .auto_jump import CONTRACT, FIELDS, MAX_DEPTH_AGE_S, JumpLatch, current_distance, obstacle, riser_coordinates, support_geometry
from .auto_jump_landing import LandingMonitor
from .depth_camera import DepthCameraConfig
from .environment import WheelbipePortEnv
from .mixed_curriculum import TaskSchedule
from types import SimpleNamespace
from .motion import PolicyHistory
from .tof_array import rolling_twist
from .tof_trigger import ToFJumpLatch, tof_riser_coordinates


class AutoJumpEnv(WheelbipePortEnv):
    def __init__(self, cfg, cases, mode, *, model=None, window=None, tof=None, render_mode=None):
        self.cases, self.mode = cases, mode
        self.trigger_model = model
        self.tof = tof
        self.sensor = None
        self._building_observation = False
        self.last_decision = -1
        super().__init__(cfg, render_mode=render_mode)
        range_cfg = self.tof if self.tof is not None else DepthCameraConfig()
        self.lens = torch.tensor(range_cfg.position_m, device=self.device)
        self.commands = torch.tensor([[case.speed, 0., 0.] for case in cases], device=self.device)
        self.crossing_speed = self.commands.new_tensor([case.speed if case.crossing_speed is None else
                                                        case.crossing_speed for case in cases])
        self.crossing_start = self.commands.new_tensor([case.crossing_start_s for case in cases])
        self.approach_height = self.commands.new_tensor([case.approach_height for case in cases])
        self.clock_lead = self.commands.new_tensor([case.jump_clock_lead_s for case in cases])
        self.request_distance = torch.tensor([case.request_distance for case in cases], device=self.device)
        self.rise = torch.tensor([case.terrain_height for case in cases], device=self.device)
        self.up = torch.tensor([case.surface == "up" for case in cases], device=self.device)
        self.request_s = torch.full_like(self.rise, torch.inf)
        self.first_request_s = torch.full_like(self.rise, torch.nan)
        self.request_dx = torch.full_like(self.rise, torch.nan)
        self.request_vx = torch.full_like(self.rise, torch.nan)
        self.request_state = self.rise.new_full((self.num_envs, len(FIELDS)), torch.nan)
        self.request_count = torch.zeros_like(self.rise, dtype=torch.int32)
        self.apex = self.rise.new_tensor([case.apex for case in cases])
        self.succeeded = torch.zeros_like(self.up)
        self.finished = torch.zeros_like(self.up)
        self.terminated = torch.zeros_like(self.up)
        self.struck_body = torch.zeros_like(self.up)
        self.struck_wheel = torch.zeros_like(self.up)
        self.entered_air = torch.zeros_like(self.up)
        self.air_ticks = torch.zeros_like(self.request_count)
        self.airborne_s = torch.full_like(self.rise, torch.nan)
        self.airborne_vx = torch.full_like(self.rise, torch.nan)
        self.first_visible_s = torch.full_like(self.rise, torch.nan)
        self.first_visible_m = torch.full_like(self.rise, torch.nan)
        self.first_visible_vx = torch.full_like(self.rise, torch.nan)
        self.first_visible_est_m = torch.full_like(self.rise, torch.nan)
        self.first_visible_age_s = torch.full_like(self.rise, torch.nan)
        self.landing = LandingMonitor(self.num_envs, self.device, self.physics_dt,
                                      .8 if getattr(cfg,"double_step",False) else CONTRACT["platform_depth_m"],
                                      CONTRACT["platform_width_m"])
        self.max_wheel_x_above_top = torch.full_like(self.rise, -torch.inf)
        self.min_lens_distance = torch.full_like(self.rise, torch.inf)
        self.body_strike_s = torch.full_like(self.rise, torch.nan)
        self.peak_bottom = torch.zeros_like(self.rise)
        self.history = PolicyHistory(self.num_envs, 5, 35, self.device)
        latch_type = ToFJumpLatch if self.tof is not None else JumpLatch
        self.latch = latch_type(self.num_envs, self.device)
        self.encoder = self.asset.encoder_geometry(self.device)
        self.encoder_hip_axes = torch.stack((self.encoder.side0_hip_axis_b, self.encoder.side1_hip_axis_b))
        self.encoder_wheel_axes = torch.stack((self.encoder.side0_wheel_axis_b, self.encoder.side1_wheel_axis_b))
        self.encoder_joint_ids = [self.motor_ids[i] for i in (0, 1, 3, 4)]
        self.wheel_obs_ids = [4+i for i in self.wheel_target_order]
        axes = {joint["name"]: joint["axis"] for joint in self.asset.spec["joints"]}
        self.wheel_sign = self.rise.new_tensor([1. if axes[n][2] > 0 else -1. for n in ("L_joint3", "R_joint3")])
        self.wheel_sensor_ids = [self._find_contact_sensor_indices(n)[0]
                                 for n in ("left_wheel_link", "right_wheel_link")]
        self.body_sensor_ids = [i for i in range(len(self.contact_sensor.body_names)) if i not in self.wheel_sensor_ids]
        names = ("L_link3", "R_link3")
        self.wheel_body_ids = [self.robot.cad_body_names.index(n) for n in names]
        shapes = {b["name"]: b["collisions"][0] for b in self.asset.spec["bodies"]}
        transforms = self.rise.new_tensor([shapes[n]["origin"] for n in names])
        self.wheel_offset = transforms[:, :3, 3]
        self.wheel_axis = transforms[:, :3, 2]
        self.radius = self.rise.new_tensor([shapes[n]["radius"] for n in names])
        self.half_width = self.rise.new_tensor([shapes[n]["length"]/2 for n in names])
        self.perception = None
        self.window = window
        self.samples = []

    def _spawn_task_terrain(self):
        from pxr import Usd, UsdGeom

        floor_material = self.cfg.terrain.physics_material
        material = sim.RigidBodyMaterialCfg(static_friction=floor_material.static_friction,
                                             dynamic_friction=floor_material.dynamic_friction,
                                             restitution=0.)
        for i, case in enumerate(self.cases):
            box = obstacle(case)
            if box is None:
                continue
            center, size = box
            double = getattr(self.cfg, "double_step", False)
            if double:
                center = (.4,0.,case.rise*.5)
                size = (.8,size[1],case.rise)
            path = self.scene.env_prim_paths[i]
            prim = self.sim.stage.GetPrimAtPath(path)
            env_xyz = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
            origin = self.terrain.env_origins[i].tolist()
            cfg = sim.CuboidCfg(size=size, collision_props=sim.CollisionPropertiesCfg(),
                                physics_material=material)
            cfg.func(path+"/AutoJumpTerrain", cfg, translation=tuple(o-e+c for o, e, c in zip(origin, env_xyz, center)))

            if double:
                cfg.size = (1.2,size[1],2*case.rise)
                center = (1.4,0.,case.rise)
                cfg.func(path+"/SecondStep", cfg, translation=tuple(o-e+c for o,e,c in zip(origin,env_xyz,center)))

    def _custom_reset_random(self, ids):
        super()._custom_reset_random(ids)
        if not hasattr(self, "history"):
            return
        length = self.approach_height[ids, None].expand(-1, 2)-.06
        positions = self.reset_lookup.sample(length, self.rise.new_zeros((len(ids), 2)))
        rows = [self.cases[i] for i in ids.tolist()]
        root = self.robot.data.default_root_state[ids].clone()
        root[:, :3] = self.terrain.env_origins[ids]
        yaw = root.new_tensor([case.yaw_deg for case in rows]).deg2rad()
        root[:, 3:7] = quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)
        root[:, 0] -= root.new_tensor([case.start_distance for case in rows]) + self.lens[0]*yaw.cos()
        root[:, 1] += root.new_tensor([case.lateral_m for case in rows])
        surface = root.new_tensor([-case.terrain_height if case.surface == "down" else 0. for case in rows])
        minimum = self.collision_support.minimum_z(positions, root[:, 3:7])
        root[:, 2] += surface - minimum + .002
        root[:, 7:] = 0.
        self.robot.write_joint_state_to_sim(positions, torch.zeros_like(positions), None, ids)
        self.robot.write_root_state_to_sim(root, ids)
        self.predefined_reset_ground_zero_torque_until_time[ids] = 0.
        self.request_s[ids] = torch.inf
        self.history.reset(ids)
        self.latch.reset(ids)
        if self.sensor is not None:
            self.sensor.reset(ids)

    def _age(self, physics=False):
        age = self.episode_length_buf.float()*self.step_dt
        if physics:
            age = age+((self.port_physics_calls-1) % self.cfg.decimation)*self.physics_dt
        return age

    def _reference(self, physics=False):
        age = self._age(physics)
        # Evaluate the frozen training schedule on the external request clock.
        active = torch.isfinite(self.request_s)
        elapsed = torch.where(active, age-self.request_s+self.clock_lead, 0.)
        schedule = SimpleNamespace(has_platform=False, spec=self.cfg.port_mixed_spec,
                                   delay=torch.zeros_like(age), apex=self.apex,
                                   pre_jump_height=self.approach_height, requesters=lambda: active,
                                   mask=lambda _: torch.zeros_like(active))
        return TaskSchedule.reference(schedule, elapsed)

    def _jump_pd_active(self):
        if not hasattr(self, "request_s"):
            return super()._jump_pd_active()
        ref = self._reference(physics=True)
        return ref["requested"] & ref["active"]

    def _tuck_compensation_eligible(self):
        if not hasattr(self, "request_s"):
            return super()._tuck_compensation_eligible()
        return self._reference(physics=True)["flight"]

    def _leg_target_overtravel_mask(self, *, physics=False):
        if not hasattr(self, "request_s"):
            return super()._leg_target_overtravel_mask(physics=physics)
        ref = self._reference(physics)
        return ref["requested"] & ref["active"]

    def _get_ctrl_mode_obs_raw(self):
        raw = super()._get_ctrl_mode_obs_raw()
        if not hasattr(self, "request_s"):
            return raw
        age = self._age()
        requested = age >= self.request_s
        raw[requested] = 0.
        raw[requested, 4] = 1.
        raw[requested, 5] = self.apex[requested]
        raw[requested, 6] = (age-self.request_s+self.clock_lead)[requested].clamp(0., 6.)
        return raw

    def _get_observations(self):
        self._building_observation = True
        try:
            obs = super()._get_observations()
        finally:
            self._building_observation = False
        if hasattr(self, "history"):
            obs["policy"] = self.history.update(obs["policy"], self.common_step_counter)
        return obs

    def _on_command_updated(self):
        super()._on_command_updated()
        if not hasattr(self, "request_s"):
            return
        self.command.copy_(self.commands)
        t = self._age()-self.request_s
        blend = ((t-self.crossing_start)/.10).clamp(0., 1.)
        self.command[:, 0] += blend*(self.crossing_speed-self.commands[:, 0])
        self.command[self.terminated] = 0.
        self.command_generator.vel_command_b.copy_(self.command)
        self.command_generator.is_standing_env.zero_()
        self.command_generator.is_heading_env.zero_()
        self.command_generator.special_mode_id.fill_(-1)
        if self._building_observation and self.last_decision != self.common_step_counter:
            self.last_decision = self.common_step_counter
            self._decide()
        reference = self._reference()
        self.height_cmd.copy_(torch.where(reference["requested"], reference["height"], self.approach_height))

    def _lens_distance_truth(self):
        data = self.robot.data
        lens_x = quat_apply(data.root_quat_w, self.lens.expand(self.num_envs, -1))[:, 0]
        return self.terrain.env_origins[:, 0] - (data.root_pos_w[:, 0]+lens_x)

    def _proprioception(self):
        q = self.obs_joint_pos[:, self.leg_target_order] + self.default_joint_pos[:, self.encoder_joint_ids]
        dq = self.obs_joint_vel[:, self.leg_target_order]
        geo = self.encoder(q, dq)
        gyro = self.obs_root_ang_vel_b
        gravity, h, dh = support_geometry(self.obs_projected_gravity_b, geo["wheel_body_m"],
                                          geo["wheel_body_velocity_m_s"], gyro, self.radius)
        wheel_rates = self.obs_joint_vel[:, self.wheel_obs_ids]
        speed = wheel_rates*self.wheel_sign*self.radius
        state = torch.cat((speed, h.mean(-1, keepdim=True), dh[:, None], gravity, gyro,
                           geo["wheel_body_m"][:, :, 0], (h[:, 0]-h[:, 1])[:, None],
                           self.command[:, (0, 2)], torch.zeros_like(dh)[:, None]), dim=-1)
        valid = geo["valid"].all(-1) & (gravity[:, 2] < -.6)
        if self.tof is None and not hasattr(self,"pilot"):
            return state, valid, None
        twist = rolling_twist(geo, gravity, gyro, self.encoder_hip_axes, self.encoder_wheel_axes, dq, wheel_rates, self.radius)
        return state, valid, twist

    def _measure_terrain(self, age):
        state, geometry_ok, twist = self._proprioception()
        if self.tof is not None:
            tick = self.common_step_counter
            self.sensor.sample(tick, self, state, twist, geometry_ok)
            state[:, -1] = self.sensor.age(tick)
        else:
            self.sensor.capture(self._sim_step_counter, self)
            state[:, -1] = self.sensor.age(self._sim_step_counter)
        images, depth_ok = self.sensor.read(state)
        if self.tof is not None:
            distance, _, points = tof_riser_coordinates(images)
            usable = (state[:, -1] < self.tof.max_age_s-1e-5) & depth_ok & geometry_ok
            visible = usable & (points >= 3)
        else:
            distance, points = riser_coordinates(images, state)
            distance = current_distance(distance, state)
            usable = (state[:, -1] < MAX_DEPTH_AGE_S) & depth_ok & geometry_ok
            visible = usable & (points >= 6)
        first_view = visible & ~self.finished & torch.isnan(self.first_visible_s)
        self.first_visible_s[first_view] = age[first_view]
        self.first_visible_m[first_view] = self._lens_distance_truth()[first_view]
        self.first_visible_vx[first_view] = self.robot.data.root_lin_vel_w[first_view, 0]
        self.first_visible_est_m[first_view] = distance[first_view]
        self.first_visible_age_s[first_view] = state[first_view, -1]
        return images, state, usable, visible

    def _decide(self):
        age = self._age()
        ready = (age >= .40) & ~self.finished & ~torch.isfinite(self.request_s)
        state = None
        if self.sensor is not None:
            images, state, usable, visible = self._measure_terrain(age)
        if hasattr(self,"pilot"):
            detected, state = self.pilot.decide(self)
            fire = ready & detected
            if self.brake_speed is not None:
                short = fire & torch.isfinite(self.pilot.track.second)
                self.crossing_speed[short] = self.brake_speed
                self.crossing_start[short] = self.brake_start
        elif self.mode == "oracle":
            fire = ready & self.up & (self._lens_distance_truth() <= self.request_distance)
            if state is None and fire.any():
                state, _, _ = self._proprioception()
        elif self.mode == "collect":
            self.samples.append((images.cpu().half(), state.cpu(), self._lens_distance_truth().cpu(),
                                 (ready & usable).cpu()))
            return
        elif self.mode == "auto":
            net_state = torch.nan_to_num(state, nan=0., posinf=1., neginf=-1.)
            logit, distance, auxiliary = self.trigger_model(images, net_state)
            probability = logit.sigmoid()
            if self.tof is not None:
                self.perception = (probability, distance, auxiliary)
                fire = self.latch.update(probability, distance, auxiliary, state, visible, ready, self.window)
            else:
                timing = auxiliary.sigmoid()
                self.perception = (probability, current_distance(distance, state), timing)
                fire = self.latch.update(probability, timing, distance, state, visible, ready, self.window)
        else:
            return
        if state is not None:
            self.request_state[fire] = state[fire]
        self.request_s[fire] = age[fire]
        self.first_request_s[fire] = age[fire]
        self.request_dx[fire] = self._lens_distance_truth()[fire]
        self.request_vx[fire] = self.robot.data.root_lin_vel_w[fire, 0]
        self.request_count += fire.int()

    def _apply_action(self):
        if hasattr(self, "pilot"):
            self.pilot.capture(self)
        if self.sensor is not None and self.tof is None:
            self.sensor.capture(self._sim_step_counter-1, self)
        super()._apply_action()
        if hasattr(self, "request_s"):
            self._observe_crossing()

    def _observe_crossing(self):
        data = self.robot.data
        size = (self.num_envs, -1, -1)
        q = data.body_quat_w[:, self.wheel_body_ids]
        centers = (data.body_pos_w[:, self.wheel_body_ids] - self.terrain.env_origins[:, None]
                   + quat_apply(q, self.wheel_offset.expand(*size)))
        axis = quat_apply(q, self.wheel_axis.expand(*size))
        extent = self.radius[:, None]*(1.-axis.square()).clamp_min(0.).sqrt()+self.half_width[:, None]*axis.abs()
        x = centers[..., 0]
        bottom = centers[..., 2]-extent[..., 2]
        z_force = self.contact_sensor.data.net_forces_w[:, self.wheel_sensor_ids, 2]
        body_force = self.contact_sensor.data.net_forces_w[:, self.body_sensor_ids].norm(dim=-1).amax(-1)
        alive = ~self.finished
        reaches_front_edge = x + extent[..., 0] >= 0.
        clearance = bottom-self.rise[:, None]
        before_platform = reaches_front_edge & (x <= .015) & self.up[:, None] & alive[:, None]
        self.peak_bottom = torch.where(alive, torch.maximum(self.peak_bottom, bottom.amin(-1)), self.peak_bottom)
        distance = self._lens_distance_truth()
        self.min_lens_distance = torch.where(alive, torch.minimum(self.min_lens_distance, distance), self.min_lens_distance)
        wheel_x = x.amin(-1).masked_fill(~((clearance >= .003).all(-1) & alive), -torch.inf)
        self.max_wheel_x_above_top = torch.maximum(self.max_wheel_x_above_top, wheel_x)
        body_strike = alive & (distance < .06) & (body_force > 5.)
        first = body_strike & ~self.struck_body
        self.body_strike_s[first] = self._age(True)[first]
        self.struck_body |= body_strike
        # Lateral reaction at the leading face, before a surface landing can occur.
        x_force = self.contact_sensor.data.net_forces_w[:, self.wheel_sensor_ids, 0]
        self.struck_wheel |= (before_platform & (clearance < -.005) & (x_force < -8.) & (z_force < 5.)).any(-1)
        requested = torch.isfinite(self.request_s)
        air = alive & requested & (z_force < 3.).all(-1) & (data.root_lin_vel_w[:, 2] > .10)
        self.air_ticks = torch.where(air, self.air_ticks+1, 0)
        new_air = (self.air_ticks >= 3) & ~self.entered_air
        self.airborne_s[new_air] = self._age(True)[new_air]
        self.airborne_vx[new_air] = data.root_lin_vel_w[new_air, 0]
        self.entered_air |= new_air
        calm = (data.projected_gravity_b[:, 2] < -.975) & (data.root_lin_vel_w[:, 2].abs() < .25)
        self.landing.observe(age=self._age(True), active=alive & self.up, airborne=self.entered_air,
                             wheel_xy=centers[..., :2], extent_xy=extent[..., :2], height_error=clearance,
                             force_z=z_force, calm=calm)
        successful = (self.landing.stable_inside & self.landing.safe_touchdown
                      & self.landing.clears_edge & ~self.struck_body & ~self.struck_wheel)
        self.succeeded |= successful
        safe = self.landing.safe_touchdown & self.landing.clears_edge & ~self.struck_body & ~self.struck_wheel
        self.finished |= successful | (self.landing.stable_on_deck & ~safe)

    def _get_dones(self):
        terminate, timeout = super()._get_dones()
        if hasattr(self, "terminated"):
            self.terminated |= terminate & ~self.finished
            self.finished |= terminate | timeout
        return terminate, timeout
