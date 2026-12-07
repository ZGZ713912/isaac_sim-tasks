"""V100 physics fixture that drives the frozen V24 actor through its command ABI."""
import torch
import isaaclab.sim as sim
from isaaclab.utils.math import quat_apply, quat_from_euler_xyz

from .auto_jump import CONTRACT, FIELDS, STANDING, JumpLatch, current_distance, obstacle, riser_coordinates, support_geometry
from .depth_camera import DepthCameraConfig
from .environment import WheelbipePortEnv
from .mixed_curriculum import flat_jump_reference
from .motion import PolicyHistory


class AutoJumpEnv(WheelbipePortEnv):
    def __init__(self, cfg, cases, mode, *, model=None, window=None, render_mode=None):
        self.cases, self.mode = cases, mode
        self.trigger_model = model
        self.sensor = None
        self._building_observation = False
        self.last_decision = -1
        super().__init__(cfg, render_mode=render_mode)
        self.lens = torch.tensor(DepthCameraConfig().position_m, device=self.device)
        self.commands = torch.tensor([[case.speed, 0., 0.] for case in cases], device=self.device)
        self.crossing_speed = self.commands.new_tensor([case.speed if case.crossing_speed is None else
                                                        case.crossing_speed for case in cases])
        self.crossing_start = self.commands.new_tensor([case.crossing_start_s for case in cases])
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
        self.landed_s = torch.full_like(self.rise, torch.nan)
        self.landing_x = torch.full_like(self.rise, torch.nan)
        self.stable_time = torch.zeros_like(self.rise)
        self.edge_clearance = torch.full_like(self.rise, torch.inf)
        self.max_wheel_x_above_top = torch.full_like(self.rise, -torch.inf)
        self.min_lens_distance = torch.full_like(self.rise, torch.inf)
        self.body_strike_s = torch.full_like(self.rise, torch.nan)
        self.peak_bottom = torch.zeros_like(self.rise)
        self.history = PolicyHistory(self.num_envs, 5, 35, self.device)
        self.latch = JumpLatch(self.num_envs, self.device)
        self.encoder = self.asset.encoder_geometry(self.device)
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
            path = self.scene.env_prim_paths[i]
            prim = self.sim.stage.GetPrimAtPath(path)
            env_xyz = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
            origin = self.terrain.env_origins[i].tolist()
            cfg = sim.CuboidCfg(size=size, collision_props=sim.CollisionPropertiesCfg(),
                                visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.49, .43, .30)),
                                physics_material=material)
            cfg.func(path+"/AutoJumpTerrain", cfg, translation=tuple(o-e+c for o, e, c in zip(origin, env_xyz, center)))

    def _custom_reset_random(self, ids):
        super()._custom_reset_random(ids)
        if not hasattr(self, "history"):
            return
        positions = self.reset_lookup.sample(self.rise.new_full((len(ids), 2), STANDING-.06),
                                              self.rise.new_zeros((len(ids), 2)))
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
        return flat_jump_reference(age, self.request_s, self.apex, torch.isfinite(self.request_s),
                                   torch.zeros_like(self.up), self.cfg.port_mixed_spec["jump"])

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
        raw[requested, 6] = (age-self.request_s)[requested].clamp(0., 6.)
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
        self.height_cmd.copy_(self._reference()["height"])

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
        speed = self.obs_joint_vel[:, self.wheel_obs_ids]*self.wheel_sign*self.radius
        age = (torch.zeros_like(dh) if self.sensor is None else self.sensor.age(self._sim_step_counter))
        state = torch.cat((speed, h.mean(-1, keepdim=True), dh[:, None], gravity, gyro,
                           geo["wheel_body_m"][:, :, 0], (h[:, 0]-h[:, 1])[:, None],
                           self.command[:, (0, 2)], age[:, None]), dim=-1)
        return state, geo["valid"].all(-1)

    def _decide(self):
        age = self._age()
        ready = (age >= .40) & ~self.finished & ~torch.isfinite(self.request_s)
        if self.mode == "oracle":
            fire = ready & self.up & (self._lens_distance_truth() <= self.request_distance)
            if fire.any():
                state, _ = self._proprioception()
                self.request_state[fire] = state[fire]
        elif self.sensor is not None:
            self.sensor.capture(self._sim_step_counter, self)
            state, geometry_ok = self._proprioception()
            images, depth_ok = self.sensor.read(state)
            if self.mode == "collect":
                self.samples.append((images.cpu().half(), state.cpu(), self._lens_distance_truth().cpu(),
                                     (ready & geometry_ok & depth_ok).cpu()))
                return
            terrain, distance, timing = self.trigger_model(images, state)
            probability, timing = terrain.sigmoid(), timing.sigmoid()
            self.perception = (probability, current_distance(distance, state), timing)
            _, riser_pixels = riser_coordinates(images, state)
            fire = self.latch.update(probability, timing, distance, state,
                                     depth_ok & geometry_ok & (riser_pixels >= 6), ready, self.window)
            self.request_state[fire] = state[fire]
        else:
            return
        self.request_s[fire] = age[fire]
        self.first_request_s[fire] = age[fire]
        self.request_dx[fire] = self._lens_distance_truth()[fire]
        self.request_vx[fire] = self.robot.data.root_lin_vel_w[fire, 0]
        self.request_count += fire.int()

    def _apply_action(self):
        if self.sensor is not None:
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
        x, y = centers[..., 0], centers[..., 1]
        bottom = centers[..., 2]-extent[..., 2]
        z_force = self.contact_sensor.data.net_forces_w[:, self.wheel_sensor_ids, 2]
        body_force = self.contact_sensor.data.net_forces_w[:, self.body_sensor_ids].norm(dim=-1).amax(-1)
        alive = ~self.finished
        north = x + extent[..., 0] >= 0.
        clearance = bottom-self.rise[:, None]
        before_platform = north & (x <= .015) & self.up[:, None] & alive[:, None]
        # At centre crossing the wheel bottom must clear the deck. At first
        # overlap the circular nose can pass above the edge with a lower bottom.
        at_center_edge = (x.abs() < .008) & self.up[:, None] & alive[:, None]
        candidate = clearance.masked_fill(~at_center_edge, torch.inf).amin(-1)
        self.edge_clearance = torch.minimum(self.edge_clearance, candidate)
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
        self.airborne_s[new_air] = self._age(True)[new_air]-2.*self.physics_dt
        self.entered_air |= new_air
        stable = (alive & self.up & self.entered_air & (x >= .015).all(-1)
                  & (x < CONTRACT["platform_depth_m"]-.03).all(-1)
                  & (y.abs() < CONTRACT["platform_width_m"]/2-.035).all(-1)
                  & (clearance.abs() < .016).all(-1) & (z_force > 4.).all(-1)
                  & (data.projected_gravity_b[:, 2] < -.975) & (data.root_lin_vel_w[:, 2].abs() < .25))
        new_landing = stable & torch.isnan(self.landed_s)
        self.landed_s[new_landing] = self._age(True)[new_landing]
        self.landing_x[new_landing] = x.mean(-1)[new_landing]
        self.stable_time = torch.where(stable, self.stable_time+self.physics_dt, 0.)
        self.succeeded |= ((self.stable_time >= .25) & ~self.struck_body & ~self.struck_wheel
                           & (self.edge_clearance >= -.005) & torch.isfinite(self.edge_clearance))
        self.finished |= self.succeeded

    def _get_dones(self):
        terminate, timeout = super()._get_dones()
        if hasattr(self, "terminated"):
            self.terminated |= terminate & ~self.finished
            self.finished |= terminate | timeout
        return terminate, timeout
