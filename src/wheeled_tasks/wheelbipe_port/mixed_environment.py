"""Opt-in jump curriculum on the unchanged WheelBipe v2.0.2 plant."""
from __future__ import annotations

import torch
from isaaclab.utils.math import quat_apply, quat_apply_inverse

from .environment import WheelbipePortEnv
from .terrain_environment import TerrainEnvironmentMixin
from .mixed_curriculum import (DRIVE_OFF, FLAT, OVER, JumpObserver, PlatformObserver, TaskSchedule,
    reward_names, tasks_for)
from .training_profile import apply_phase, is_mixed_profile, phase_for_update


class WheelbipeMixedEnv(TerrainEnvironmentMixin, WheelbipePortEnv):
    def __init__(self, cfg, *args, **kwargs):
        self.task_schedule = self.jump_observer = self.platform_observer = None
        self._early_schedule = None
        self.terrain_objectives = self.ball_field = None
        self._mixed_observed_tick = -1
        self._mixed_interval_age = None
        self.motion_history = None
        self.oscillation = None
        self.body_ringing = None
        self.cornering = None
        self.basic_objectives = None
        self.low_stance_objectives = None
        spec = cfg.port_mixed_spec
        self.world_yaw = spec.get("world_yaw")
        if self.world_yaw is not None:
            from .config import configure_world_yaw
            configure_world_yaw(cfg, self.world_yaw)
        super().__init__(cfg, *args, **kwargs)
        # Terrain lanes are allocated while the scene is built; reuse that
        # exact schedule (same seeded generator) instead of drawing again.
        self.task_schedule = self._early_schedule or TaskSchedule(self.num_envs, self.device, self.cfg.seed, spec)
        body_masses = self.robot.root_physx_view.get_masses().to(self.device)
        mass = body_masses.sum(-1)
        if self.task_schedule.basic is None:
            self._mixed_mass_fractions = body_masses/mass[:, None]
            self.jump_observer = JumpObserver(self.task_schedule, self.physics_dt, mass)
        else:
            from .basic_motion import BasicMotionObjectives
            self.basic_objectives = BasicMotionObjectives(self.task_schedule, self.step_dt)
            self._gimbal_world_body_id = self.robot.cad_body_names.index("M_link1")
            self._gimbal_world_joint_id = self.robot.cad_joint_names.index("M_joint1")
            self._gimbal_world_heading = torch.zeros_like(mass)
            self._gimbal_anchor_ready = torch.zeros_like(mass, dtype=torch.bool)
            self.gimbal_world_yaw_error = torch.zeros_like(mass)
            self.gimbal_yaw_effort = torch.zeros_like(mass)
            if self.task_schedule.low_stance is not None:
                from .low_stance import LowStanceObjectives
                course = self.task_schedule.low_stance
                self.low_stance_objectives = LowStanceObjectives(course, self.cfg.decimation//self.feedback_substeps)
                lengths = course.reset_leg_lengths
                self._low_stance_reset_joints = self.reset_lookup.sample(lengths, torch.zeros_like(lengths))
        if self.task_schedule.has_platform:
            self.platform_observer = PlatformObserver(self.task_schedule, self.physics_dt, mass)
        # Platform requests and motion diagnostics share the CAD wheel signs.
        axes = {joint["name"]: joint["axis"] for joint in self.asset.spec["joints"]}
        self._wheel_forward_sign = torch.tensor([1. if axes[name][2] > 0 else -1.
            for name in ("L_joint3", "R_joint3")], device=self.device)
        wheel_sensor_ids = [self._find_contact_sensor_indices(name) for name in ("left_wheel_link", "right_wheel_link")]
        if any(len(ids) != 1 for ids in wheel_sensor_ids):
            raise ValueError("The motion plant requires two named wheel contact bodies")
        self._mixed_sensor_wheel_ids = [ids[0] for ids in wheel_sensor_ids]
        self._mixed_sensor_other_ids = [i for i in range(len(self.contact_sensor.body_names))
                                       if i not in self._mixed_sensor_wheel_ids]
        if "oscillation" in spec:
            from .oscillation import FLAT_TASKS, OscillationObjectives
            flat = torch.stack([self.task_schedule.mask(task) for task in FLAT_TASKS]).any(0)
            if self.low_stance_objectives is not None:
                flat |= self.task_schedule.low_stance.lanes
            self.oscillation = OscillationObjectives(spec["oscillation"], flat, self.feedback_dt, self.step_dt,
                self.control.wheel_prior["kd"], self.wheel_response.model["software_torque_cap_nm"])
        if "body_ringing" in spec:
            from .body_ringing import BodyRingingObjectives
            self.body_ringing = BodyRingingObjectives(spec["body_ringing"], self.num_envs, self.feedback_dt,
                                                      self.step_dt, self.device)
        wheel_names = ("L_link3", "R_link3")
        bodies = {body["name"]: body for body in self.asset.spec["bodies"]}
        collisions = [bodies[name]["collisions"][0] for name in wheel_names]
        if any(c["type"] != "cylinder" for c in collisions):
            raise ValueError("Wheel clearance must use the authenticated cylinder geometry")
        self._mixed_wheel_ids = [self.robot.cad_body_names.index(name) for name in wheel_names]
        self._mixed_wheel_offset = torch.tensor([[row[3] for row in c["origin"][:3]] for c in collisions], device=self.device)
        self._mixed_wheel_axis = torch.tensor([[row[2] for row in c["origin"][:3]] for c in collisions], device=self.device)
        self._mixed_wheel_radius = torch.tensor([c["radius"] for c in collisions], device=self.device)
        self._mixed_wheel_half_length = torch.tensor([c["length"]*.5 for c in collisions], device=self.device)
        if "cornering" in spec:
            from .cornering import ARC_TASKS, CorneringObjectives
            lanes = torch.stack([self.task_schedule.mask(task) for task in ARC_TASKS]).any(0)
            rotations, origins = self.collision_support.body_frames(self.robot.data.default_joint_pos[:1])
            wheel_centers = torch.stack([
                origins[name][0]+rotations[name][0]@offset
                for name,offset in zip(wheel_names, self._mixed_wheel_offset)])
            hips = {joint["name"]: joint["origin"][2][3] for joint in self.asset.spec["joints"]}
            hip_z = mass.new_tensor([hips["L_joint1"], hips["R_joint1"]])
            reach_min, reach_max = (torch.stack([lengths[i] for lengths in self.reset_lookup.lengths])-hip_z
                                    for i in (0, -1))
            self.cornering = CorneringObjectives(spec, lanes, mass, wheel_centers[:,1],
                self._mixed_wheel_radius, self._mixed_wheel_half_length, reach_min, reach_max, self.step_dt)

        if self.task_schedule.terrain is not None:
            from .terrain_objectives import TerrainObjectives
            self.task_schedule.terrain.force_full_ball_coverage = getattr(self.cfg,"port_benchmark_full_ball_coverage",False)
            max_leg_reach = None
            if "support_recovery" in spec["step_down"]:
                hips = {joint["name"]: joint["origin"][2][3] for joint in self.asset.spec["joints"]}
                reaches = torch.stack([lengths[-1] for lengths in self.reset_lookup.lengths])
                max_leg_reach = reaches-reaches.new_tensor([hips["L_joint1"], hips["R_joint1"]])
            self.terrain_objectives = TerrainObjectives(self.task_schedule, self.physics_dt, mass,
                                                       max_leg_reach=max_leg_reach)
            if self.ball_field is not None:
                self.ball_field.bind(self.sim, course_update=getattr(self.cfg, "port_start_completed_updates", 0))

    def _mixed_enabled(self):
        return self.task_schedule is not None and not hasattr(self, "eval_command")

    def _spawn_task_terrain(self):
        """Create each enabled task's geometry inside its own environment."""
        spec = getattr(self.cfg, "port_mixed_spec", None)
        if spec is None or not {"platform", "slope"}.intersection(tasks_for(spec)):
            return
        import isaaclab.sim as sim_utils
        schedule = TaskSchedule(self.scene.num_envs, self.device, self.cfg.seed, spec)
        self._early_schedule = schedule
        ground = self.cfg.terrain.physics_material
        material = sim_utils.RigidBodyMaterialCfg(static_friction=ground.static_friction,
            dynamic_friction=ground.dynamic_friction, restitution=0.,
            friction_combine_mode=ground.friction_combine_mode)
        if schedule.has_platform:
            self._spawn_platforms(schedule, material)
        self._spawn_v9_terrain(material)

    def _spawn_platforms(self, schedule, material):
        from pxr import Usd, UsdGeom
        import isaaclab.sim as sim_utils

        p = schedule.spec["platform"]
        origins = self.terrain.env_origins.detach().cpu()
        lanes = schedule.mask("platform").nonzero().flatten().tolist()
        for i in lanes:
            env_path = self.scene.env_prim_paths[i]
            # Robots reset at the terrain origin; express the box relative to
            # the env prim so both agree even if the two grids differ.
            world = UsdGeom.Xformable(self.sim.stage.GetPrimAtPath(env_path)).ComputeLocalToWorldTransform(
                Usd.TimeCode.Default()).ExtractTranslation()
            rise = float(schedule.rise[i])
            local = (float(origins[i, 0])-world[0]+p["near_edge_x_m"]+.5*p["length_m"],
                     float(origins[i, 1])-world[1], float(origins[i, 2])-world[2]+.5*rise)
            cfg = sim_utils.CuboidCfg(size=(p["length_m"], p["width_m"], rise),
                collision_props=sim_utils.CollisionPropertiesCfg(), physics_material=material)
            cfg.func(env_path+"/Platform", cfg, translation=local)
        self.platform_lane_ids = lanes

    def _wheel_geometry(self):
        """Env-local wheel-centre XY and wheel-bottom height above the floor, (N, 2)."""
        q = self.robot.data.body_quat_w[:, self._mixed_wheel_ids]
        center = self.robot.data.body_pos_w[:, self._mixed_wheel_ids]+quat_apply(q,
            self._mixed_wheel_offset.expand(self.num_envs, -1, -1))
        axis = quat_apply(q, self._mixed_wheel_axis.expand(self.num_envs, -1, -1))
        extent_z = (self._mixed_wheel_radius*(1-axis[:, :, 2].square()).clamp_min(0.).sqrt()
                    +self._mixed_wheel_half_length*axis[:, :, 2].abs())
        origin = self.terrain.env_origins
        return center[..., :2]-origin[:, None, :2], center[:, :, 2]-extent_z-origin[:, 2, None]

    def _get_height_reward_reference_height(self, relative_obs_height, wheel_height_w):
        value = super()._get_height_reward_reference_height(relative_obs_height, wheel_height_w)
        if self._mixed_enabled() and (self.platform_observer is not None or self.terrain_objectives is not None):
            # Reward-only: height above the surface under the wheels.
            xy, _ = self._wheel_geometry()
            value = value-self.task_schedule.support_height(xy).mean(-1)
        return value

    def _get_height_reward_target_height(self):
        value = super()._get_height_reward_target_height()
        if self.cornering is not None:
            value = torch.where(self.cornering.active, self.cornering.height, value)
        return value

    def _tuck_compensation_eligible(self):
        if self.jump_observer is None or not self._mixed_enabled():
            return super()._tuck_compensation_eligible()
        # The control clock at this point follows the pre-action observer.
        # It depends only on the request and time, never actual flight/contact.
        age = self.episode_length_buf.float()*self.step_dt
        age = age+((self.port_physics_calls-1) % self.cfg.decimation)*self.physics_dt
        return self.task_schedule.reference(age)["flight"]

    def _leg_target_overtravel_mask(self, *, physics=False):
        if self.cfg.port_leg_target_overtravel_scope == "all" or not self._mixed_enabled():
            return super()._leg_target_overtravel_mask(physics=physics)
        age = self.episode_length_buf.float()*self.step_dt
        if physics:
            age = age+((self.port_physics_calls-1) % self.cfg.decimation)*self.physics_dt
        ref = self.task_schedule.reference(age)
        return ref["requested"] & ref["active"]

    def learning_curriculum_state(self):
        state = dict(profile_sha256=self.cfg.port_profile_sha256,
            role=self.task_schedule.role.clone(), generator=self.task_schedule.generator.get_state())
        if self.task_schedule.terrain is not None:
            state["terrain_episode_count"] = self.task_schedule.terrain.episode_count.clone()
        return state

    def restore_learning_curriculum_state(self, state):
        if (state["profile_sha256"] != self.cfg.port_profile_sha256
                or not torch.equal(state["role"].to(self.device), self.task_schedule.role)):
            raise ValueError("Mixed curriculum contract or lane allocation differs")
        self.task_schedule.generator.set_state(state["generator"].cpu())
        if self.task_schedule.terrain is not None:
            self.task_schedule.terrain.episode_count.copy_(state["terrain_episode_count"].to(self.device))

    def _mixed_age(self, physics=False):
        age = self.episode_length_buf.float()*self.step_dt
        if physics:
            age = age+(self.port_physics_calls % self.cfg.decimation)*self.physics_dt
        return age

    def _update_training_profile(self):
        if not is_mixed_profile(getattr(self.cfg, "port_training_profile", "")):
            return super()._update_training_profile()
        if not getattr(self, "_port_ready", False) or hasattr(self, "eval_command"):
            return
        update = max(getattr(self.cfg, "port_start_completed_updates", 0), self._get_training_iteration())
        self._mixed_update = update
        motion_update = update+getattr(self.cfg, "port_motion_update_offset", 0)
        phase = phase_for_update(motion_update, self.cfg.port_mixed_spec)
        if phase["start_update"] != self.port_training_phase:
            apply_phase(self.cfg, motion_update, self.cfg.port_mixed_spec)
            self.port_training_phase = phase["start_update"]

    def _mixed_commands(self):
        if not self._mixed_enabled():
            return
        motion_update = getattr(self, "_mixed_update", 0)+getattr(self.cfg, "port_motion_update_offset", 0)
        phase = dict(phase_for_update(motion_update, self.cfg.port_mixed_spec))
        phase["completed_update"] = motion_update
        command, height = self.task_schedule.update_commands(self._mixed_age(), phase)
        if self.jump_observer is not None and self.cfg.port_mixed_spec["jump"].get("reward_version", 1) >= 2:
            ref = self.task_schedule.reference(self._mixed_age())
            height = torch.where(ref["requested"], ref["height"], height)
        self.command.copy_(command)
        self.height_cmd.copy_(height)
        # Disable inherited random standing/heading/special-mode postprocessing
        # only in this opt-in adapter; the foundation implementation is intact.
        self.command_generator.vel_command_b.copy_(command)
        self.command_generator.is_standing_env.zero_()
        self.command_generator.is_heading_env.zero_()
        self.command_generator.special_mode_id.fill_(-1)

    def _on_command_updated(self):
        super()._on_command_updated()
        self._mixed_commands()

    def _get_ctrl_mode_obs_raw(self):
        raw = super()._get_ctrl_mode_obs_raw()
        if self.jump_observer is not None and self._mixed_enabled():
            raw = self.task_schedule.context(raw, self._mixed_age())
        return raw

    def _custom_reset_random(self, env_ids):
        super()._custom_reset_random(env_ids)
        if not self._mixed_enabled():
            return
        schedule = self.task_schedule
        schedule.reset(env_ids, getattr(self, "_mixed_update", 0))
        if self.low_stance_objectives is not None:
            self._reset_low_stance(env_ids)
        if self.jump_observer is None:
            return
        self.jump_observer.reset(env_ids)
        selected = (schedule.mask("jump") | schedule.mask("airborne"))[env_ids]
        ids = env_ids[selected]
        if len(ids):
            # Only reset writes physical state. During dynamics the actor PD
            # and explicit v4 motor feedforward are the sole active leg effort;
            # no root velocity, pose or contact-dependent control is injected.
            q = self.robot.data.default_joint_pos[ids].clone()
            root = self.robot.data.default_root_state[ids].clone()
            root[:, :3] += self.terrain.env_origins[ids]
            minimum = self.collision_support.minimum_z(q, root[:, 3:7])
            root[:, 2] = self.terrain.env_origins[ids, 2]-minimum+.002
            root[:, 2] += schedule.drop[ids]*schedule.mask("airborne")[ids]
            root[:, 7:] = 0.
            self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), None, ids)
            self.robot.write_root_state_to_sim(root, ids)
            self.predefined_reset_ground_zero_torque_until_time[ids] = 0.
        if self.platform_observer is not None:
            self.platform_observer.reset(env_ids)
            ids = env_ids[schedule.mask("platform")[env_ids]]
            if len(ids):
                # Heading +x toward the box. Over: in front at the sampled run-up;
                # drive-off: on top; locked lanes: far away on flat ground.
                q = self.robot.data.default_joint_pos[ids].clone()
                root = self.robot.data.default_root_state[ids].clone()
                root[:, :3] += self.terrain.env_origins[ids]
                root[:, 0] += schedule.start_x[ids]
                minimum = self.collision_support.minimum_z(q, root[:, 3:7])
                lift = torch.where(schedule.mode[ids] == DRIVE_OFF, schedule.rise[ids], 0.)
                root[:, 2] = self.terrain.env_origins[ids, 2]-minimum+.002+lift
                root[:, 7:] = 0.
                self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), None, ids)
                self.robot.write_root_state_to_sim(root, ids)
                self.predefined_reset_ground_zero_torque_until_time[ids] = 0.

        if self.terrain_objectives is not None:
            self._reset_v9_terrain(env_ids)

    def _reset_low_stance(self, env_ids):
        course = self.task_schedule.low_stance
        ids = env_ids[course.lanes[env_ids]]
        if not len(ids):
            return
        row = course.reset_pose[ids]
        q = self._low_stance_reset_joints[row]
        root = self.robot.data.root_state_w[ids].clone()
        heading = self.robot.data.heading_w[ids]*.5
        root[:, 3:7] = 0.
        root[:, 3], root[:, 6] = heading.cos(), heading.sin()
        root[:, 2] = self.terrain.env_origins[ids, 2]+course.reset_heights[row]
        root[:, 7:] = 0.
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), None, ids)
        self.robot.write_root_state_to_sim(root, ids)

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        self._mixed_commands()
        if self.motion_history is not None:
            self.motion_history.reset(env_ids)
        if self.oscillation is not None:
            self.oscillation.reset(env_ids)
        if self.body_ringing is not None:
            self.body_ringing.reset(env_ids)
        if self.cornering is not None:
            self.cornering.reset(env_ids)
        if self.basic_objectives is not None:
            self.basic_objectives.reset(env_ids)
            self._gimbal_anchor_ready[env_ids] = False

    def _get_observations(self):
        observations = super()._get_observations()
        cfg = getattr(self.cfg, "port_motion", None)
        if cfg is not None:
            from .motion import PolicyHistory
            if self.motion_history is None:
                self.motion_history = PolicyHistory(self.num_envs,cfg["history_frames"],cfg["frame_dim"],self.device)
            observations["policy"] = self.motion_history.update(observations["policy"],self.common_step_counter)
        return observations

    def _motion_state(self):
        data = self.robot.data
        heading = quat_apply(data.root_quat_w,data.root_pos_w.new_tensor([1.,0.,0.]).expand(self.num_envs,-1))[:,:2]
        heading = heading/heading.norm(dim=-1,keepdim=True).clamp_min(1.e-6)
        speed = (data.root_lin_vel_w[:,:2]*heading).sum(-1)
        age = self._mixed_age() if self._mixed_interval_age is None else self._mixed_interval_age
        eligible = age >= self.cfg.port_motion["reset_grace_s"]
        if self.jump_observer is not None and self._mixed_enabled():
            eligible &= ~self.task_schedule.reference(age)["active"]
            if self.terrain_objectives is not None:
                eligible &= ~self.terrain_objectives.step_down.interval_window
        return speed,eligible

    def sample_action_smoothness(self, gate):
        data = self.robot.data
        force_z = self.contact_sensor.data.net_forces_w[:, self._mixed_sensor_wheel_ids, 2]
        selected = gate.sample(self.command, self.height_cmd, data.root_lin_vel_b[:, :2],
            data.root_lin_vel_w[:, 2], data.root_ang_vel_b[:, 2], data.projected_gravity_b[:, 2], force_z)
        course = self.task_schedule.low_stance
        if course is not None:
            height = data.root_pos_w[:, 2]-self.terrain.env_origins[:, 2]
            selected &= (~course.lanes | course.tracked_height(height, self.height_cmd))[:, None]
        return selected

    def _pre_physics_step(self, actions):
        if self.low_stance_objectives is not None:
            self.low_stance_objectives.begin_interval()
        if self.oscillation is not None:
            self.oscillation.begin_interval(self.command, self.height_cmd)
        if self.body_ringing is not None:
            self.body_ringing.begin_interval(self.command, self.height_cmd)
            if self.jump_observer is not None:
                self._ringing_jump_active = self.task_schedule.reference(self._mixed_age())["active"]
        if self._mixed_enabled():
            if self.jump_observer is not None:
                self.jump_observer.begin_interval()
            if self.platform_observer is not None:
                self.platform_observer.begin_interval()
                # Deployable signed wheel odometry fires the explicit request.
                wheels = [self.motor_ids[i] for i in (2, 5)]
                speed = (self.robot.data.joint_vel[:, wheels]*self._wheel_forward_sign).mean(-1)
                self.task_schedule.advance_platform_requests(self._mixed_age(),
                    speed*self.cfg.port_mixed_spec["jump"]["wheel_radius_m"]*self.step_dt)
            self._mixed_interval_age = self._mixed_age().clone()
            if self.cornering is not None:
                self.cornering.begin_interval(self.command, self.height_cmd, self._mixed_interval_age)
        super()._pre_physics_step(actions)
        if self.terrain_objectives is not None and self._mixed_enabled():
            xy = self.robot.data.root_pos_w[:,:2]-self.terrain.env_origins[:,:2]
            self.terrain_objectives.begin_interval(self._mixed_age(),xy,self.command,self.jump_observer,self.step_dt)

    def _observe_jump(self):
        if (self.jump_observer is None or not self._mixed_enabled()
                or self._mixed_observed_tick == self.port_physics_calls):
            return
        self._mixed_observed_tick = self.port_physics_calls
        forces = self.contact_sensor.data.net_forces_w.norm(dim=-1)
        wheel_force = forces[:, self._mixed_sensor_wheel_ids]
        other_force = forces[:, self._mixed_sensor_other_ids].amax(-1)
        q = self.robot.data.body_quat_w[:, self._mixed_wheel_ids]
        center = self.robot.data.body_pos_w[:, self._mixed_wheel_ids]+quat_apply(q,
            self._mixed_wheel_offset.expand(self.num_envs, -1, -1))
        axis = quat_apply(q, self._mixed_wheel_axis.expand(self.num_envs, -1, -1))
        extent_z = (self._mixed_wheel_radius*(1-axis[:, :, 2].square()).clamp_min(0.).sqrt()
                    +self._mixed_wheel_half_length*axis[:, :, 2].abs())
        bottom = center[:, :, 2]-extent_z-self.terrain.env_origins[:, 2, None]
        world_height = self.robot.data.root_pos_w[:, 2]-self.terrain.env_origins[:, 2]
        clearance, height = bottom, world_height
        # Keep the tuck observer on the same body-relative wheel-to-chassis
        # length proxy used by the air reward.  This is diagnostic/reward state
        # only; it never enters the actor observation or advances the request
        # clock.
        relative = self.robot.data.body_pos_w[:, self._mixed_wheel_ids]-self.robot.data.root_pos_w[:, None, :]
        root_quat = self.robot.data.root_quat_w
        wheel_body = quat_apply_inverse(root_quat[:, None, :].expand(-1, 2, -1), relative)
        leg_lengths = wheel_body[:, :, (0, 2)].norm(dim=-1)
        kwargs = {}
        speed_error = (self.robot.data.root_lin_vel_b[:, :2]-self.command[:, :2]).norm(dim=-1)
        if self.cfg.port_mixed_spec["jump"].get("reward_version", 1) >= 2:
            kwargs["horizontal_speed_error"] = speed_error
        if self.platform_observer is not None or self.terrain_objectives is not None:
            xy = center[..., :2]-self.terrain.env_origins[:, None, :2]
            support = self.task_schedule.support_height(xy)
            clearance = bottom-support
            height = world_height-support.mean(-1)
        if self.platform_observer is not None:
            j = self.cfg.port_mixed_spec["jump"]
            kwargs["on_top"] = ((support > 0.).all(-1) & (clearance < j["landing_clearance_m"]).all(-1)
                                & (wheel_force > j["force_threshold_n"]).all(-1))
        if self.jump_observer.sequence is not None:
            from .jump_objectives import JumpPhysics
            data = self.robot.data
            weights = self._mixed_mass_fractions
            com_height,com_vz = self._com_state()
            lower, upper = self.collision_support.bounds["base_link"]
            vertical = -data.projected_gravity_b
            chassis_bottom = ((vertical*(upper+lower)/2).sum(-1)
                -(vertical.abs()*(upper-lower)/2).sum(-1)
                +data.root_pos_w[:, 2]-self.terrain.env_origins[:, 2])
            # This conservative chassis AABB diagnostic is not a collision or
            # success oracle. Wheel clearance uses the actual cylinders above.
            legs = (0, 1, 3, 4)
            leg_ids = [self.motor_ids[i] for i in legs]
            leg_velocity = data.joint_vel[:, leg_ids]
            if self.leg_transmission is not None:
                _, leg_velocity = self.leg_transmission.feedback(data.joint_pos[:, leg_ids], leg_velocity)
            kwargs["physics"] = JumpPhysics(com_height, com_vz,
                self.contact_sensor.data.net_forces_w[:, self._mixed_sensor_wheel_ids, 2],
                self.motor_effort[:, legs], leg_velocity, chassis_bottom)
        self.jump_observer.observe(self._mixed_age(physics=True), height,
            self.robot.data.root_lin_vel_w, self.robot.data.projected_gravity_b,
            clearance, wheel_force, other_force, leg_lengths=leg_lengths, **kwargs)
        if self.platform_observer is not None:
            force_x = self.contact_sensor.data.net_forces_w[:, self._mixed_sensor_wheel_ids, 0]
            self.platform_observer.observe(self._mixed_age(physics=True), xy, bottom, support,
                wheel_force, force_x, height, self.robot.data.root_lin_vel_w,
                self.robot.data.projected_gravity_b, speed_error, other_force)

        if self.terrain_objectives is not None:
            force_z = self.contact_sensor.data.net_forces_w[:,self._mixed_sensor_wheel_ids,2]
            uses_support_reward = self.terrain_objectives.step_down.support_cfg is not None
            self._observe_v9_terrain(self._mixed_age(physics=True), xy, bottom, support, force_z,
                world_height if uses_support_reward else height, other_force, leg_reach=-wheel_body[..., 2])
            if self.cornering is not None and self.port_physics_calls % self.cfg.decimation == 0:
                center_body = quat_apply_inverse(root_quat[:, None, :].expand(-1, 2, -1),
                    center-self.robot.data.root_pos_w[:, None, :])
                data = self.robot.data
                self.cornering.observe_pose(data.projected_gravity_b, -center_body[..., 2],
                    self.command, self.height_cmd, self.terrain_objectives.speed, data.root_ang_vel_w[:, 2])

    def _apply_action(self):
        self._observe_jump()
        super()._apply_action()
        if (self.port_physics_calls-1) % self.feedback_substeps == 0:
            if self.basic_objectives is not None:
                self._apply_world_yaw()
            if self.body_ringing is not None:
                self._observe_body_ringing()

    def _apply_world_yaw(self):
        from .basic_motion import yaw_from_quat, yaw_servo
        data = self.robot.data
        index = self._gimbal_world_body_id
        heading = yaw_from_quat(data.body_quat_w[:, index])
        self._gimbal_world_heading.copy_(torch.where(self._gimbal_anchor_ready, self._gimbal_world_heading, heading))
        self._gimbal_anchor_ready.fill_(True)
        error, effort = yaw_servo(heading, self._gimbal_world_heading, data.body_ang_vel_w[:, index, 2], self.world_yaw)
        self.gimbal_world_yaw_error.copy_(error)
        self.gimbal_yaw_effort.copy_(effort)
        self.robot.set_joint_effort_target(effort[:, None], joint_ids=[self._gimbal_world_joint_id])

    def _observe_body_ringing(self):
        jump = self.jump_observer
        ready = self._ringing_motor_enabled
        if jump is not None:
            ready = ready & (~self._ringing_jump_active | (jump.landed & ~jump.landing_buffer_active))
        if self.terrain_objectives is not None:
            step = self.terrain_objectives.step_down
            hold_s = step.support_cfg["dual_support_hold_s"] if step.support_cfg is not None else 0.
            transfer = step.edge_left & (~step.landed | (self._mixed_age(physics=True) < step.land_time+hold_s))
            ready = ready & ~transfer
        data = self.robot.data
        gravity = data.projected_gravity_b
        roll = torch.atan2(gravity[:, 1], -gravity[:, 2])
        if self.cornering is not None:
            roll = roll-self.cornering.lean
        torque = (self.applied_physical_effort[:, 2::3]*self._wheel_forward_sign).mean(-1)
        signal = torch.stack((data.root_ang_vel_b[:, 1], roll, torque), dim=-1)
        force_z = self.contact_sensor.data.net_forces_w[:, self._mixed_sensor_wheel_ids, 2]
        self.body_ringing.observe(signal, force_z, ready)

    def _observe_motor_request(self, velocity, wheel_target, enabled):
        if self.body_ringing is not None:
            self._ringing_motor_enabled = enabled
        if self.cornering is None and self.oscillation is None and self.low_stance_objectives is None:
            return
        force_z = self.contact_sensor.data.net_forces_w[:, self._mixed_sensor_wheel_ids, 2]
        if self.oscillation is not None:
            self.oscillation.observe(velocity[:, (0,1,3,4)], wheel_target,
                self.control.requested_motor_effort[:, 2::3], force_z, enabled)
        if self.cornering is not None:
            self.cornering.observe_support(force_z, enabled)
        if self.low_stance_objectives is not None:
            self.low_stance_objectives.observe_support(force_z, enabled)

    def _get_dones(self):
        self._observe_jump()
        terminate, timeout = super()._get_dones()
        if self.basic_objectives is not None:
            if self.cornering is not None and self._mixed_enabled():
                self._observe_flat_corner()
            return terminate, timeout
        if self._mixed_enabled():
            schedule = self.task_schedule
            jump = schedule.mask("jump") | schedule.mask("airborne")
            timeout |= jump & (self._mixed_age() >= self.cfg.port_mixed_spec["jump"]["episode_seconds"])
            if schedule.has_platform:
                timeout |= schedule.mask("platform") & (
                    self._mixed_age() >= self.cfg.port_mixed_spec["platform"]["episode_seconds"])
            if self.terrain_objectives is not None:
                for task in schedule.terrain.ids:
                    timeout |= schedule.mask(task) & (self._mixed_age() >= self.cfg.port_mixed_spec[task]["episode_seconds"])
                self.terrain_objectives.finish(timeout,terminate,self.jump_observer)
            evaluation = self.cfg.port_mixed_spec.get("evaluation")
            if evaluation:
                timeout |= schedule.mask(evaluation["target"]) & (self._mixed_age() >= evaluation["duration_s"])
            bad_success = self.jump_observer.success_event & terminate
            self.jump_observer.success_event[bad_success] = False
            self.jump_observer.succeeded[bad_success] = False
            if self.jump_observer.sequence is not None:
                self.jump_observer.sequence.record_outcomes(self.jump_observer, terminate | timeout, terminate)
        return terminate, timeout

    def _observe_flat_corner(self):
        data = self.robot.data
        orientation = data.body_quat_w[:, self._mixed_wheel_ids]
        centers = data.body_pos_w[:, self._mixed_wheel_ids]+quat_apply(
            orientation, self._mixed_wheel_offset.expand(self.num_envs, -1, -1))
        wheel_body = quat_apply_inverse(data.root_quat_w[:, None].expand(-1, 2, -1),
            centers-data.root_pos_w[:, None])
        self.cornering.observe_pose(data.projected_gravity_b, -wheel_body[..., 2], self.command, self.height_cmd,
            data.root_lin_vel_b[:, 0], data.root_ang_vel_w[:, 2])

    def _postprocess_reward_terms(self, terms):
        terms = super()._postprocess_reward_terms(terms)
        ring_terms = {}
        if self.oscillation is not None:
            ring_terms.update(self.oscillation.reward_terms())
        if self.body_ringing is not None:
            ring_terms.update(self.body_ringing.reward_terms())
        if self.basic_objectives is not None:
            extra = None
            if self.low_stance_objectives is not None:
                height = self.robot.data.root_pos_w[:, 2]-self.terrain.env_origins[:, 2]
                extra = self.task_schedule.low_stance.tracked_height(height, self.height_cmd)
            scope = self.basic_objectives.ringing_reward_scope(self.command, self.body_ringing, extra)
            ring_terms = {name: torch.where(scope, value, 0.) for name, value in ring_terms.items()}
        terms.update(ring_terms)
        if getattr(self.cfg,"port_motion",None) is not None:
            from .motion import replace_motion_terms
            speed,eligible = self._motion_state()
            terms = replace_motion_terms(terms,self.command[:,0],speed,eligible,self.cfg.port_motion)
        if not self._mixed_enabled() or self._mixed_interval_age is None:
            return terms
        age = self._mixed_interval_age
        if self.basic_objectives is not None:
            data = self.robot.data
            ready = self.finish_init & (age >= self.cfg.port_mixed_spec["level"]["reset_grace_s"])
            terms = self.basic_objectives.reward_terms(terms, self.command, data, ready)
            if self.basic_objectives.low_stance_bonus is not None:
                measured_height = data.root_pos_w[:, 2] - self.terrain.env_origins[:, 2]
                self.basic_objectives.add_low_stance_reward(terms, ready, self.height_cmd,
                    self._get_height_reward_target_height(), measured_height, self._mixed_update)
            if self.low_stance_objectives is not None:
                self.low_stance_objectives.reward_terms(terms, ready, height, self.height_cmd)
            self._add_cornering_rewards(terms)
            return terms
        ref = self.task_schedule.reference(age)
        for name in self.cfg.port_mixed_spec["reward_policy"]["suppressed_during_jump_request"]:
            if name in terms:
                terms[name] = terms[name]*(~ref["active"])
        for name, scale in self.cfg.port_mixed_spec["reward_policy"].get("jump_request_cost_scales", {}).items():
            if name in terms:
                terms[name] = terms[name]*torch.where(ref["active"], scale, 1.)
        sequence = self.jump_observer.sequence
        if sequence is not None and "joint_torque" in terms:
            terms["joint_torque"] = terms["joint_torque"]*torch.where(sequence.push,
                sequence.spec["push_torque_cost_fraction"], 1.)
        relative = self.robot.data.body_pos_w[:, self._wheel_link_idx]-self.robot.data.root_pos_w[:, None, :]
        inverse = self.robot.data.root_quat_w.clone()
        wheel_body = quat_apply_inverse(inverse[:, None, :].expand(-1, 2, -1), relative)
        height = self.robot.data.root_pos_w[:, 2]-self.terrain.env_origins[:, 2]
        if self.platform_observer is not None or self.terrain_objectives is not None:
            xy, bottom = self._wheel_geometry()
            height = height-self.task_schedule.support_height(xy).mean(-1)
        terms.update(self.jump_observer.reward_terms(age, height,
            self.robot.data.root_lin_vel_w[:, 2], wheel_body, self.step_dt))
        if self.platform_observer is not None:
            terms.update(self.platform_observer.reward_terms(age, xy, bottom, self.step_dt))
        if self.terrain_objectives is not None:
            win = self.terrain_objectives.step_down.interval_window
            for name in self.cfg.port_mixed_spec["step_down"]["suppressed_during_window"]:
                if name in terms:
                    terms[name] = terms[name]*(~win)
            terms.update(self.terrain_objectives.reward_terms(age,self.step_dt))
        self._add_cornering_rewards(terms)
        return terms

    def _add_cornering_rewards(self, terms):
        if self.cornering is not None:
            from .cornering import replace_level_terms
            replace_level_terms(terms, self.cornering, self.robot.data.projected_gravity_b,
                self.command, self.cfg, self.cfg.port_mixed_spec["level"])
            terms.update(self.cornering.reward_terms(self.cfg.decimation//self.feedback_substeps))

    def _get_rewards(self):
        rewards = super()._get_rewards()
        if self.oscillation is not None:
            self.oscillation.record(~self._numerical_safety_reset_buf, self.task_schedule.mask("stand"))
        if self.body_ringing is not None:
            self.body_ringing.record(~self._numerical_safety_reset_buf)
        if self.cornering is not None:
            self.cornering.record(~self._numerical_safety_reset_buf)
        if getattr(self.cfg,"port_motion",None) is not None:
            from .motion import motion_statistics
            speed,eligible = self._motion_state()
            eligible &= ~self._numerical_safety_reset_buf
            sign = self._wheel_forward_sign
            wheels = [self.motor_ids[i] for i in (2,5)]
            settings = self.task_schedule.basic or self.cfg.port_mixed_spec["jump"]
            scale = settings["wheel_radius_m"]
            target = (self.wheel_actions[:,self.wheel_target_order]*sign).mean(-1)*scale
            measured = (self.robot.data.joint_vel[:,wheels]*sign).mean(-1)*scale
            self.extras.setdefault("log",{}).update(motion_statistics(self.command[:,0],speed,
                self.height_cmd,eligible,target,measured))
        if self._mixed_enabled():
            logs = self.extras.setdefault("log", {})
            if self.task_schedule.task_counts is not None:
                from .diagnostics import grouped_sum
                schedule = self.task_schedule
                counts = schedule.task_counts
                rows = grouped_sum(schedule.role,torch.stack((rewards,rewards.square(),
                    (~self._numerical_safety_reset_buf).float()),-1),len(schedule.tasks))
                means = rows/counts[:,None]
                rms = means[:,1].sqrt()
                for i,name in enumerate(schedule.tasks):
                    logs["Mixed/"+name+"/allocated_envs"] = counts[i]
                    logs["Mixed/"+name+"/finite_physics_samples_per_step"] = rows[i,2]
                    logs["Mixed/"+name+"/paid_reward_mean_per_step"] = means[i,0]
                    logs["Mixed/"+name+"/paid_reward_rms_per_step"] = rms[i]
            else:
                for name in self.task_schedule.tasks:
                    mask = self.task_schedule.mask(name)
                    valid = mask & ~self._numerical_safety_reset_buf
                    logs["Mixed/"+name+"/allocated_envs"] = mask.sum().float()
                    logs["Mixed/"+name+"/finite_physics_samples_per_step"] = valid.sum().float()
                    logs["Mixed/"+name+"/paid_reward_mean_per_step"] = rewards[mask].mean()
                    logs["Mixed/"+name+"/paid_reward_rms_per_step"] = rewards[mask].square().mean().sqrt()
            for name in reward_names(self.cfg.port_mixed_spec):
                logs["Mixed/reward/"+name+"_mean_per_step"] = self._last_reward_terms[name].mean()
            if self.basic_objectives is not None:
                valid = ~self._numerical_safety_reset_buf & self.finish_init
                data = self.robot.data
                logs.update(self.basic_objectives.statistics(data, self.command, self.height_cmd,
                    self.terrain.env_origins[:, 2], valid, self.gimbal_world_yaw_error,
                    data.body_ang_vel_w[:, self._gimbal_world_body_id, 2],
                    data.joint_vel[:, self._gimbal_world_joint_id]))
                if self.low_stance_objectives is not None:
                    ready = valid & (self._mixed_interval_age >= self.cfg.port_mixed_spec["level"]["reset_grace_s"])
                    height = data.root_pos_w[:, 2]-self.terrain.env_origins[:, 2]
                    gravity = data.projected_gravity_b
                    roll = torch.rad2deg(torch.atan2(gravity[:, 1], -gravity[:, 2]))
                    self.low_stance_objectives.record(ready, height, self.height_cmd, speed, self.command[:, 0],
                        roll, self.basic_objectives.drift)
                return rewards
            for name in ("air_alignment", "air_tuck", "air_extension"):
                logs["Mixed/reward/jump_"+name+"_mean_per_step"] = getattr(
                    self.jump_observer, "last_"+name).mean()
            for name in ("landing_buffer_height", "landing_buffer_velocity"):
                logs["Mixed/reward/jump_"+name+"_mean_per_step"] = getattr(
                    self.jump_observer, "last_"+name).mean()
            for name in ("liftoff_event", "landing_event", "success_event", "timeout_event"):
                logs["Mixed/jump/"+name+"_count_per_step"] = getattr(self.jump_observer, name).sum().float()
                for task in ("jump", "airborne"):
                    logs["Mixed/physical/"+task+"/"+name+"_count_per_step"] = (
                        getattr(self.jump_observer, name) & self.task_schedule.mask(task)).sum().float()
            logs["Mixed/jump/request_active_envs"] = self.task_schedule.reference(self._mixed_age())["active"].sum().float()
            logs["Mixed/jump/force_peak_bodyweights"] = (self.jump_observer.force_peak/self.jump_observer.weight).max()
            logs["Mixed/jump/tuck_seen_count_per_step"] = self.jump_observer.tuck_seen.sum().float()
            logs["Mixed/jump/max_bilateral_tuck_delta_mean_m"] = self.jump_observer.max_bilateral_tuck_delta.mean()
            logs["Mixed/jump/landing_buffer_active_envs"] = self.jump_observer.landing_buffer_active.sum().float()
            logs["Mixed/jump/landing_buffer_used_envs"] = self.jump_observer.landing_buffer_used.sum().float()
            logs["Mixed/jump/apex_seen_envs"] = self.jump_observer.apex_seen.sum().float()
            logs["Mixed/jump/extension_phase_envs"] = self.jump_observer.extension_started.sum().float()
            jump = self.task_schedule.mask("jump")
            ref = self.task_schedule.reference(self._mixed_age())
            logs["Mixed/active_jump/requested_envs"] = ref["requested"].sum().float()
            logs["Mixed/active_jump/push_envs"] = ref["push"].sum().float()
            logs["Mixed/active_jump/height_command_mean_m"] = self.height_cmd[jump].mean()
            logs["Mixed/active_jump/root_height_mean_m"] = (
                self.robot.data.root_pos_w[jump, 2]-self.terrain.env_origins[jump, 2]).mean()
            logs["Mixed/active_jump/upward_velocity_mean_m_s"] = self.robot.data.root_lin_vel_w[jump, 2].mean()
            logs["Mixed/active_jump/leg_motor_abs_mean_Nm"] = self.motor_effort[jump][:, (0,1,3,4)].abs().mean()
            bad_gap = self.constraint_gaps().amax(-1) > .003
            logs["Port/constraint_gap_over_3mm_env_fraction"] = bad_gap.float().mean()
            if self.terrain_objectives is not None:
                fractions = grouped_sum(self.task_schedule.role,bad_gap.float(),len(self.task_schedule.tasks))[:,0]/self.task_schedule.task_counts
                for i,task in enumerate(self.task_schedule.tasks):
                    logs["Mixed/"+task+"/constraint_gap_over_3mm_env_fraction"] = fractions[i]
            else:
                for task in self.task_schedule.tasks:
                    logs["Mixed/"+task+"/constraint_gap_over_3mm_env_fraction"] = (
                        bad_gap[self.task_schedule.mask(task)].float().mean())
            self._log_arcs_and_platforms(logs)
            if self.terrain_objectives is not None:
                self._log_v9_terrain(logs)
            if self.jump_observer.sequence is not None:
                sequence = self.jump_observer.sequence
                # PPO writes these snapshots at its update boundary. Sending
                # cumulative integer counts through ep_infos would average
                # them over rollout steps and recreate fractional "totals".
                if not getattr(self, "port_sequence_metrics_in_runner", False):
                    logs.update(sequence.metrics())
                # Explicitly distinguish paid contributions from legacy raw
                # shape logs; all of these include weights and policy_dt.
                for name in ("jump_push_velocity", "jump_release_energy", "jump_clearance", "jump_impact"):
                    for task in sequence.totals:
                        mask = self.task_schedule.mask(task)
                        logs["JumpSequence/"+task+"/paid_"+name+"_mean_per_step"] = self._last_reward_terms[name][mask].mean()
                for stage in ("tuck", "extension"):
                    j = self.cfg.port_mixed_spec["jump"]
                    paid = getattr(self.jump_observer, "last_air_"+stage)*j["dense_scale"]*2*j["air_"+stage+"_scale"]*self.step_dt
                    for task in sequence.totals:
                        logs["JumpSequence/"+task+"/paid_air_"+stage+"_mean_per_step"] = paid[self.task_schedule.mask(task)].mean()
        return rewards

    def _log_arcs_and_platforms(self, logs):
        s = self.task_schedule
        if self.cfg.port_mixed_spec.get("arc_commands"):
            arc = ((s.mask("forward") | s.mask("reverse") | s.mask("dash"))
                   & (self.command[:, 0].abs() > .2) & (self.command[:, 2].abs() > .1))
            logs["Mixed/arc/envs"] = arc.sum().float()
            if arc.any():
                velocity = self.robot.data.root_lin_vel_b
                logs["Mixed/arc/yaw_error_abs_mean_rad_s"] = (
                    self.robot.data.root_ang_vel_b[arc, 2]-self.command[arc, 2]).abs().mean()
                logs["Mixed/arc/vx_error_abs_mean_m_s"] = (velocity[arc, 0]-self.command[arc, 0]).abs().mean()
        o = self.platform_observer
        if o is None:
            return
        lane = s.mask("platform")
        over = lane & (s.mode == OVER)
        logs["Mixed/platform/height_limit_m"] = torch.tensor(float(s.height_limit), device=self.device)
        for mode, name in ((FLAT, "flat"), (OVER, "over"), (DRIVE_OFF, "drive_off")):
            logs["Mixed/platform/"+name+"_envs"] = (lane & (s.mode == mode)).sum().float()
        for name in o.EVENTS:
            logs["Mixed/platform/"+name.removesuffix("_event")+"_count_per_step"] = getattr(o, name).sum().float()
        logs["Mixed/platform/top_success_count_per_step"] = (self.jump_observer.success_event & over).sum().float()
        logs["Mixed/platform/requested_envs"] = (over & (s.delay < 999.)).sum().float()
        logs["Mixed/platform/on_top_envs"] = (o.seen_top & lane).sum().float()
        done = over & o.top_landed
        logs["Mixed/platform/edge_clearance_mean_m"] = (o.min_clearance[done].mean() if done.any()
            else torch.zeros((), device=self.device))
