"""Mixed locomotion and jump curriculum on the closed-chain v2.0.2 plant."""
from __future__ import annotations

import torch
from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_apply_inverse

from wheelleg.config.loader import apply_phase, phase_for_update
from wheelleg.curriculum.mixed import JumpObserver, PlatformObserver, TaskSchedule, tasks_for

from .port_env import WheelbipePortEnv
from .resets import LocomotionResets
from .rewards import LocomotionRewards
from .terrain_mixin import TerrainEnvironmentMixin


class WheelbipeMixedEnv(LocomotionRewards, LocomotionResets, TerrainEnvironmentMixin, WheelbipePortEnv):
    def __init__(self, *args, **kwargs):
        self.scan = None
        self.task_schedule = self.jump_observer = self.platform_observer = None
        self.step_up_observer = None
        self._step_up_wheel_materials = None
        self._step_up_step_log = {}
        self._early_schedule = None
        self.terrain_objectives = self.ball_field = None
        self.flat_position_hold = None
        self._mixed_observed_tick = -1
        self._mixed_interval_age = None
        self.motion_history = None
        self._zero_speed_tracking_lanes = None
        self.oscillation = None
        self.body_ringing = None
        self.roll_damping = None
        self.wheel_stillness = None
        self._roll_damping_side_signs = None
        self.cornering = None
        super().__init__(*args, **kwargs)
        spec = self.cfg.port_mixed_spec
        # Terrain lanes are allocated while the scene is built; reuse that
        # exact schedule (same seeded generator) instead of drawing again.
        self.task_schedule = self._early_schedule or TaskSchedule(self.num_envs, self.device, self.cfg.seed, spec)
        zero_tracking = spec.get("motion", {}).get("zero_speed_tracking")
        if zero_tracking is not None:
            self._zero_speed_tracking_lanes = torch.stack(
                [self.task_schedule.mask(task) for task in zero_tracking["tasks"]]).any(dim=0)
        body_masses = self.robot.root_physx_view.get_masses().to(self.device)
        mass = body_masses.sum(-1)
        self._mixed_mass_fractions = body_masses/mass[:, None]
        self._mixed_forward_axis = mass.new_tensor([1.,0.,0.]).expand(self.num_envs, -1)
        self.jump_observer = JumpObserver(self.task_schedule, self.physics_dt, mass)
        if self._pitch_transfer is not None:
            self._pitch_fraction *= self.task_schedule.mask("jump")
            self.domain_receipt["jump_pitch_transfer"] = dict(
                **self._pitch_transfer, bound=self._pitch_bound,
                positive_lanes=int((self._pitch_fraction > 0).sum()),
                negative_lanes=int((self._pitch_fraction < 0).sum()))
        if self.jump_observer.sequence is not None and self.jump_observer.sequence.course is not None:
            # Cache calibrated, randomized body properties once. Never synchronize PhysX on the hot path.
            ids = self.jump_observer.sequence.course.lane.nonzero().flatten()
            self._pitch_ids = ids
            self._pitch_mass = body_masses[ids]
            inertia = self.robot.root_physx_view.get_inertias().to(self.device)
            self._pitch_inertia = inertia[ids].reshape(len(ids), body_masses.shape[1], 3, 3)
        if self.task_schedule.has_platform:
            if self.task_schedule.step_up:
                from wheelleg.curriculum.step_up import StepUpObserver
                self.step_up_observer = StepUpObserver(self.task_schedule, self.physics_dt, mass)
            else:
                self.platform_observer = PlatformObserver(self.task_schedule, self.physics_dt, mass)
        # Platform requests and motion diagnostics share the CAD wheel signs.
        axes = {joint["name"]: joint["axis"] for joint in self.asset.spec["joints"]}
        self._wheel_forward_sign = torch.tensor([1. if axes[name][2] > 0 else -1.
            for name in ("L_joint3", "R_joint3")], device=self.device)
        wheel_sensor_ids = [self._find_contact_sensor_indices(name) for name in ("left_wheel_link", "right_wheel_link")]
        if any(len(ids) != 1 for ids in wheel_sensor_ids):
            raise ValueError("Jump observer requires two named wheel contact bodies")
        self._mixed_sensor_wheel_ids = [ids[0] for ids in wheel_sensor_ids]
        self._mixed_sensor_other_ids = [i for i in range(len(self.contact_sensor.body_names))
                                       if i not in self._mixed_sensor_wheel_ids]
        if self.step_up_observer is not None:
            sequence = self.step_up_observer.ground_sequence
            if sequence is not None:
                view = self.robot.root_physx_view
                shapes = self._get_material_indices([".*_wheel_link"])
                if not shapes:
                    raise ValueError("Ground recovery requires wheel contact materials")
                baseline = view.get_material_properties().clone()
                self._step_up_wheel_materials = (baseline, shapes, baseline[:, shapes, :2].clone(),
                                                 torch.zeros(self.num_envs, dtype=torch.bool, device=self.device))
                self.domain_receipt["ground_recovery_wheel_contact_friction_multiplier"] = sequence[
                    "wheel_contact_friction_multiplier"]
            base, = self._find_contact_sensor_indices("base_link")
            self._step_up_base_sensor_id = base
            self._step_up_leg_sensor_ids = [i for i in self._find_contact_sensor_indices(("left_", "right_"))
                if i not in self._mixed_sensor_wheel_ids]
            if not self._step_up_leg_sensor_ids:
                raise ValueError("Step-up requires the named leg contact bodies")
            allowed = {base, *self._step_up_leg_sensor_ids}
            self._step_up_other_undesired_ids = [i for i in self._undesired_contact_link_idx if i not in allowed]
            self._step_up_hip_ids = [self.motor_ids[i] for i in (0, 3)]
            self._step_up_hip_sign = mass.new_tensor([side["axis_y_sign"] for side in self.reset_lookup.sides])
            lower, _ = self.collision_support.bounds["base_link"]
            self._step_up_belly = torch.zeros_like(lower)
            self._step_up_belly[2] = lower[2]
        if "oscillation" in spec:
            from wheelleg.rewards.oscillation import FLAT_TASKS, OscillationObjectives
            flat = torch.stack([self.task_schedule.mask(task) for task in FLAT_TASKS]).any(0)
            self.oscillation = OscillationObjectives(spec["oscillation"], flat, self.feedback_dt, self.step_dt,
                self.control.wheel_prior["kd"], self.wheel_response.model["software_torque_cap_nm"])
        self._rapid_remaining = torch.zeros_like(mass) if spec.get("bump", {}).get("mastery") else None
        if "body_ringing" in spec:
            from wheelleg.rewards.body_ringing import BodyRingingObjectives
            self.body_ringing = BodyRingingObjectives(spec["body_ringing"], self.num_envs, self.feedback_dt,
                                                      self.step_dt, self.device)
        if "roll_damping" in spec:
            from wheelleg.rewards.roll_damping import RollDampingObjectives
            self.roll_damping = RollDampingObjectives(spec["roll_damping"], self.num_envs, self.feedback_dt,
                                                      self.step_dt, self.device)
            self._roll_damping_side_signs = mass.new_tensor(
                [side["axis_y_sign"] for side in self.reset_lookup.sides])
        if "wheel_stillness" in spec:
            from wheelleg.rewards.wheel_stillness import WheelStillnessObjectives
            self.wheel_stillness = WheelStillnessObjectives(spec["wheel_stillness"], self.num_envs, self.feedback_dt,
                                                            self.step_dt, self.device)
        wheel_names = ("L_link3", "R_link3")
        bodies = {body["name"]: body for body in self.asset.spec["bodies"]}
        collisions = [bodies[name]["collisions"][0] for name in wheel_names]
        if any(c["type"] != "cylinder" for c in collisions):
            raise ValueError("Wheel clearance must use the authenticated cylinder geometry")
        if "gimbal_scan" in spec:
            from wheelleg.curriculum.spin_course import GimbalScan
            self.scan = GimbalScan(self.robot, self.task_schedule)
        self._mixed_wheel_ids = [self.robot.cad_body_names.index(name) for name in wheel_names]
        self._mixed_wheel_index = torch.tensor(self._mixed_wheel_ids, device=self.device, dtype=torch.long)
        self._mixed_sensor_wheel_index = torch.tensor(self._mixed_sensor_wheel_ids, device=self.device, dtype=torch.long)
        self._mixed_sensor_other_index = torch.tensor(self._mixed_sensor_other_ids, device=self.device, dtype=torch.long)
        self._mixed_wheel_offset = torch.tensor([[row[3] for row in c["origin"][:3]] for c in collisions], device=self.device)
        self._mixed_wheel_axis = torch.tensor([[row[2] for row in c["origin"][:3]] for c in collisions], device=self.device)
        self._mixed_wheel_radius = torch.tensor([c["radius"] for c in collisions], device=self.device)
        self._mixed_wheel_half_length = torch.tensor([c["length"]*.5 for c in collisions], device=self.device)
        hip_origins = {j["name"]: (j["origin"][0][3], j["origin"][2][3]) for j in self.asset.spec["joints"]}
        self._mixed_hip_z = mass.new_tensor([hip_origins["L_joint1"][1], hip_origins["R_joint1"][1]]).contiguous()
        if not hasattr(self, "reset_lookup"):
            from wheelleg.hardware.model import ResetLookup
            self.reset_lookup = ResetLookup(self.robot.cad_joint_names, self.device)
        if self.step_up_observer is not None:
            self._step_up_hip_xz = mass.new_tensor([hip_origins["L_joint1"], hip_origins["R_joint1"]])
            self._step_up_hip_z = self._step_up_hip_xz[:, 1].contiguous()
        if "cornering" in spec:
            from wheelleg.rewards.cornering import ARC_TASKS, CorneringObjectives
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
            from wheelleg.rewards.terrain import TerrainObjectives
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
        elif "position_hold" in spec:
            from wheelleg.rewards.terrain import PositionHold
            self.flat_position_hold = PositionHold(self.task_schedule)

    def _mixed_enabled(self):
        return self.task_schedule is not None and not hasattr(self, "eval_command")

    def _spawn_task_terrain(self):
        """Create each enabled task's geometry inside its own environment."""
        spec = getattr(self.cfg, "port_mixed_spec", None)
        if spec is None or not {"platform", "slope", "step_down"}.intersection(tasks_for(spec)):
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
        import isaaclab.sim as sim_utils
        from pxr import Usd, UsdGeom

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
        q = self.robot.data.body_quat_w[:, self._mixed_wheel_index]
        center = self.robot.data.body_pos_w[:, self._mixed_wheel_index]+quat_apply(q,
            self._mixed_wheel_offset.expand(self.num_envs, -1, -1))
        axis = quat_apply(q, self._mixed_wheel_axis.expand(self.num_envs, -1, -1))
        extent_z = (self._mixed_wheel_radius*(1-axis[:, :, 2].square()).clamp_min(0.).sqrt()
                    +self._mixed_wheel_half_length*axis[:, :, 2].abs())
        origin = self.terrain.env_origins
        return center[..., :2]-origin[:, None, :2], center[:, :, 2]-extent_z-origin[:, 2, None]

    def _get_height_reward_reference_height(self, relative_obs_height, wheel_height_w):
        value = super()._get_height_reward_reference_height(relative_obs_height, wheel_height_w)
        if self._mixed_enabled() and (self.task_schedule.has_platform or self.terrain_objectives is not None):
            # Reward-only: height above the surface under the wheels.
            xy, _ = self._wheel_geometry()
            surface = self.task_schedule.support_height(xy).mean(-1)
            if self.task_schedule.spec.get("bump", {}).get("side_offset_m"):
                # Keep the chassis at the original floor height on one-sided steps.
                course = self.task_schedule.terrain.bump_course
                unilateral = self.task_schedule.mask("bump")
                if course:
                    unilateral = unilateral & ~course.dual
                surface = surface.masked_fill(unilateral, 0.)
            if self.step_up_observer is not None:
                surface = torch.where(self.step_up_observer.upper_support_now, self.task_schedule.rise, surface)
            value = value-surface
        return value

    def _get_height_reward_target_height(self):
        value = super()._get_height_reward_target_height()
        if self.cornering is not None:
            mask = self.cornering.eligible if self.cornering.bank else self.cornering.active
            value = torch.where(mask, self.cornering.height, value)
        return value

    def _apply_motor_control(self, q, dq):
        super()._apply_motor_control(q, dq)
        if not self._mixed_enabled() or self._pitch_transfer is None or not self._pitch_bound:
            return
        from wheelleg.rewards.pitch_transfer import transfer_effort
        legs = (0, 1, 3, 4)
        elapsed = self._mixed_age() - self.task_schedule.delay
        elapsed += ((self.port_physics_calls - 1) % self.cfg.decimation) * self.physics_dt
        wheel_z = self.contact_sensor.data.net_forces_w[:, self._mixed_sensor_wheel_index, 2]
        self.motor_effort[:, self._leg_output_index] = transfer_effort(
            self._pitch_transfer, self.motor_effort[:, self._leg_output_index], dq[:, legs], wheel_z,
            self.jump_observer.weight, elapsed, self._pitch_fraction,
            self.motor_strength[:, legs], self._pitch_bound)

    def _tuck_compensation_eligible(self):
        if not self._mixed_enabled():
            return super()._tuck_compensation_eligible()
        # The control clock at this point follows the pre-action observer.
        # It depends only on the request and time, never actual flight/contact.
        age = self.episode_length_buf.float()*self.step_dt
        age = age+((self.port_physics_calls-1) % self.cfg.decimation)*self.physics_dt
        return self.task_schedule.reference(age)["flight"]

    def _jump_pd_active(self):
        if not self._mixed_enabled():
            return super()._jump_pd_active()
        age = self.episode_length_buf.float()*self.step_dt
        age = age+((self.port_physics_calls-1) % self.cfg.decimation)*self.physics_dt
        ref = self.task_schedule.reference(age)
        return ref["requested"] & ref["active"]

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
            if self.task_schedule.terrain.bump_course:
                state["bump_course"] = self.task_schedule.terrain.bump_course.state_dict()
            state["terrain_episode_count"] = self.task_schedule.terrain.episode_count.clone()
        if self.task_schedule.mastery is not None:
            state["jump_mastery"] = self.task_schedule.mastery.state_dict()
        return state

    def restore_learning_curriculum_state(self, state):
        if (state["profile_sha256"] != self.cfg.port_profile_sha256
                or not torch.equal(state["role"].to(self.device), self.task_schedule.role)):
            raise ValueError("Mixed curriculum contract or lane allocation differs")
        self.task_schedule.generator.set_state(state["generator"].cpu())
        if self.task_schedule.terrain is not None:
            if self.task_schedule.terrain.bump_course:
                self.task_schedule.terrain.bump_course.load_state_dict(state["bump_course"])
            self.task_schedule.terrain.episode_count.copy_(state["terrain_episode_count"].to(self.device))
        if self.task_schedule.mastery is not None and "jump_mastery" in state:
            self.task_schedule.mastery.load_state_dict(state["jump_mastery"])

    def _mixed_age(self, physics=False):
        age = self.episode_length_buf.float()*self.step_dt
        if physics:
            age = age+(self.port_physics_calls % self.cfg.decimation)*self.physics_dt
        return age

    def _update_training_profile(self):
        if getattr(self.cfg, "port_mixed_spec", None) is None:
            return super()._update_training_profile()
        if not getattr(self, "_port_ready", False) or hasattr(self, "eval_command"):
            return
        update = max(getattr(self.cfg, "port_start_completed_updates", 0), self._get_training_iteration())
        self._mixed_update = update
        if self.task_schedule is not None and self.task_schedule.terrain is not None:
            course = self.task_schedule.terrain.bump_course
            if course:
                course.review(update)
        if (self.task_schedule is not None and self.task_schedule.mastery is not None
                and self.jump_observer is not None and self.jump_observer.sequence is not None
                and update > getattr(self, "_last_mastery_update", -1)):
            self.task_schedule.mastery.observe_totals(update, self.jump_observer.sequence.totals.get("jump"))
            self._last_mastery_update = update
        phase = phase_for_update(update, self.cfg.port_mixed_spec)
        if phase["start_update"] != self.port_training_phase:
            apply_phase(self.cfg, update, self.cfg.port_mixed_spec)
            self.port_training_phase = phase["start_update"]

    def _mixed_commands(self):
        if not self._mixed_enabled():
            return
        motion_update = getattr(self, "_mixed_update", 0)
        phase = dict(phase_for_update(motion_update, self.cfg.port_mixed_spec))
        phase["completed_update"] = motion_update
        command, height = self.task_schedule.update_commands(self._mixed_age(), phase)
        if self.cfg.port_mixed_spec["jump"].get("reward_version", 1) >= 2:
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
        if self._mixed_enabled():
            raw = self.task_schedule.context(raw, self._mixed_age())
        return raw

    def _get_observations(self):
        observations = super()._get_observations()
        cfg = getattr(self.cfg, "port_motion", None)
        if cfg is not None:
            from wheelleg.rewards.motion import PolicyHistory
            if self.motion_history is None:
                self.motion_history = PolicyHistory(self.num_envs,cfg["history_frames"],cfg["frame_dim"],self.device)
            observations["policy"] = self.motion_history.update(observations["policy"],self.common_step_counter)
        return observations

    def _motion_state(self):
        data = self.robot.data
        heading = quat_apply(data.root_quat_w, self._mixed_forward_axis)[:, :2]
        heading = heading/heading.norm(dim=-1,keepdim=True).clamp_min(1.e-6)
        speed = (data.root_lin_vel_w[:,:2]*heading).sum(-1)
        facing = None
        if self.step_up_observer is not None:
            speed, facing = self.step_up_observer.forward_motion(data.root_lin_vel_w, heading, speed)
        age = self._mixed_age() if self._mixed_interval_age is None else self._mixed_interval_age
        eligible = age >= self.cfg.port_motion["reset_grace_s"]
        if self._mixed_enabled():
            eligible &= ~self.task_schedule.reference(age)["active"]
            if self.terrain_objectives is not None:
                eligible &= ~self.terrain_objectives.step_down.interval_window
        return speed,eligible,facing

    def _pre_physics_step(self, actions):
        if self.oscillation is not None:
            if self._rapid_remaining is not None:
                from wheelleg.rewards.bump_observer import command_relief
                self._rapid_remaining = command_relief(self.oscillation, self.command, self._rapid_remaining, self.step_dt)
            self.oscillation.begin_interval(self.command, self.height_cmd)
        if self.body_ringing is not None:
            self.body_ringing.begin_interval(self.command, self.height_cmd)
            self._ringing_jump_active = self.task_schedule.reference(self._mixed_age())["active"]
        if self.roll_damping is not None:
            raw_legs = actions[:, :4][:, self.leg_target_order]
            self.roll_damping.begin_interval(
                self.command, self.height_cmd, raw_legs, self._roll_damping_side_signs)
            if self.body_ringing is None:
                self._ringing_jump_active = self.task_schedule.reference(self._mixed_age())["active"]
        if self.wheel_stillness is not None:
            self.wheel_stillness.begin_interval(
                self.command, self.height_cmd, actions[:, 4:6])
            if self.body_ringing is None and self.roll_damping is None:
                self._ringing_jump_active = self.task_schedule.reference(self._mixed_age())["active"]
        if self._mixed_enabled():
            self.jump_observer.begin_interval()
            if self.step_up_observer is not None:
                self.step_up_observer.begin_interval()
            if self.platform_observer is not None:
                self.platform_observer.begin_interval()
                # Deployable signed wheel odometry fires the explicit request.
                wheels = [self.motor_ids[i] for i in (2, 5)]
                speed = (self.robot.data.joint_vel[:, wheels]*self._wheel_forward_sign).mean(-1)
                self.task_schedule.advance_platform_requests(self._mixed_age(),
                    speed*self.cfg.port_mixed_spec["jump"]["wheel_radius_m"]*self.step_dt)
            self._mixed_interval_age = self._mixed_age().clone()
            if self.step_up_observer is not None:
                passive = self.step_up_observer.passive(self._mixed_interval_age)
                self._step_up_learning_mask = ~passive
                actions = actions.masked_fill(passive[:, None], 0.)
            if self.cornering is not None:
                feedback = {}
                if self.cornering.bank:
                    feedback = dict(speed=self._motion_state()[0], yaw_rate=self.robot.data.root_ang_vel_w[:, 2])
                self.cornering.begin_interval(self.command, self.height_cmd, self._mixed_interval_age, **feedback)
        super()._pre_physics_step(actions)
        if self.terrain_objectives is not None and self._mixed_enabled():
            xy = self.robot.data.root_pos_w[:,:2]-self.terrain.env_origins[:,:2]
            self.terrain_objectives.begin_interval(self._mixed_age(),xy,self.command,self.jump_observer,self.step_dt)
        elif self.flat_position_hold is not None and self._mixed_enabled():
            xy = self.robot.data.root_pos_w[:, :2]-self.terrain.env_origins[:, :2]
            self.flat_position_hold.update(xy, self.command, self.step_dt,
                                           immediate=self.task_schedule.standup_immediate)

    def step(self, action):
        transition = super().step(action)
        if self.step_up_observer is None:
            return transition
        # The base resets its log dictionary after computing rewards. Preserve
        # these pre-reset counts and give the rollout a per-step log snapshot.
        info = transition[-1]
        log = info.get("log", {}) | self._step_up_step_log
        extras = dict(info, log=log, policy_learning_mask=self._step_up_learning_mask,
                      policy_bootstrap_mask=~self.step_up_observer.passive(self._mixed_age()))
        return (*transition[:-1], extras)

    def _observe_jump(self):
        if not self._mixed_enabled() or self._mixed_observed_tick == self.port_physics_calls:
            return
        self._mixed_observed_tick = self.port_physics_calls
        age = self._mixed_age(physics=True)
        sensor = self.contact_sensor.data.net_forces_w
        forces = sensor.norm(dim=-1)
        com_vz = heading = forward_speed = None
        wheel_force = forces[:, self._mixed_sensor_wheel_index]
        other_force = forces[:, self._mixed_sensor_other_index].amax(-1)
        q = self.robot.data.body_quat_w[:, self._mixed_wheel_index]
        center = self.robot.data.body_pos_w[:, self._mixed_wheel_index]+quat_apply(q,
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
        relative = self.robot.data.body_pos_w[:, self._mixed_wheel_index]-self.robot.data.root_pos_w[:, None, :]
        root_quat = self.robot.data.root_quat_w
        wheel_body = quat_apply_inverse(root_quat[:, None, :].expand(-1, 2, -1), relative)
        leg_lengths = wheel_body[..., ::2].norm(dim=-1)
        kwargs = {}
        speed_error = (self.robot.data.root_lin_vel_b[:, :2]-self.command[:, :2]).norm(dim=-1)
        if self.cfg.port_mixed_spec["jump"].get("reward_version", 1) >= 2:
            kwargs["horizontal_speed_error"] = speed_error
        if self.task_schedule.has_platform or self.terrain_objectives is not None:
            xy = center[..., :2]-self.terrain.env_origins[:, None, :2]
            support = self.task_schedule.support_height(xy)
            clearance = bottom-support
            height = world_height-support.mean(-1)
        if self.platform_observer is not None:
            j = self.cfg.port_mixed_spec["jump"]
            kwargs["on_top"] = ((support > 0.).all(-1) & (clearance < j["landing_clearance_m"]).all(-1)
                                & (wheel_force > j["force_threshold_n"]).all(-1))
        if self.jump_observer.sequence is not None:
            from wheelleg.rewards.jump_objectives import JumpPhysics
            data = self.robot.data
            com_height,com_vz = self._com_state()
            lower, upper = self.collision_support.bounds["base_link"]
            vertical = -data.projected_gravity_b
            chassis_bottom = ((vertical*(upper+lower)/2).sum(-1)
                -(vertical.abs()*(upper-lower)/2).sum(-1)
                +data.root_pos_w[:, 2]-self.terrain.env_origins[:, 2])
            # This conservative chassis AABB diagnostic is not a collision or
            # success oracle. Wheel clearance uses the actual cylinders above.
            leg_ids = self._native_leg_index
            leg_velocity = data.joint_vel[:, leg_ids]
            if self.leg_transmission is not None:
                _, leg_velocity = self.leg_transmission.feedback(data.joint_pos[:, leg_ids], leg_velocity)
            momentum = None
            if self.jump_observer.sequence.course is not None:
                from wheelleg.rewards.launch import pitch_momentum
                ids = self._pitch_ids
                momentum = torch.zeros_like(com_height)
                momentum[ids] = pitch_momentum(
                    self._pitch_mass, self._pitch_inertia, data.body_com_pos_w[ids],
                    data.body_com_lin_vel_w[ids], data.body_com_ang_vel_w[ids],
                    matrix_from_quat(data.body_quat_w[ids]), matrix_from_quat(data.root_quat_w[ids])[:, :, 1])
            if "fast_forward_jump" in self.cfg.port_mixed_spec or self.terrain_objectives is not None:
                heading = quat_apply(root_quat, self._mixed_forward_axis)[:, :2]
                heading = heading/heading.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                if "fast_forward_jump" in self.cfg.port_mixed_spec:
                    forward_speed = (data.root_lin_vel_w[:, :2]*heading).sum(-1)
            kwargs["physics"] = JumpPhysics(com_height, com_vz,
                sensor[:, self._mixed_sensor_wheel_index, 2],
                self.motor_effort[:, self._leg_output_index], leg_velocity, chassis_bottom,
                pitch_rate=data.root_ang_vel_b[:, 1], wheel_body_x=wheel_body[:, :, 0], pitch_momentum=momentum, forward_speed=forward_speed)
        self.jump_observer.observe(age, height,
            self.robot.data.root_lin_vel_w, self.robot.data.projected_gravity_b,
            clearance, wheel_force, other_force, leg_lengths=leg_lengths, **kwargs)
        if self.platform_observer is not None:
            force_x = sensor[:, self._mixed_sensor_wheel_index, 0]
            self.platform_observer.observe(age, xy, bottom, support,
                wheel_force, force_x, height, self.robot.data.root_lin_vel_w,
                self.robot.data.projected_gravity_b, speed_error, other_force)
        if self.step_up_observer is not None:
            from wheelleg.curriculum.step_up import StepUpPhysics

            data = self.robot.data
            root = data.root_pos_w-self.terrain.env_origins
            belly_z = root[:, 2]+quat_apply(root_quat, self._step_up_belly.expand(self.num_envs, -1))[:, 2]
            wheel_body = quat_apply_inverse(root_quat[:, None].expand(-1, 2, -1),
                                            center-data.root_pos_w[:, None])
            extent_x = (self._mixed_wheel_radius*(1.-axis[..., 0].square()).clamp_min(0.).sqrt()
                        +self._mixed_wheel_half_length*axis[..., 0].abs())
            knee = (data.joint_pos[:, self._port_knee_ids]*self._port_knee_signs
                    -self._port_knee_limits[0])
            self.step_up_observer.observe(age, StepUpPhysics(
                chassis=root, belly_z=belly_z, wheel_xy=xy, wheel_bottom=bottom,
                wheel_extent_x=extent_x, wheel_body_x=wheel_body[..., 0],
                virtual_leg_xz=wheel_body[..., ::2]-self._step_up_hip_xz,
                wheel_force=sensor[:, self._mixed_sensor_wheel_index],
                base_force=sensor[:, self._step_up_base_sensor_id],
                leg_force=sensor[:, self._step_up_leg_sensor_ids],
                knee=knee, hip=data.joint_pos[:, self._step_up_hip_ids]*self._step_up_hip_sign,
                velocity=data.root_lin_vel_w, gravity=data.projected_gravity_b, pitch_rate=data.root_ang_vel_b[:, 1]))

        if self.terrain_objectives is not None:
            wheel_force = sensor[:, self._mixed_sensor_wheel_index]
            force_z = wheel_force[:, :, 2]
            force_along = (wheel_force[:, :, :2]*heading[:, None, :]).sum(-1)
            uses_support_reward = self.terrain_objectives.step_down.support_cfg is not None
            self._observe_v9_terrain(age, xy, bottom, support, force_z,
                world_height if uses_support_reward else height, other_force, leg_reach=-wheel_body[..., 2],
                com_vz=com_vz, heading=heading, forward_speed=forward_speed,
                wheel_body_x=wheel_body[..., 0], pitch_rate=data.root_ang_vel_b[:, 1],
                force_along=force_along)
        if self.cornering is not None and self.port_physics_calls % self.cfg.decimation == 0:
            data = self.robot.data
            center_body = quat_apply_inverse(root_quat[:, None, :].expand(-1, 2, -1),
                center-data.root_pos_w[:, None, :])
            speed = self.terrain_objectives.speed if self.terrain_objectives is not None else self._motion_state()[0]
            self.cornering.observe_pose(data.projected_gravity_b, -center_body[..., 2],
                self.command, self.height_cmd, speed, data.root_ang_vel_w[:, 2])

    def _apply_action(self):
        self._observe_jump()
        super()._apply_action()
        if self.scan is not None:
            self.scan.apply(self._mixed_age(physics=True), getattr(self, "_mixed_update", 0))
        if (self.body_ringing is not None or self.roll_damping is not None or self.wheel_stillness is not None) and (self.port_physics_calls-1) % self.feedback_substeps == 0:
            self._observe_body_ringing()

    def _observe_body_ringing(self):
        jump = self.jump_observer
        ready = self._ringing_motor_enabled & (~self._ringing_jump_active | (jump.landed & ~jump.landing_buffer_active))
        if self.terrain_objectives is not None:
            step = self.terrain_objectives.step_down
            if step.active_suspension:
                transfer = step.edge_left & ~step.dual_hold_done
            else:
                hold_s = step.support_cfg["dual_support_hold_s"] if step.support_cfg is not None else 0.
                transfer = step.edge_left & (~step.landed | (self._mixed_age(physics=True) < step.land_time+hold_s))
            ready = ready & ~transfer
        data = self.robot.data
        force_z = self.contact_sensor.data.net_forces_w[:, self._mixed_sensor_wheel_index, 2]
        if self.body_ringing is not None:
            gravity = data.projected_gravity_b
            roll = torch.atan2(gravity[:, 1], -gravity[:, 2])
            if self.cornering is not None:
                roll = roll-self.cornering.lean
            torque = (self.applied_physical_effort[:, 2::3]*self._wheel_forward_sign).mean(-1)
            signal = torch.stack((data.root_ang_vel_b[:, 1], roll, torque), dim=-1)
            self.body_ringing.observe(signal, force_z, ready)
        if self.roll_damping is not None:
            self.roll_damping.observe(data.root_ang_vel_b[:, 0], force_z, ready)
        if self.wheel_stillness is not None:
            self.wheel_stillness.observe(self.motor_effort[:, 2::3], force_z, ready)

    def _observe_motor_request(self, velocity, wheel_target, enabled):
        if self.body_ringing is not None or self.roll_damping is not None or self.wheel_stillness is not None:
            self._ringing_motor_enabled = enabled
        if self.cornering is None and self.oscillation is None:
            return
        force_z = self.contact_sensor.data.net_forces_w[:, self._mixed_sensor_wheel_index, 2]
        if self.oscillation is not None:
            self.oscillation.observe(velocity[:, self._leg_output_index], wheel_target,
                self.control.requested_motor_effort[:, 2::3], force_z, enabled)
        if self.cornering is not None:
            self.cornering.observe_support(force_z, enabled)

    def _apply_termination_duration(self, terminate, **kwargs):
        step = self.step_up_observer
        if step is not None:
            # Inherited immediate numerical checks are combined after this hook.
            terminate = step.mask_physical_termination(terminate)
        return super()._apply_termination_duration(terminate, **kwargs)

    def _get_dones(self):
        self._observe_jump()
        terminate, timeout = super()._get_dones()
        if self._mixed_enabled():
            schedule = self.task_schedule
            jump = schedule.mask("jump") | schedule.mask("airborne")
            timeout |= jump & (self._mixed_age() >= self.cfg.port_mixed_spec["jump"]["episode_seconds"])
            if schedule.has_platform:
                platform_end = self._mixed_age() >= self.cfg.port_mixed_spec["platform"]["episode_seconds"]
                timeout |= schedule.mask("platform") & platform_end
                if self.step_up_observer is not None:
                    timeout = torch.where(self.step_up_observer.lanes(), platform_end, timeout)
            if self.terrain_objectives is not None:
                for task in schedule.terrain.ids:
                    timeout |= schedule.mask(task) & (self._mixed_age() >= self.cfg.port_mixed_spec[task]["episode_seconds"])
                self.terrain_objectives.finish(timeout,terminate,self.jump_observer)
            evaluation = self.cfg.port_mixed_spec.get("evaluation")
            if evaluation:
                timeout |= schedule.mask(evaluation["target"]) & (self._mixed_age() >= evaluation["duration_s"])
            if self.step_up_observer is not None:
                self.step_up_observer.finish(terminate | timeout, terminate)
            bad_success = self.jump_observer.success_event & terminate
            self.jump_observer.success_event[bad_success] = False
            self.jump_observer.succeeded[bad_success] = False
            if self.jump_observer.sequence is not None:
                self.jump_observer.sequence.record_outcomes(self.jump_observer, terminate | timeout, terminate)
        return terminate, timeout
