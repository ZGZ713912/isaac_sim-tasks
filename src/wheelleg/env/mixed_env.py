"""Opt-in jump curriculum on the unchanged WheelBipe v2.0.2 plant."""
from __future__ import annotations

import torch
from isaaclab.utils.math import quat_apply, quat_apply_inverse, matrix_from_quat

from wheelleg.env.port_env import WheelbipePortEnv
from wheelleg.env.terrain_mixin import TerrainEnvironmentMixin
from wheelleg.curriculum.mixed import (DRIVE_OFF, FLAT, OVER, JumpObserver, PlatformObserver, TaskSchedule,
    reward_names, tasks_for)
from wheelleg.config.loader import apply_phase, phase_for_update
from wheelleg.eval.diagnostics import masked_mean


class WheelbipeMixedEnv(TerrainEnvironmentMixin, WheelbipePortEnv):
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
        motion_update = update+getattr(self.cfg, "port_motion_update_offset", 0)
        phase = phase_for_update(motion_update, self.cfg.port_mixed_spec)
        if phase["start_update"] != self.port_training_phase:
            apply_phase(self.cfg, motion_update)
            self.port_training_phase = phase["start_update"]

    def _mixed_commands(self):
        if not self._mixed_enabled():
            return
        motion_update = getattr(self, "_mixed_update", 0)+getattr(self.cfg, "port_motion_update_offset", 0)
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

    def _custom_reset_random(self, env_ids):
        super()._custom_reset_random(env_ids)
        if not self._mixed_enabled():
            return
        schedule = self.task_schedule
        schedule.reset(env_ids, getattr(self, "_mixed_update", 0))
        if self._step_up_wheel_materials is not None:
            self._update_ground_recovery_friction(env_ids)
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
            if schedule.spec["jump"].get("pre_jump_reset_to_height"):
                jump_local = schedule.mask("jump")[ids]
                if jump_local.any():
                    target_h = schedule.pre_jump_height[ids[jump_local]][:, None]
                    reach = target_h + self._mixed_hip_z - self._mixed_wheel_radius
                    q[jump_local] = self.reset_lookup.sample(reach, torch.zeros_like(reach))
                    root[jump_local, 2] = self.terrain.env_origins[ids[jump_local], 2]+target_h[:, 0]+.002
            root[:, 2] += schedule.drop[ids]*schedule.mask("airborne")[ids]
            root[:, 7:] = 0.
            self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), None, ids)
            self.robot.write_root_state_to_sim(root, ids)
            self.predefined_reset_ground_zero_torque_until_time[ids] = 0.
        if schedule.standup_active is not None:
            standup_ids = env_ids[schedule.standup_active[env_ids]]
            if len(standup_ids):
                lcr = schedule.spec["low_crouch_standup_reset"]
                length = schedule.standup_leg_length[standup_ids][:, None].expand(-1, 2)
                angle = schedule.standup_leg_angle[standup_ids][:, None].expand(-1, 2)
                q = self.reset_lookup.sample(length, angle)
                root = self.robot.data.default_root_state[standup_ids].clone()
                root[:, :3] += self.terrain.env_origins[standup_ids]
                half = 0.5 * schedule.standup_pitch_rad[standup_ids]
                root[:, 3] = half.cos()
                root[:, 4] = 0.
                root[:, 5] = half.sin()
                root[:, 6] = 0.
                minimum = self.collision_support.ground_minimum_z(
                    q, root[:, 3:7], self._mixed_wheel_offset, self._mixed_wheel_axis,
                    self._mixed_wheel_radius, self._mixed_wheel_half_length)
                root[:, 2] = self.terrain.env_origins[standup_ids, 2] - minimum + .002
                root[:, 7:] = 0.
                dq = (torch.zeros_like(q) if lcr.get("zero_initial_velocity", True)
                      else self.robot.data.joint_vel[standup_ids])
                self.robot.write_joint_state_to_sim(q, dq, None, standup_ids)
                self.robot.write_root_state_to_sim(root, standup_ids)
                self.predefined_reset_ground_zero_torque_until_time[standup_ids] = 0.
        if schedule.has_platform:
            (self.step_up_observer or self.platform_observer).reset(env_ids)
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
                if self.step_up_observer is not None:
                    from wheelleg.curriculum.step_up import FULL_ASCENT, GROUND_RECOVERY, recovery_reset_pose

                    platform = schedule.spec["platform"]
                    practice = schedule.step_up_practice[ids] != FULL_ASCENT
                    full_ids = ids[~practice]
                    if len(full_ids):
                        # Start on the closed-chain standing branch at the commanded height.
                        high = platform["step_up"]["high_stance_height_m"]
                        reach = (high+self._step_up_hip_z-self._mixed_wheel_radius).expand(len(full_ids), -1)
                        q[~practice] = self.reset_lookup.sample(reach, torch.zeros_like(reach))
                        root[~practice, 2] = self.terrain.env_origins[full_ids, 2]+high+.002
                    practice_ids = ids[practice]
                    if len(practice_ids):
                        past_edge = schedule.start_x[practice_ids]-platform["near_edge_x_m"]
                        rise = schedule.rise[practice_ids].masked_fill(
                            schedule.step_up_practice[practice_ids] == GROUND_RECOVERY, 0.)
                        pose, height = recovery_reset_pose(
                            self.reset_lookup, self.collision_support, platform, past_edge, rise,
                            schedule.practice_leg_reach[practice_ids], schedule.practice_wheel_gap[practice_ids],
                            self._step_up_hip_z, self._mixed_wheel_radius)
                        q[practice] = pose
                        root[practice, 2] = self.terrain.env_origins[practice_ids, 2]+height
                        root[practice, 3:7] = root.new_tensor((1., 0., 0., 0.))
                root[:, 7:] = 0.
                self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), None, ids)
                self.robot.write_root_state_to_sim(root, ids)
                self.predefined_reset_ground_zero_torque_until_time[ids] = 0.
                if self.step_up_observer is not None:
                    self.predefined_reset_ground_zero_torque_until_time[ids] = self.step_up_observer.passive_duration(ids)

        if self.terrain_objectives is not None:
            self._reset_v9_terrain(env_ids)
        if self.scan is not None:
            self.scan.reset(env_ids)

    def _update_ground_recovery_friction(self, env_ids):
        from wheelleg.curriculum.step_up import GROUND_RECOVERY, ground_recovery_wheel_friction

        materials, shapes, baseline, previous = self._step_up_wheel_materials
        ground = self.task_schedule.step_up_practice[env_ids] == GROUND_RECOVERY
        changed = ground != previous[env_ids]
        ids = env_ids[changed].cpu()
        if len(ids):
            multiplier = self.step_up_observer.ground_sequence["wheel_contact_friction_multiplier"]
            materials[ids[:, None], shapes, :2] = ground_recovery_wheel_friction(
                baseline[ids], ground[changed].cpu(), multiplier)
            self.robot.root_physx_view.set_material_properties(materials, ids)
            previous[env_ids] = ground

    def verify_ground_recovery_friction(self):
        from wheelleg.curriculum.step_up import GROUND_RECOVERY, ground_recovery_wheel_friction

        _, shapes, baseline, previous = self._step_up_wheel_materials
        ground = (self.task_schedule.step_up_practice == GROUND_RECOVERY).cpu()
        multiplier = self.step_up_observer.ground_sequence["wheel_contact_friction_multiplier"]
        expected = ground_recovery_wheel_friction(baseline, ground, multiplier)
        actual = self.robot.root_physx_view.get_material_properties()[:, shapes, :2]
        if not torch.equal(ground, previous.cpu()) or not torch.allclose(actual, expected, atol=1.e-6, rtol=0.):
            raise ValueError("Native wheel friction differs from the ground recovery contract")
        return dict(multiplier=multiplier, ground_lanes=int(ground.sum()), other_lanes=int((~ground).sum()),
                    ground_range=None if not ground.any() else [float(actual[ground].min()), float(actual[ground].max())],
                    verified=True)

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        self._mixed_commands()
        if self.motion_history is not None:
            self.motion_history.reset(env_ids)
        if self.oscillation is not None:
            self.oscillation.reset(env_ids)
        if self.body_ringing is not None:
            self.body_ringing.reset(env_ids)
        if self.roll_damping is not None:
            self.roll_damping.reset(env_ids)
        if self.wheel_stillness is not None:
            self.wheel_stillness.reset(env_ids)
        if self.cornering is not None:
            self.cornering.reset(env_ids)
        if self.flat_position_hold is not None:
            self.flat_position_hold.reset(env_ids)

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

    def sample_action_smoothness(self, gate):
        data = self.robot.data
        force_z = self.contact_sensor.data.net_forces_w[:, self._mixed_sensor_wheel_index, 2]
        return gate.sample(self.command, self.height_cmd, data.root_lin_vel_b[:, :2],
            data.root_lin_vel_w[:, 2], data.root_ang_vel_b[:, 2], data.projected_gravity_b[:, 2], force_z)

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

    def _postprocess_reward_terms(self, terms):
        terms = super()._postprocess_reward_terms(terms)
        if self.oscillation is not None:
            terms.update(self.oscillation.reward_terms())
        if self.body_ringing is not None:
            terms.update(self.body_ringing.reward_terms())
        if self.roll_damping is not None:
            terms.update(self.roll_damping.reward_terms())
        if self.wheel_stillness is not None:
            terms.update(self.wheel_stillness.reward_terms())
        if (spin_cfg := (self.cfg.port_mixed_spec or {}).get("spin_curriculum")) is not None:
            if "track_ang_vel_z_square" in terms:
                terms["track_ang_vel_z_square"] = terms["track_ang_vel_z_square"].clamp_max(
                    spin_cfg["ang_vel_z_square_clamp"])
        if getattr(self.cfg,"port_motion",None) is not None:
            from wheelleg.rewards.motion import replace_motion_terms, stationary_command_mask
            speed,eligible,facing = self._motion_state()
            stationary = None
            if self._zero_speed_tracking_lanes is not None:
                stationary = stationary_command_mask(self.command, self._zero_speed_tracking_lanes)
            terms = replace_motion_terms(terms,self.command[:,0],speed,eligible,self.cfg.port_motion,
                                         stationary=stationary)
            if facing is not None:
                terms["motion_tracking"] = terms["motion_tracking"]*facing
        if not self._mixed_enabled() or self._mixed_interval_age is None:
            return terms
        age = self._mixed_interval_age
        ref = self.task_schedule.reference(age)
        if self.flat_position_hold is not None:
            from wheelleg.rewards.terrain import level_costs, roll_pitch_deg
            level = self.cfg.port_mixed_spec["level"]
            roll, pitch = roll_pitch_deg(self.robot.data.projected_gravity_b)
            terms.update(level_costs(roll, pitch, level, age >= level["reset_grace_s"]))
            terms.update(self.flat_position_hold.reward_terms())
        transient = ref["active"].float()
        height_transient = transient
        if self.step_up_observer is not None:
            step = self.step_up_observer
            height_transient = torch.maximum(height_transient, step.height_transition_weight)
            transient = torch.maximum(transient, step.transition_weight)
            scale = 1.-(1.-step.c["transition_longitudinal_scale"])*step.transition_weight
            # The chassis can rock or translate during ground recovery. Restore
            # ordinary stillness and speed tracking as the wheels take load.
            for name in ("motion_tracking", "motion_error", "track_lin_vel_xy", "track_lin_vel_xy_square",
                         "stand_still_lin_vel"):
                if name in terms:
                    terms[name] = terms[name]*scale
            if "undesired_contact" in terms:
                allowed = step.lanes()
                forces = self.contact_sensor.data.net_forces_w_history[:, :, self._step_up_other_undesired_ids]
                threshold = float(getattr(self.cfg, "undesired_contact_force_threshold", 5.))
                contact = (forces.norm(dim=-1) > threshold).any(dim=(1, 2))
                terms["undesired_contact"] = torch.where(allowed, contact, terms["undesired_contact"])
        for name in self.cfg.port_mixed_spec["reward_policy"]["suppressed_during_jump_request"]:
            if name in terms:
                blend = height_transient if name.startswith("track_height_") else transient
                terms[name] = terms[name]*(1.-blend)
        for name, scale in self.cfg.port_mixed_spec["reward_policy"].get("jump_request_cost_scales", {}).items():
            if name in terms:
                terms[name] = terms[name]*(1.-(1.-scale)*transient)
        sequence = self.jump_observer.sequence
        if sequence is not None and "joint_torque" in terms:
            terms["joint_torque"] = terms["joint_torque"]*torch.where(sequence.push,
                sequence.spec["push_torque_cost_fraction"], 1.)
        if (sequence is not None and sequence.course is not None
                and sequence.course.guards is not None):
            h_scale = float(sequence.course.guards["push_horizontal_tracking_scale"])
            in_push_or_flight = (
                sequence.course.lane
                & (sequence.push | (ref["push"] & ~self.jump_observer.landed)
                   | (self.jump_observer.flown & ~self.jump_observer.landed))
            )
            for name in ("track_lin_vel_xy", "track_lin_vel_xy_square"):
                if name in terms:
                    terms[name] = terms[name] * torch.where(in_push_or_flight, h_scale, 1.)
            for name, scale in self.cfg.port_mixed_spec["reward_policy"].get("jump_push_flight_scales", {}).items():
                if name in terms:
                    terms[name] = terms[name] * torch.where(in_push_or_flight, float(scale), 1.)
            in_push = (
                sequence.course.lane & ref["requested"] & ref["active"]
                & ~self.jump_observer.flown & (ref["push"] | sequence.push)
            )
            for name, scale in self.cfg.port_mixed_spec["reward_policy"].get("jump_push_cost_scales", {}).items():
                if name in terms:
                    terms[name] = terms[name] * torch.where(in_push, float(scale), 1.)
        if fast := self.cfg.port_mixed_spec.get("fast_forward_jump"):
            speed, _, _ = self._motion_state()
            target = self.task_schedule.fast_jump_vx
            error = (speed-target)/fast["tracking_width_m_s"]
            terms["fast_jump_speed_error"] = (target > 0.)*ref["requested"]*ref["active"]*(
                torch.sqrt(1.+error.square())-1.)
        relative = self.robot.data.body_pos_w[:, self._wheel_link_idx]-self.robot.data.root_pos_w[:, None, :]
        inverse = self.robot.data.root_quat_w.clone()
        wheel_body = quat_apply_inverse(inverse[:, None, :].expand(-1, 2, -1), relative)
        height = self.robot.data.root_pos_w[:, 2]-self.terrain.env_origins[:, 2]
        if self.platform_observer is not None or self.terrain_objectives is not None:
            xy, bottom = self._wheel_geometry()
            height = height-self.task_schedule.support_height(xy).mean(-1)
        terms.update(self.jump_observer.reward_terms(age, height,
            self.robot.data.root_lin_vel_w[:, 2], wheel_body, self.step_dt))
        if sequence is not None and sequence.course is not None:
            terms["jump_intent_cost"] = sequence.course.intent_penalty(
                self.jump_observer, self.leg_actions[:, self._leg_target_index],
                self.robot.data.joint_pos[:, self._native_leg_index])
        if self.platform_observer is not None:
            terms.update(self.platform_observer.reward_terms(age, xy, bottom, self.step_dt))
        if self.step_up_observer is not None:
            terms.update(self.step_up_observer.reward_terms(self.step_dt))
        if self.terrain_objectives is not None:
            win = self.terrain_objectives.step_down.interval_window
            for name in self.cfg.port_mixed_spec["step_down"]["suppressed_during_window"]:
                if name in terms:
                    terms[name] = terms[name]*(~win)
            terms.update(self.terrain_objectives.reward_terms(age,self.step_dt))
            bump_cfg = self.cfg.port_mixed_spec.get("bump")
            if self.terrain_objectives.bump is not None and bump_cfg:
                bump_win = self.terrain_objectives.bump.interval_window
                for name in bump_cfg.get("suppressed_during_window", ()):
                    if name in terms:
                        terms[name] = terms[name]*(~bump_win)
                for name, scale in bump_cfg.get("scaled_during_window", {}).items():
                    if name in terms:
                        terms[name] = terms[name]*torch.where(bump_win, float(scale), 1.)
        if (j_lvl := self.cfg.port_mixed_spec["reward_policy"].get("jump_level_suppression")) is not None:
            grace_s = float(j_lvl.get("contact_grace_s", 1.0))
            j_lane = self.task_schedule.mask("jump")
            j_active = j_lane & ref["requested"] & ref["active"]
            if sequence is not None and "contact_age" in sequence.values:
                in_jump_lvl = j_active | (
                    j_lane & self.jump_observer.landed
                    & (self.jump_observer.landing_buffer_active | (sequence.values["contact_age"] <= grace_s))
                )
            else:
                in_jump_lvl = j_active | (
                    j_lane & self.jump_observer.landed & self.jump_observer.landing_buffer_active
                )
            for name in ("level_pitch", "level_roll"):
                if name in terms:
                    terms[name] = terms[name] * (~in_jump_lvl)
        if (stab_cfg := self.cfg.port_mixed_spec.get("stability_rewards")) is not None:
            from wheelleg.rewards.stability import stability_reward_terms
            from wheelleg.rewards.terrain import roll_pitch_deg
            _, pitch_deg = roll_pitch_deg(self.robot.data.projected_gravity_b)
            s = self.task_schedule
            step_win = self.terrain_objectives.step_down.interval_window if self.terrain_objectives is not None else None
            terms.update(stability_reward_terms(
                stab_cfg,
                age=age,
                command=self.command,
                body_omega=self.robot.data.root_ang_vel_b,
                pitch_deg=pitch_deg,
                stand_or_height_mask=s.mask("stand") | s.mask("height"),
                spin_mask=s.mask("spin"),
                jump_push_flight_mask=s.mask("jump") & ref["requested"] & ref["active"] & ~self.jump_observer.landed,
                jump_active_mask=ref["active"],
                step_down_window_mask=step_win,
            ))
        if self.cornering is not None:
            from wheelleg.rewards.cornering import replace_level_terms
            replace_level_terms(terms, self.cornering, self.robot.data.projected_gravity_b,
                self.command, self.cfg, self.cfg.port_mixed_spec["level"])
            terms.update(self.cornering.reward_terms(self.cfg.decimation//self.feedback_substeps))
            if self.cornering.bank:
                terms.update(self.cornering.motion_terms(height, self.robot.data.projected_gravity_b,
                                                        self.robot.data.root_ang_vel_b))
        if self.step_up_observer is not None:
            self.step_up_observer.adjust_posture_terms(terms, self.robot.data.root_ang_vel_b[:, 1])
        if self.task_schedule.spin_course is not None:
            self.task_schedule.spin_course.shape(terms, self.command[:, 2],
                self.robot.data.root_ang_vel_b[:, 2], self.terrain_objectives, height, self.height_cmd)
        if self.cfg.port_mixed_spec.get("bump", {}).get("mastery"):
            from wheelleg.rewards.bump_observer import relax_wheel_costs
            terrain = self.terrain_objectives
            jump = self.jump_observer
            airborne = jump.flown & ~jump.landed
            transfer = terrain.step_down.interval_window & ~terrain.step_down.landed
            rapid = ref["push"] | airborne | jump.landing_buffer_active | transfer | (self._rapid_remaining > 1.e-6)
            relax_wheel_costs(terms, terrain.bump, rapid)
        return terms

    def _get_rewards(self):
        rewards = super()._get_rewards()
        if self.oscillation is not None:
            self.oscillation.record(~self._numerical_safety_reset_buf, self.task_schedule.mask("stand"))
        if self.body_ringing is not None:
            self.body_ringing.record(~self._numerical_safety_reset_buf)
        if self.roll_damping is not None:
            self.roll_damping.record(~self._numerical_safety_reset_buf)
        if self.wheel_stillness is not None:
            self.wheel_stillness.record(~self._numerical_safety_reset_buf)
        if self.cornering is not None:
            self.cornering.record(~self._numerical_safety_reset_buf)
        if getattr(self.cfg,"port_motion",None) is not None:
            from wheelleg.rewards.motion import motion_statistics
            speed,eligible,_ = self._motion_state()
            eligible &= ~self._numerical_safety_reset_buf
            sign = self._wheel_forward_sign
            scale = self.cfg.port_mixed_spec["jump"]["wheel_radius_m"]
            target = (self.wheel_actions[:, self._wheel_target_index]*sign).mean(-1)*scale
            measured = (self.robot.data.joint_vel[:, self._native_wheel_index]*sign).mean(-1)*scale
            self.extras.setdefault("log",{}).update(motion_statistics(self.command[:,0],speed,
                self.height_cmd,eligible,target,measured))
        if self._mixed_enabled():
            logs = self.extras.setdefault("log", {})
            if self.terrain_objectives is not None:
                from wheelleg.eval.diagnostics import grouped_sum
                schedule = self.task_schedule
                if schedule.spin_course is not None:
                    self.cornering.motion_log(logs)
                    schedule.spin_course.log(logs, self.command[:, 2], self.robot.data.root_ang_vel_b[:, 2],
                        self.terrain_objectives, rewards, self.reset_terminated)
                    if self.scan is not None:
                        self.scan.log(logs)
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
                    logs["Mixed/"+name+"/paid_reward_mean_per_step"] = masked_mean(rewards, mask)
                    logs["Mixed/"+name+"/paid_reward_rms_per_step"] = masked_mean(rewards.square(), mask).sqrt()
            if "spin_curriculum" in self.cfg.port_mixed_spec:
                spin = self.task_schedule.mask("spin") & ~self._numerical_safety_reset_buf
                count = spin.sum().clamp_min(1)
                command = self.command[:, 2]
                actual = self.robot.data.root_ang_vel_b[:, 2]
                for key, value in (("command_abs", command.abs()), ("actual_along_command", actual * command.sign()),
                                   ("error_abs", (actual - command).abs())):
                    logs["Mixed/spin/" + key + "_mean_rpm"] = (
                        torch.where(spin, value, 0.).sum() / count * (30. / torch.pi))
            for name in reward_names(self.cfg.port_mixed_spec):
                logs["Mixed/reward/"+name+"_mean_per_step"] = self._last_reward_terms[name].mean()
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
            logs["Mixed/active_jump/height_command_mean_m"] = masked_mean(self.height_cmd, jump)
            logs["Mixed/active_jump/root_height_mean_m"] = masked_mean(self.robot.data.root_pos_w[:, 2]-self.terrain.env_origins[:, 2], jump)
            logs["Mixed/active_jump/upward_velocity_mean_m_s"] = masked_mean(self.robot.data.root_lin_vel_w[:, 2], jump)
            logs["Mixed/active_jump/leg_motor_abs_mean_Nm"] = masked_mean(self.motor_effort[:, self._leg_output_index].abs(), jump)
            if self.task_schedule.standup_active is not None:
                st_mask = self.task_schedule.standup_active & ~self._numerical_safety_reset_buf
                st_h = self.robot.data.root_pos_w[:, 2] - self.terrain.env_origins[:, 2]
                logs["StandupReset/active_envs"] = st_mask.sum().float()
                logs["StandupReset/height_error_mean_m"] = masked_mean((st_h - self.height_cmd).abs(), st_mask)
            bad_gap = self.constraint_gaps().amax(-1) > .003
            logs["Port/constraint_gap_over_3mm_env_fraction"] = bad_gap.float().mean()
            if self.terrain_objectives is not None:
                fractions = grouped_sum(self.task_schedule.role,bad_gap.float(),len(self.task_schedule.tasks))[:,0]/self.task_schedule.task_counts
                for i,task in enumerate(self.task_schedule.tasks):
                    logs["Mixed/"+task+"/constraint_gap_over_3mm_env_fraction"] = fractions[i]
            else:
                for task in self.task_schedule.tasks:
                    logs["Mixed/"+task+"/constraint_gap_over_3mm_env_fraction"] = (
                        masked_mean(bad_gap.float(), self.task_schedule.mask(task)))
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
                        logs["JumpSequence/"+task+"/paid_"+name+"_mean_per_step"] = masked_mean(self._last_reward_terms[name], mask)
                for stage in ("tuck", "extension"):
                    j = self.cfg.port_mixed_spec["jump"]
                    paid = getattr(self.jump_observer, "last_air_"+stage)*j["dense_scale"]*2*j["air_"+stage+"_scale"]*self.step_dt
                    for task in sequence.totals:
                        logs["JumpSequence/"+task+"/paid_air_"+stage+"_mean_per_step"] = masked_mean(paid, self.task_schedule.mask(task))
        return rewards

    def _log_arcs_and_platforms(self, logs):
        s = self.task_schedule
        if self.cfg.port_mixed_spec.get("arc_commands"):
            arc = ((s.mask("forward") | s.mask("reverse") | s.mask("dash"))
                   & (self.command[:, 0].abs() > .2) & (self.command[:, 2].abs() > .1))
            logs["Mixed/arc/envs"] = arc.sum().float()
            velocity = self.robot.data.root_lin_vel_b
            count = arc.sum().clamp_min(1)
            yaw_error = (self.robot.data.root_ang_vel_b[:, 2]-self.command[:, 2]).abs()
            vx_error = (velocity[:, 0]-self.command[:, 0]).abs()
            logs["Mixed/arc/yaw_error_abs_mean_rad_s"] = yaw_error.masked_fill(~arc, 0.).sum()/count
            logs["Mixed/arc/vx_error_abs_mean_m_s"] = vx_error.masked_fill(~arc, 0.).sum()/count
        o = self.platform_observer
        if self.step_up_observer is not None:
            step = self.step_up_observer
            self._step_up_step_log = step.metrics()
            self._step_up_step_log.update(step.reward_metrics(self._last_reward_terms,
                self._mixed_interval_age, self._numerical_safety_reset_buf))
            self._step_up_step_log["StepUp/passive_settle_env_count"] = (~self._step_up_learning_mask).sum().float()
            self._step_up_step_log["StepUp/unlocked_height_m"] = torch.tensor(float(s.height_limit), device=self.device)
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
        logs["Mixed/platform/edge_clearance_mean_m"] = (o.min_clearance.masked_fill(~done, 0.).sum()/done.sum().clamp_min(1))
