"""Direct locomotion resets for the mixed task."""

from __future__ import annotations

import torch

from wheelleg.curriculum.mixed import DRIVE_OFF


class LocomotionResets:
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
            root[:, 2] = self.terrain.env_origins[ids, 2] - minimum + 0.002
            if schedule.spec["jump"].get("pre_jump_reset_to_height"):
                jump_local = schedule.mask("jump")[ids]
                if jump_local.any():
                    target_h = schedule.pre_jump_height[ids[jump_local]][:, None]
                    reach = target_h + self._mixed_hip_z - self._mixed_wheel_radius
                    q[jump_local] = self.reset_lookup.sample(reach, torch.zeros_like(reach))
                    root[jump_local, 2] = (
                        self.terrain.env_origins[ids[jump_local], 2] + target_h[:, 0] + 0.002
                    )
            root[:, 2] += schedule.drop[ids] * schedule.mask("airborne")[ids]
            root[:, 7:] = 0.0
            self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), None, ids)
            self.robot.write_root_state_to_sim(root, ids)
            self.predefined_reset_ground_zero_torque_until_time[ids] = 0.0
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
                root[:, 4] = 0.0
                root[:, 5] = half.sin()
                root[:, 6] = 0.0
                minimum = self.collision_support.ground_minimum_z(
                    q,
                    root[:, 3:7],
                    self._mixed_wheel_offset,
                    self._mixed_wheel_axis,
                    self._mixed_wheel_radius,
                    self._mixed_wheel_half_length,
                )
                root[:, 2] = self.terrain.env_origins[standup_ids, 2] - minimum + 0.002
                root[:, 7:] = 0.0
                dq = (
                    torch.zeros_like(q)
                    if lcr.get("zero_initial_velocity", True)
                    else self.robot.data.joint_vel[standup_ids]
                )
                self.robot.write_joint_state_to_sim(q, dq, None, standup_ids)
                self.robot.write_root_state_to_sim(root, standup_ids)
                self.predefined_reset_ground_zero_torque_until_time[standup_ids] = 0.0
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
                lift = torch.where(schedule.mode[ids] == DRIVE_OFF, schedule.rise[ids], 0.0)
                root[:, 2] = self.terrain.env_origins[ids, 2] - minimum + 0.002 + lift
                if self.step_up_observer is not None:
                    from wheelleg.curriculum.step_up import FULL_ASCENT, GROUND_RECOVERY, recovery_reset_pose

                    platform = schedule.spec["platform"]
                    practice = schedule.step_up_practice[ids] != FULL_ASCENT
                    full_ids = ids[~practice]
                    if len(full_ids):
                        # Start on the closed-chain standing branch at the commanded height.
                        high = platform["step_up"]["high_stance_height_m"]
                        reach = (high + self._step_up_hip_z - self._mixed_wheel_radius).expand(
                            len(full_ids), -1
                        )
                        q[~practice] = self.reset_lookup.sample(reach, torch.zeros_like(reach))
                        root[~practice, 2] = self.terrain.env_origins[full_ids, 2] + high + 0.002
                    practice_ids = ids[practice]
                    if len(practice_ids):
                        past_edge = schedule.start_x[practice_ids] - platform["near_edge_x_m"]
                        rise = schedule.rise[practice_ids].masked_fill(
                            schedule.step_up_practice[practice_ids] == GROUND_RECOVERY, 0.0
                        )
                        pose, height = recovery_reset_pose(
                            self.reset_lookup,
                            self.collision_support,
                            platform,
                            past_edge,
                            rise,
                            schedule.practice_leg_reach[practice_ids],
                            schedule.practice_wheel_gap[practice_ids],
                            self._step_up_hip_z,
                            self._mixed_wheel_radius,
                        )
                        q[practice] = pose
                        root[practice, 2] = self.terrain.env_origins[practice_ids, 2] + height
                        root[practice, 3:7] = root.new_tensor((1.0, 0.0, 0.0, 0.0))
                root[:, 7:] = 0.0
                self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), None, ids)
                self.robot.write_root_state_to_sim(root, ids)
                self.predefined_reset_ground_zero_torque_until_time[ids] = 0.0
                if self.step_up_observer is not None:
                    self.predefined_reset_ground_zero_torque_until_time[ids] = (
                        self.step_up_observer.passive_duration(ids)
                    )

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
                baseline[ids], ground[changed].cpu(), multiplier
            )
            self.robot.root_physx_view.set_material_properties(materials, ids)
            previous[env_ids] = ground

    def verify_ground_recovery_friction(self):
        from wheelleg.curriculum.step_up import GROUND_RECOVERY, ground_recovery_wheel_friction

        _, shapes, baseline, previous = self._step_up_wheel_materials
        ground = (self.task_schedule.step_up_practice == GROUND_RECOVERY).cpu()
        multiplier = self.step_up_observer.ground_sequence["wheel_contact_friction_multiplier"]
        expected = ground_recovery_wheel_friction(baseline, ground, multiplier)
        actual = self.robot.root_physx_view.get_material_properties()[:, shapes, :2]
        if not torch.equal(ground, previous.cpu()) or not torch.allclose(
            actual, expected, atol=1.0e-6, rtol=0.0
        ):
            raise ValueError("Native wheel friction differs from the ground recovery contract")
        return dict(
            multiplier=multiplier,
            ground_lanes=int(ground.sum()),
            other_lanes=int((~ground).sum()),
            ground_range=None
            if not ground.any()
            else [float(actual[ground].min()), float(actual[ground].max())],
            verified=True,
        )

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
