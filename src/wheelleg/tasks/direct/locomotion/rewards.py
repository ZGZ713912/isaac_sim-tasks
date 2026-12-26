"""Direct locomotion rewards for the mixed task."""

from __future__ import annotations

import torch
from isaaclab.utils.math import quat_apply_inverse

from wheelleg.curriculum.mixed import DRIVE_OFF, FLAT, OVER, reward_names
from wheelleg.eval.diagnostics import masked_mean


class LocomotionRewards:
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
                    spin_cfg["ang_vel_z_square_clamp"]
                )
        if getattr(self.cfg, "port_motion", None) is not None:
            from wheelleg.rewards.motion import replace_motion_terms, stationary_command_mask

            speed, eligible, facing = self._motion_state()
            stationary = None
            if self._zero_speed_tracking_lanes is not None:
                stationary = stationary_command_mask(self.command, self._zero_speed_tracking_lanes)
            terms = replace_motion_terms(
                terms, self.command[:, 0], speed, eligible, self.cfg.port_motion, stationary=stationary
            )
            if facing is not None:
                terms["motion_tracking"] = terms["motion_tracking"] * facing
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
            scale = 1.0 - (1.0 - step.c["transition_longitudinal_scale"]) * step.transition_weight
            # The chassis can rock or translate during ground recovery. Restore
            # ordinary stillness and speed tracking as the wheels take load.
            for name in (
                "motion_tracking",
                "motion_error",
                "track_lin_vel_xy",
                "track_lin_vel_xy_square",
                "stand_still_lin_vel",
            ):
                if name in terms:
                    terms[name] = terms[name] * scale
            if "undesired_contact" in terms:
                allowed = step.lanes()
                forces = self.contact_sensor.data.net_forces_w_history[
                    :, :, self._step_up_other_undesired_ids
                ]
                threshold = float(getattr(self.cfg, "undesired_contact_force_threshold", 5.0))
                contact = (forces.norm(dim=-1) > threshold).any(dim=(1, 2))
                terms["undesired_contact"] = torch.where(allowed, contact, terms["undesired_contact"])
        for name in self.cfg.port_mixed_spec["reward_policy"]["suppressed_during_jump_request"]:
            if name in terms:
                blend = height_transient if name.startswith("track_height_") else transient
                terms[name] = terms[name] * (1.0 - blend)
        for name, scale in (
            self.cfg.port_mixed_spec["reward_policy"].get("jump_request_cost_scales", {}).items()
        ):
            if name in terms:
                terms[name] = terms[name] * (1.0 - (1.0 - scale) * transient)
        sequence = self.jump_observer.sequence
        if sequence is not None and "joint_torque" in terms:
            terms["joint_torque"] = terms["joint_torque"] * torch.where(
                sequence.push, sequence.spec["push_torque_cost_fraction"], 1.0
            )
        if sequence is not None and sequence.course is not None and sequence.course.guards is not None:
            h_scale = float(sequence.course.guards["push_horizontal_tracking_scale"])
            in_push_or_flight = sequence.course.lane & (
                sequence.push
                | (ref["push"] & ~self.jump_observer.landed)
                | (self.jump_observer.flown & ~self.jump_observer.landed)
            )
            for name in ("track_lin_vel_xy", "track_lin_vel_xy_square"):
                if name in terms:
                    terms[name] = terms[name] * torch.where(in_push_or_flight, h_scale, 1.0)
            for name, scale in (
                self.cfg.port_mixed_spec["reward_policy"].get("jump_push_flight_scales", {}).items()
            ):
                if name in terms:
                    terms[name] = terms[name] * torch.where(in_push_or_flight, float(scale), 1.0)
            in_push = (
                sequence.course.lane
                & ref["requested"]
                & ref["active"]
                & ~self.jump_observer.flown
                & (ref["push"] | sequence.push)
            )
            for name, scale in (
                self.cfg.port_mixed_spec["reward_policy"].get("jump_push_cost_scales", {}).items()
            ):
                if name in terms:
                    terms[name] = terms[name] * torch.where(in_push, float(scale), 1.0)
        if fast := self.cfg.port_mixed_spec.get("fast_forward_jump"):
            speed, _, _ = self._motion_state()
            target = self.task_schedule.fast_jump_vx
            error = (speed - target) / fast["tracking_width_m_s"]
            terms["fast_jump_speed_error"] = (
                (target > 0.0) * ref["requested"] * ref["active"] * (torch.sqrt(1.0 + error.square()) - 1.0)
            )
        relative = (
            self.robot.data.body_pos_w[:, self._wheel_link_idx] - self.robot.data.root_pos_w[:, None, :]
        )
        inverse = self.robot.data.root_quat_w.clone()
        wheel_body = quat_apply_inverse(inverse[:, None, :].expand(-1, 2, -1), relative)
        height = self.robot.data.root_pos_w[:, 2] - self.terrain.env_origins[:, 2]
        if self.platform_observer is not None or self.terrain_objectives is not None:
            xy, bottom = self._wheel_geometry()
            height = height - self.task_schedule.support_height(xy).mean(-1)
        terms.update(
            self.jump_observer.reward_terms(
                age, height, self.robot.data.root_lin_vel_w[:, 2], wheel_body, self.step_dt
            )
        )
        if sequence is not None and sequence.course is not None:
            terms["jump_intent_cost"] = sequence.course.intent_penalty(
                self.jump_observer,
                self.leg_actions[:, self._leg_target_index],
                self.robot.data.joint_pos[:, self._native_leg_index],
            )
        if self.platform_observer is not None:
            terms.update(self.platform_observer.reward_terms(age, xy, bottom, self.step_dt))
        if self.step_up_observer is not None:
            terms.update(self.step_up_observer.reward_terms(self.step_dt))
        if self.terrain_objectives is not None:
            win = self.terrain_objectives.step_down.interval_window
            for name in self.cfg.port_mixed_spec["step_down"]["suppressed_during_window"]:
                if name in terms:
                    terms[name] = terms[name] * (~win)
            terms.update(self.terrain_objectives.reward_terms(age, self.step_dt))
            bump_cfg = self.cfg.port_mixed_spec.get("bump")
            if self.terrain_objectives.bump is not None and bump_cfg:
                bump_win = self.terrain_objectives.bump.interval_window
                for name in bump_cfg.get("suppressed_during_window", ()):
                    if name in terms:
                        terms[name] = terms[name] * (~bump_win)
                for name, scale in bump_cfg.get("scaled_during_window", {}).items():
                    if name in terms:
                        terms[name] = terms[name] * torch.where(bump_win, float(scale), 1.0)
        if (j_lvl := self.cfg.port_mixed_spec["reward_policy"].get("jump_level_suppression")) is not None:
            grace_s = float(j_lvl.get("contact_grace_s", 1.0))
            j_lane = self.task_schedule.mask("jump")
            j_active = j_lane & ref["requested"] & ref["active"]
            if sequence is not None and "contact_age" in sequence.values:
                in_jump_lvl = j_active | (
                    j_lane
                    & self.jump_observer.landed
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
            step_win = (
                self.terrain_objectives.step_down.interval_window
                if self.terrain_objectives is not None
                else None
            )
            terms.update(
                stability_reward_terms(
                    stab_cfg,
                    age=age,
                    command=self.command,
                    body_omega=self.robot.data.root_ang_vel_b,
                    pitch_deg=pitch_deg,
                    stand_or_height_mask=s.mask("stand") | s.mask("height"),
                    spin_mask=s.mask("spin"),
                    jump_push_flight_mask=s.mask("jump")
                    & ref["requested"]
                    & ref["active"]
                    & ~self.jump_observer.landed,
                    jump_active_mask=ref["active"],
                    step_down_window_mask=step_win,
                )
            )
        if self.cornering is not None:
            from wheelleg.rewards.cornering import replace_level_terms

            replace_level_terms(
                terms,
                self.cornering,
                self.robot.data.projected_gravity_b,
                self.command,
                self.cfg,
                self.cfg.port_mixed_spec["level"],
            )
            terms.update(self.cornering.reward_terms(self.cfg.decimation // self.feedback_substeps))
            if self.cornering.bank:
                terms.update(
                    self.cornering.motion_terms(
                        height, self.robot.data.projected_gravity_b, self.robot.data.root_ang_vel_b
                    )
                )
        if self.step_up_observer is not None:
            self.step_up_observer.adjust_posture_terms(terms, self.robot.data.root_ang_vel_b[:, 1])
        if self.task_schedule.spin_course is not None:
            self.task_schedule.spin_course.shape(
                terms,
                self.command[:, 2],
                self.robot.data.root_ang_vel_b[:, 2],
                self.terrain_objectives,
                height,
                self.height_cmd,
            )
        if self.cfg.port_mixed_spec.get("bump", {}).get("mastery"):
            from wheelleg.rewards.bump_observer import relax_wheel_costs

            terrain = self.terrain_objectives
            jump = self.jump_observer
            airborne = jump.flown & ~jump.landed
            transfer = terrain.step_down.interval_window & ~terrain.step_down.landed
            rapid = (
                ref["push"]
                | airborne
                | jump.landing_buffer_active
                | transfer
                | (self._rapid_remaining > 1.0e-6)
            )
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
        if getattr(self.cfg, "port_motion", None) is not None:
            from wheelleg.rewards.motion import motion_statistics

            speed, eligible, _ = self._motion_state()
            eligible &= ~self._numerical_safety_reset_buf
            sign = self._wheel_forward_sign
            scale = self.cfg.port_mixed_spec["jump"]["wheel_radius_m"]
            target = (self.wheel_actions[:, self._wheel_target_index] * sign).mean(-1) * scale
            measured = (self.robot.data.joint_vel[:, self._native_wheel_index] * sign).mean(-1) * scale
            self.extras.setdefault("log", {}).update(
                motion_statistics(self.command[:, 0], speed, self.height_cmd, eligible, target, measured)
            )
        if self._mixed_enabled():
            logs = self.extras.setdefault("log", {})
            if self.terrain_objectives is not None:
                from wheelleg.eval.diagnostics import grouped_sum

                schedule = self.task_schedule
                if schedule.spin_course is not None:
                    self.cornering.motion_log(logs)
                    schedule.spin_course.log(
                        logs,
                        self.command[:, 2],
                        self.robot.data.root_ang_vel_b[:, 2],
                        self.terrain_objectives,
                        rewards,
                        self.reset_terminated,
                    )
                    if self.scan is not None:
                        self.scan.log(logs)
                counts = schedule.task_counts
                rows = grouped_sum(
                    schedule.role,
                    torch.stack((rewards, rewards.square(), (~self._numerical_safety_reset_buf).float()), -1),
                    len(schedule.tasks),
                )
                means = rows / counts[:, None]
                rms = means[:, 1].sqrt()
                for i, name in enumerate(schedule.tasks):
                    logs["Mixed/" + name + "/allocated_envs"] = counts[i]
                    logs["Mixed/" + name + "/finite_physics_samples_per_step"] = rows[i, 2]
                    logs["Mixed/" + name + "/paid_reward_mean_per_step"] = means[i, 0]
                    logs["Mixed/" + name + "/paid_reward_rms_per_step"] = rms[i]
            else:
                for name in self.task_schedule.tasks:
                    mask = self.task_schedule.mask(name)
                    valid = mask & ~self._numerical_safety_reset_buf
                    logs["Mixed/" + name + "/allocated_envs"] = mask.sum().float()
                    logs["Mixed/" + name + "/finite_physics_samples_per_step"] = valid.sum().float()
                    logs["Mixed/" + name + "/paid_reward_mean_per_step"] = masked_mean(rewards, mask)
                    logs["Mixed/" + name + "/paid_reward_rms_per_step"] = masked_mean(
                        rewards.square(), mask
                    ).sqrt()
            if "spin_curriculum" in self.cfg.port_mixed_spec:
                spin = self.task_schedule.mask("spin") & ~self._numerical_safety_reset_buf
                count = spin.sum().clamp_min(1)
                command = self.command[:, 2]
                actual = self.robot.data.root_ang_vel_b[:, 2]
                for key, value in (
                    ("command_abs", command.abs()),
                    ("actual_along_command", actual * command.sign()),
                    ("error_abs", (actual - command).abs()),
                ):
                    logs["Mixed/spin/" + key + "_mean_rpm"] = (
                        torch.where(spin, value, 0.0).sum() / count * (30.0 / torch.pi)
                    )
            for name in reward_names(self.cfg.port_mixed_spec):
                logs["Mixed/reward/" + name + "_mean_per_step"] = self._last_reward_terms[name].mean()
            for name in ("air_alignment", "air_tuck", "air_extension"):
                logs["Mixed/reward/jump_" + name + "_mean_per_step"] = getattr(
                    self.jump_observer, "last_" + name
                ).mean()
            for name in ("landing_buffer_height", "landing_buffer_velocity"):
                logs["Mixed/reward/jump_" + name + "_mean_per_step"] = getattr(
                    self.jump_observer, "last_" + name
                ).mean()
            for name in ("liftoff_event", "landing_event", "success_event", "timeout_event"):
                logs["Mixed/jump/" + name + "_count_per_step"] = (
                    getattr(self.jump_observer, name).sum().float()
                )
                for task in ("jump", "airborne"):
                    logs["Mixed/physical/" + task + "/" + name + "_count_per_step"] = (
                        (getattr(self.jump_observer, name) & self.task_schedule.mask(task)).sum().float()
                    )
            logs["Mixed/jump/request_active_envs"] = (
                self.task_schedule.reference(self._mixed_age())["active"].sum().float()
            )
            logs["Mixed/jump/force_peak_bodyweights"] = (
                self.jump_observer.force_peak / self.jump_observer.weight
            ).max()
            logs["Mixed/jump/tuck_seen_count_per_step"] = self.jump_observer.tuck_seen.sum().float()
            logs["Mixed/jump/max_bilateral_tuck_delta_mean_m"] = (
                self.jump_observer.max_bilateral_tuck_delta.mean()
            )
            logs["Mixed/jump/landing_buffer_active_envs"] = (
                self.jump_observer.landing_buffer_active.sum().float()
            )
            logs["Mixed/jump/landing_buffer_used_envs"] = self.jump_observer.landing_buffer_used.sum().float()
            logs["Mixed/jump/apex_seen_envs"] = self.jump_observer.apex_seen.sum().float()
            logs["Mixed/jump/extension_phase_envs"] = self.jump_observer.extension_started.sum().float()
            jump = self.task_schedule.mask("jump")
            ref = self.task_schedule.reference(self._mixed_age())
            logs["Mixed/active_jump/requested_envs"] = ref["requested"].sum().float()
            logs["Mixed/active_jump/push_envs"] = ref["push"].sum().float()
            logs["Mixed/active_jump/height_command_mean_m"] = masked_mean(self.height_cmd, jump)
            logs["Mixed/active_jump/root_height_mean_m"] = masked_mean(
                self.robot.data.root_pos_w[:, 2] - self.terrain.env_origins[:, 2], jump
            )
            logs["Mixed/active_jump/upward_velocity_mean_m_s"] = masked_mean(
                self.robot.data.root_lin_vel_w[:, 2], jump
            )
            logs["Mixed/active_jump/leg_motor_abs_mean_Nm"] = masked_mean(
                self.motor_effort[:, self._leg_output_index].abs(), jump
            )
            if self.task_schedule.standup_active is not None:
                st_mask = self.task_schedule.standup_active & ~self._numerical_safety_reset_buf
                st_h = self.robot.data.root_pos_w[:, 2] - self.terrain.env_origins[:, 2]
                logs["StandupReset/active_envs"] = st_mask.sum().float()
                logs["StandupReset/height_error_mean_m"] = masked_mean(
                    (st_h - self.height_cmd).abs(), st_mask
                )
            bad_gap = self.constraint_gaps().amax(-1) > 0.003
            logs["Port/constraint_gap_over_3mm_env_fraction"] = bad_gap.float().mean()
            if self.terrain_objectives is not None:
                fractions = (
                    grouped_sum(self.task_schedule.role, bad_gap.float(), len(self.task_schedule.tasks))[:, 0]
                    / self.task_schedule.task_counts
                )
                for i, task in enumerate(self.task_schedule.tasks):
                    logs["Mixed/" + task + "/constraint_gap_over_3mm_env_fraction"] = fractions[i]
            else:
                for task in self.task_schedule.tasks:
                    logs["Mixed/" + task + "/constraint_gap_over_3mm_env_fraction"] = masked_mean(
                        bad_gap.float(), self.task_schedule.mask(task)
                    )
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
                        logs["JumpSequence/" + task + "/paid_" + name + "_mean_per_step"] = masked_mean(
                            self._last_reward_terms[name], mask
                        )
                for stage in ("tuck", "extension"):
                    j = self.cfg.port_mixed_spec["jump"]
                    paid = (
                        getattr(self.jump_observer, "last_air_" + stage)
                        * j["dense_scale"]
                        * 2
                        * j["air_" + stage + "_scale"]
                        * self.step_dt
                    )
                    for task in sequence.totals:
                        logs["JumpSequence/" + task + "/paid_air_" + stage + "_mean_per_step"] = masked_mean(
                            paid, self.task_schedule.mask(task)
                        )
        return rewards

    def _log_arcs_and_platforms(self, logs):
        s = self.task_schedule
        if self.cfg.port_mixed_spec.get("arc_commands"):
            arc = (
                (s.mask("forward") | s.mask("reverse") | s.mask("dash"))
                & (self.command[:, 0].abs() > 0.2)
                & (self.command[:, 2].abs() > 0.1)
            )
            logs["Mixed/arc/envs"] = arc.sum().float()
            velocity = self.robot.data.root_lin_vel_b
            count = arc.sum().clamp_min(1)
            yaw_error = (self.robot.data.root_ang_vel_b[:, 2] - self.command[:, 2]).abs()
            vx_error = (velocity[:, 0] - self.command[:, 0]).abs()
            logs["Mixed/arc/yaw_error_abs_mean_rad_s"] = yaw_error.masked_fill(~arc, 0.0).sum() / count
            logs["Mixed/arc/vx_error_abs_mean_m_s"] = vx_error.masked_fill(~arc, 0.0).sum() / count
        o = self.platform_observer
        if self.step_up_observer is not None:
            step = self.step_up_observer
            self._step_up_step_log = step.metrics()
            self._step_up_step_log.update(
                step.reward_metrics(
                    self._last_reward_terms, self._mixed_interval_age, self._numerical_safety_reset_buf
                )
            )
            self._step_up_step_log["StepUp/passive_settle_env_count"] = (
                (~self._step_up_learning_mask).sum().float()
            )
            self._step_up_step_log["StepUp/unlocked_height_m"] = torch.tensor(
                float(s.height_limit), device=self.device
            )
        if o is None:
            return
        lane = s.mask("platform")
        over = lane & (s.mode == OVER)
        logs["Mixed/platform/height_limit_m"] = torch.tensor(float(s.height_limit), device=self.device)
        for mode, name in ((FLAT, "flat"), (OVER, "over"), (DRIVE_OFF, "drive_off")):
            logs["Mixed/platform/" + name + "_envs"] = (lane & (s.mode == mode)).sum().float()
        for name in o.EVENTS:
            logs["Mixed/platform/" + name.removesuffix("_event") + "_count_per_step"] = (
                getattr(o, name).sum().float()
            )
        logs["Mixed/platform/top_success_count_per_step"] = (
            (self.jump_observer.success_event & over).sum().float()
        )
        logs["Mixed/platform/requested_envs"] = (over & (s.delay < 999.0)).sum().float()
        logs["Mixed/platform/on_top_envs"] = (o.seen_top & lane).sum().float()
        done = over & o.top_landed
        logs["Mixed/platform/edge_clearance_mean_m"] = o.min_clearance.masked_fill(
            ~done, 0.0
        ).sum() / done.sum().clamp_min(1)
