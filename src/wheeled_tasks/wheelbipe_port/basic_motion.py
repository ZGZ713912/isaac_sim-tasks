"""Flat-motion command sampling and reward-only reference tracking."""
from __future__ import annotations

import math

import torch

from .diagnostics import grouped_sum
from .low_stance import LOW_STANCE_TASK, validate_low_stance
from .terrain_objectives import deadband_square

BASIC_MOTION_TASKS = ("stand", "forward", "reverse", "height", "turn", "dash", "spin")
REWARD_NAMES = ("level_roll", "position_drift", "heading_drift")
RPM_TO_RAD_S = math.tau / 60.


def validate_basic_motion(spec):
    course = spec["basic_motion"]
    phases = spec["phases"]
    starts = [phase["start_update"] for phase in phases]
    spin_progression = [phase["spin_max_rpm"] for phase in phases]
    if (starts[0] != 0 or any(a >= b for a, b in zip(starts, starts[1:]))
            or starts[-1] >= spec["total_updates"]
            or not all(0. < rpm <= 180. for rpm in spin_progression)
            or any(a >= b for a, b in zip(spin_progression, spin_progression[1:]))):
        raise ValueError("The basic-motion course requires increasing update and spin milestones")
    tiers = course["spin_tiers"]
    if (len(tiers) != 4 or [tier["rpm"] for tier in tiers] != [180., 120., 100., 100.]
            or not .23 < tiers[0]["height_max_m"] < tiers[1]["height_max_m"] < .42
            or any(tier["height_max_m"] != .42 for tier in tiers[2:])):
        raise ValueError("The 180/120 rpm spin tiers require progressively lower heights")
    weights = spec["basic_motion_reward_weights"]
    if set(weights) != set(REWARD_NAMES) or any(not math.isfinite(w) or w >= 0. for w in weights.values()):
        raise ValueError("Basic-motion roll and drift rewards require finite costs")
    if "low_stance_bonus" in spec:
        low = spec["low_stance_bonus"]
        weight = spec["reward_overrides"]["low_stance_height_tracking"]
        if (not 0 <= low["start_update"] < low["full_update"] < spec["total_updates"]
                or not 0. < low["full_height_m"] < low["cutoff_height_m"] < math.inf
                or not 0. < low["error_width_m"] < math.inf
                or not 0. < weight < math.inf):
            raise ValueError("Low-stance tracking requires a finite bonus, valid height range and update ramp")
    low_stance = spec.get("low_stance_course")
    if (low_stance is not None) != (LOW_STANCE_TASK in spec["tasks"]):
        raise ValueError("The low stance course requires a dedicated task quota")
    if low_stance is not None:
        if "low_stance_bonus" in spec:
            raise ValueError("Low stance course and legacy bonus cannot both pay")
        validate_low_stance(spec, low_stance)


def sample_commands(schedule, age, phase):
    """Hold signed commands across multiple rollouts, with ramped spin and height."""
    cfg, sampling = schedule.basic, schedule.spec["sampling"]
    stand = schedule.mask("stand")
    spin = schedule.mask("spin")
    height_lane = schedule.mask("height")
    tier = schedule.spin_tier
    h_min, h_max = phase["height_range_m"]
    course = schedule.low_stance
    if course is not None:
        update = phase.get("completed_update", phase["start_update"])
        h_min = max(h_min, course.heights_m[course.level_for_update(update)])
    ids = (age >= schedule.next_sample).nonzero().flatten()
    if len(ids):
        n = len(ids)
        rank = schedule.lane_rank[ids]
        tiers = tier[ids]
        sample = (age[ids]/sampling["command_hold_seconds"]).long()
        vmax, yawmax = phase["vx_max_m_s"], phase["yaw_max_rad_s"]
        lo, hi = sampling["low_speed_range_m_s"]
        low = lo+(min(hi, vmax)-lo)*schedule.random(n)
        broad = hi+(vmax-hi)*schedule.random(n)
        speed = torch.where(schedule.random(n) < sampling["low_speed_probability"], low, broad)
        forward, reverse, turn, dash = (schedule.mask(task)[ids] for task in ("forward", "reverse", "turn", "dash"))
        height = height_lane[ids]
        travel_sign = 1.-2.*((rank//2+sample) % 2)
        yaw_sign = 1.-2.*((rank+sample) % 2)
        height_sign = (rank+sample) % 3-1
        vx = torch.where(forward, speed, torch.where(reverse, -speed, 0.))
        vx = torch.where(height, height_sign*speed.clamp_max(cfg["height_motion_speed_max_m_s"]), vx)
        arc = schedule.spec["arc_commands"]
        turn_speed = speed.clamp_min(arc["min_speed_m_s"])
        yaw_cap = (arc["max_centripetal_m_s2"]/turn_speed).clamp_max(yawmax)
        turn_yaw = yaw_sign*(arc["min_yaw_rad_s"]+(yaw_cap-arc["min_yaw_rad_s"])*schedule.random(n))
        vx = torch.where(turn, travel_sign*turn_speed, vx)
        sprint = (sample % 2 == 0)
        dash_sign = 1.-2.*((rank+sample//2) % 2)
        vx = torch.where(dash & sprint, dash_sign*vmax*(.8+.2*schedule.random(n)), vx)

        sampled_height = h_min+(h_max-h_min)*schedule.random(n)
        # Across each task, include the three explicit stance targets in addition to continuous samples.
        anchor = (rank+sample) % 6
        sampled_height = torch.where(anchor == 0, h_min, sampled_height)
        sampled_height = torch.where(anchor == 1, cfg["standing_height_m"], sampled_height)
        sampled_height = torch.where(anchor == 2, h_max, sampled_height)
        spin_height = torch.minimum(sampled_height, schedule.spin_height_max[tiers])
        spin_rpm = schedule.spin_rpm[tiers].clamp_max(phase["spin_max_rpm"])
        # Some lanes explore lower rates, while the other lanes repeatedly hit the requested tier exactly.
        spin_rpm = torch.where((rank//8) % 3 == 0, spin_rpm*(.4+.6*schedule.random(n)), spin_rpm)
        spin_yaw = (1.-2.*(rank % 2))*spin_rpm*RPM_TO_RAD_S
        yaw = torch.where(spin[ids], spin_yaw, torch.where(turn, turn_yaw, 0.))
        schedule.commands[ids, 0] = vx
        schedule.commands[ids, 2] = yaw
        schedule.height[ids] = torch.where(spin[ids], spin_height, sampled_height)
        hold = torch.where(stand[ids], sampling["standing_command_hold_seconds"], sampling["command_hold_seconds"])
        hold = torch.where(spin[ids], cfg["spin_hold_seconds"], hold)
        schedule.next_sample[ids] = age[ids]+hold

    # Command sampling can run again at the same policy age after partial resets.
    # Advance each ramp only by elapsed policy time.
    elapsed = (age-schedule.last_command_age).clamp(0., 1./schedule.spec["policy_hz"])
    schedule.last_command_age.copy_(age)
    height_wave = (h_min+h_max)/2 + (h_max-h_min)/2*torch.sin(
        math.tau*sampling["height_wave_hz"]*age+schedule.wave_phase)
    target_height = torch.where(height_lane | (spin & (tier == 3)), height_wave, schedule.height)
    height_rate = cfg["height_rate_m_s"]
    if course is not None:
        normal_floor = h_min if update >= course.settings["drive_start_update"] else course.heights_m[0]
        target_height = torch.where(stand, target_height.clamp_min(h_min), target_height.clamp_min(normal_floor))
        low_height, low_vx = course.targets(age)
        target_height = torch.where(course.lanes, low_height, target_height)
        height_rate = torch.where(course.lanes, course.settings["lower_rate_m_s"], height_rate)
    height_step = height_rate*elapsed
    schedule.applied_height.add_((target_height-schedule.applied_height).clamp(-height_step, height_step))
    # Complete the initial descent into the height envelope as yaw accelerates.
    low = schedule.spin_height_max[0]
    mid = schedule.spin_height_max[1]
    rpm_at_height = 100.+20.*((h_max-schedule.applied_height)/(h_max-mid)).clamp(0., 1.)
    rpm_at_height += 60.*((mid-schedule.applied_height)/(mid-low)).clamp(0., 1.)
    spin_yaw = schedule.commands[:, 2].clamp(-rpm_at_height*RPM_TO_RAD_S, rpm_at_height*RPM_TO_RAD_S)
    yaw_step = cfg["spin_acceleration_rad_s2"]*elapsed
    schedule.applied_spin.add_((spin_yaw-schedule.applied_spin).clamp(-yaw_step, yaw_step))
    command = schedule.commands.clone()
    command[:, 2] = torch.where(spin, schedule.applied_spin, command[:, 2])
    if course is not None:
        command[:, 0] = torch.where(course.lanes, low_vx, command[:, 0])
    return command, schedule.applied_height


def wrapped_angle(angle):
    return torch.remainder(angle+math.pi, math.tau)-math.pi


def yaw_from_quat(quat):
    w, x, y, z = quat.unbind(-1)
    return torch.atan2(2.*(w*z+x*y), 1.-2.*(y.square()+z.square()))


def yaw_servo(heading, target, rate, settings):
    """World-frame heading outer loop and measured world-rate inner loop."""
    error = wrapped_angle(target-heading)
    torque = settings["rate_p_nm_per_rad_s"]*(settings["angle_p_rad_s_per_rad"]*error-rate)
    return error, torque.clamp(-settings["effort_limit_nm"], settings["effort_limit_nm"])


class BasicMotionObjectives:
    """Policy-rate drift and roll objectives plus command-specific diagnostics."""

    def __init__(self, schedule, dt):
        self.schedule = schedule
        self.cfg = schedule.basic
        self.low_stance_bonus = schedule.spec.get("low_stance_bonus")
        self.level = schedule.spec["level"]
        self.hold_steps = math.ceil(self.cfg["hold_grace_s"]/dt)
        self.position_ticks = torch.zeros_like(schedule.role)
        self.heading_ticks = torch.zeros_like(schedule.role)
        self.xy_anchor = schedule.commands[:, :2].clone()
        self.yaw_anchor = schedule.height.clone()
        self.drift = torch.zeros_like(schedule.height)
        self.ringing_scope = torch.zeros_like(schedule.role, dtype=torch.bool)

    def reset(self, ids):
        self.position_ticks[ids] = 0
        self.heading_ticks[ids] = 0

    def reward_terms(self, terms, command, data, ready):
        flat_heading = ready & (command[:, 2].abs() <= 1.e-6)
        stopped = ready & (command[:, :2].abs().amax(-1) <= 1.e-6)
        self.heading_ticks.copy_(torch.where(flat_heading, (self.heading_ticks+1).clamp_max(self.hold_steps+1), 0))
        self.position_ticks.copy_(torch.where(stopped, (self.position_ticks+1).clamp_max(self.hold_steps+1), 0))
        xy = data.root_pos_w[:, :2]
        yaw = data.heading_w
        self.xy_anchor.copy_(torch.where((self.position_ticks <= self.hold_steps)[:, None], xy, self.xy_anchor))
        self.yaw_anchor.copy_(torch.where(self.heading_ticks <= self.hold_steps, yaw, self.yaw_anchor))
        self.drift.copy_((xy-self.xy_anchor).norm(dim=-1))
        span = self.cfg
        yaw_drift = torch.rad2deg(wrapped_angle(yaw-self.yaw_anchor))
        roll = torch.rad2deg(torch.atan2(data.projected_gravity_b[:, 1], -data.projected_gravity_b[:, 2]))
        terms.update(
            level_roll=ready*deadband_square(roll, self.level["roll_deadband_deg"],
                                             self.level["roll_scale_deg"], self.level["clamp"]),
            position_drift=deadband_square(self.drift, span["position_deadband_m"],
                                            span["position_scale_m"], span["drift_clamp"]),
            heading_drift=deadband_square(yaw_drift, span["heading_deadband_deg"],
                                          span["heading_scale_deg"], span["drift_clamp"]),
        )
        # For fast spins, scale the reward by relative error. The legacy
        # squared error would give a 180-rpm command about -89/s at rest.
        spin = self.schedule.mask("spin") & ready
        target = command[:, 2]
        yaw_error = (data.root_ang_vel_w[:, 2]-target)/(span["spin_error_floor_rad_s"]
            +span["spin_error_fraction"]*target.abs())
        terms["track_ang_vel_z"] = torch.where(spin, torch.exp(-yaw_error.square()), terms["track_ang_vel_z"])
        terms["track_ang_vel_z_square"] = torch.where(spin, (1.+yaw_error.square()).sqrt()-1.,
                                                       terms["track_ang_vel_z_square"])
        return terms

    def add_low_stance_reward(self, terms, ready, command_height, target_height, measured_height, completed_updates):
        cfg = self.low_stance_bonus
        if completed_updates <= cfg["start_update"]:
            return
        ramp = min(1., (completed_updates - cfg["start_update"]) / (cfg["full_update"] - cfg["start_update"]))
        cutoff = cfg["cutoff_height_m"]
        low_command = ((cutoff - command_height) / (cutoff - cfg["full_height_m"])).clamp(0., 1.)
        height_score = torch.exp(-((measured_height - target_height) / cfg["error_width_m"]).square())
        # The positive term gives more credit for lowering while keeping the
        # requested linear and angular motion, including zero speed in stance.
        terms["low_stance_height_tracking"] = (
            ready * ramp * low_command * height_score * terms["motion_tracking"] * terms["track_ang_vel_z"]
        )

    def ringing_reward_scope(self, command, ring, additional_lanes=None):
        scope = self.schedule.mask("stand") | self.schedule.mask("forward") | self.schedule.mask("reverse")
        if additional_lanes is not None:
            scope |= additional_lanes
        self.ringing_scope.copy_(scope & (command[:, 2].abs() <= 1.e-6)
                                 & (ring.command_ticks > ring.command_grace))
        return self.ringing_scope

    def statistics(self, data, command, height, ground, valid, gimbal_error, gimbal_rate, gimbal_relative_rate):
        spin = self.schedule.mask("spin")
        requested_yaw = command[:, 2]
        actual_yaw = data.root_ang_vel_w[:, 2]
        roll = torch.rad2deg(torch.atan2(data.projected_gravity_b[:, 1], -data.projected_gravity_b[:, 2]))
        values = torch.stack((valid.float(), (data.root_lin_vel_b[:, 0]-command[:, 0]).abs(),
            (data.root_pos_w[:, 2]-ground-height).abs(), roll.abs(), self.drift,
            (requested_yaw-actual_yaw).abs()/RPM_TO_RAD_S, requested_yaw.abs()/RPM_TO_RAD_S,
            actual_yaw*requested_yaw.sign()/RPM_TO_RAD_S, torch.rad2deg(gimbal_error.abs()), gimbal_rate.abs(),
            gimbal_relative_rate.abs(), self.ringing_scope.float()), dim=-1)
        names = ("vx_mae_m_s", "height_mae_m", "roll_abs_mean_deg", "drift_mean_m", "yaw_mae_rpm",
                 "command_abs_mean_rpm", "actual_along_command_mean_rpm", "gimbal_world_yaw_error_abs_mean_deg",
                 "gimbal_world_yaw_rate_abs_mean_rad_s", "gimbal_joint_yaw_rate_abs_mean_rad_s",
                 "ringing_reward_policy_fraction")
        count = len(self.schedule.tasks)
        spin_groups = count+(requested_yaw < 0.).long()
        groups = torch.where(spin, spin_groups, self.schedule.role)
        sums = grouped_sum(groups, torch.where(valid[:, None], values, 0.), count+2)
        sums[self.schedule.tasks.index("spin")] = sums[count:].sum(0)
        means = sums[:, 1:]/sums[:, :1].clamp_min(1.)
        logs = {}
        for i, task in enumerate((*self.schedule.tasks, "spin_positive", "spin_negative")):
            prefix = "BasicMotion/"+task+"/"
            logs[prefix+"valid_policy_samples"] = sums[i, 0]
            logs.update({prefix+name: value for name, value in zip(names, means[i], strict=True)})
        return logs
