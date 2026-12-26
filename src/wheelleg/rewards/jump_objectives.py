"""Measured jump stages, energy objectives and episode accounting (reward only).

No value in this module is returned to the actor or command clock. Forces are
world Z components; electrical effort excludes spring and passive friction.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

COUNTERS = ("completed", "succeeded", "terminated", "flown", "landed", "apex_seen",
            "push_attempted", "tuck_held", "extended", "buffered")
LAUNCH_METRICS = dict(release_momentum="N_m_s", release_rate="rad_s", release_pitch="deg",
                      flight_pitch="deg", launch_quality="fraction")
AXES = ("left_hip", "left_knee", "right_hip", "right_knee")


@dataclass
class JumpPhysics:
    com_height: torch.Tensor
    com_vz: torch.Tensor
    wheel_force_z: torch.Tensor
    motor_effort: torch.Tensor
    joint_velocity: torch.Tensor
    chassis_clearance_lower_bound: torch.Tensor
    pitch_rate: torch.Tensor | None = None
    wheel_body_x: torch.Tensor | None = None
    pitch_momentum: torch.Tensor | None = None
    forward_speed: torch.Tensor | None = None


def validate_objective(j):
    spec = j["sequence_objective"]
    positive = ("energy_height_scale_m", "push_velocity_scale_m_s", "release_energy_bonus",
        "push_velocity_scale", "clearance_scale_m", "clearance_reward_scale",
        "tuck_hold_s", "extension_lead_s", "urgent_extension_lead_s",
        "minimum_reextension_m", "minimum_buffer_compression_m", "leg_motor_cap_nm",
        "minimum_flight_com_rise_m")
    if any(not math.isfinite(float(spec[k])) or spec[k] <= 0. for k in positive):
        raise ValueError("Jump sequence scales must be positive and finite")
    if (spec["urgent_extension_lead_s"] >= spec["extension_lead_s"]
            or spec["leg_motor_cap_nm"] != 40.
            or not 0. <= spec["push_torque_cost_fraction"] <= 1.):
        raise ValueError("Invalid jump stage timing, torque cap or effort cost")
    if (tracking := j.get("supported_push_tracking")) is not None:
        if any(not math.isfinite(tracking[key]) or tracking[key] <= 0.
               for key in ("scale_per_s", "velocity_width_m_s")):
            raise ValueError("Invalid supported push tracking weights")
    if "active_sequence" in j:
        from wheelleg.rewards.active_jump import validate_course
        validate_course(j)
    return spec


def energy_shape(vz, scale_m):
    """Bounded, monotone upward kinetic energy per unit weight; no target peak."""
    return -torch.expm1(-vz.clamp_min(0.).square()/(2.*9.81*scale_m))


def push_velocity_gain(vz, target, width):
    """One-sided tracking centered at zero vertical speed."""
    shortfall = (target-vz).clamp_min(0.)
    return torch.exp(-(shortfall/width).square())-torch.exp(-(target/width).square())


def descent_time(clearance, vz):
    """Ballistic time estimate to the support under the wheels, reward only."""
    return (vz+(vz.square()+2.*9.81*clearance.clamp_min(0.)).sqrt())/9.81


class JumpSequence:
    """Per-physics-tick measurements; per-episode totals survive logger windows."""
    def __init__(self, schedule, dt, mass):
        self.schedule, self.dt, self.mass = schedule, dt, mass
        self.spec = validate_objective(schedule.spec["jump"])
        self.push_tracking = schedule.spec["jump"].get("supported_push_tracking")
        z = schedule.height
        names = ("release_vz", "release_com_height", "flight_com_rise", "air_start_age",
            "tuck_time", "tuck_delay", "reextension",
            "buffer_compression", "max_tuck", "max_wheel_clearance", "chassis_clearance_at_apex",
            "push_work", "push_impulse", "push_duration", "push_utilization_integral",
            "push_saturation_time", "push_force_peak_bw", "landing_force_peak_bw",
            "landing_down_vz", "interval_landing_force", "interval_release_bonus",
            "interval_push_payment", "interval_clearance_payment", "best_push_shape")
        if self.push_tracking is not None:
            names += ("interval_push_tracking",)
        if "fast_forward_jump" in schedule.spec:
            names += ("fast_release_vx", "fast_touch_vx", "fast_runup_vx")
        if "high_jump" in schedule.spec:
            names += ("apex_clearance",)
        self.values = {key: torch.zeros_like(z) for key in names}
        for key in ("capture_valid", "tuck_held", "extended", "buffered", "apex_sampled", "recorded"):
            self.values[key] = torch.zeros_like(z, dtype=torch.bool)
        # These two fixed-shape history buffers exist before the first sample
        # so GPU compilation does not need to specialize on a changing dict.
        for key in ("minimum_leg_lengths", "touch_leg_lengths"):
            self.values[key] = z.new_zeros(len(z), 2)
        for key in ("push_axis_effort_integral", "push_axis_peak_effort", "push_axis_saturation_time"):
            self.values[key] = torch.zeros(len(z), 4, device=z.device)
        self.course = None
        self.air_course = None
        self.crouch_course = None
        self.push_course = None
        if "active_sequence" in schedule.spec["jump"]:
            from wheelleg.rewards.active_jump import ActiveJump
            self.course = ActiveJump(schedule)
            self.air_course = self.course.air_course
            self.crouch_course = self.course.crouch_course
            self.push_course = self.course.push_course
            if self.air_course:
                for key in ("stroke_speed", "last_earned", "previous_vz", "stroke_work", "earned_speed",
                            "held_release", "apex_delta", "post_time", "request_work", "request_peak",
                            "basic_push_streak", "basic_impulse_left", "basic_impulse_right"):
                    self.values[key] = torch.zeros_like(z)
                self.values["deploy"] = torch.zeros_like(z, dtype=torch.bool)
                self.values["formal_anchor"] = z.new_zeros(len(z), 2)
                self.values["formal_extension"] = torch.zeros_like(z)
                self.values["entered_tucked"] = torch.zeros_like(z, dtype=torch.bool)
                self.values["velocity_known"] = torch.zeros_like(z, dtype=torch.bool)
            if self.crouch_course:
                for key in ("crouch_min_height", "crouch_peak", "crouch_progress",
                            "crouch_min_load_bw", "interval_crouch_stability", "crouch_deferred_paid"):
                    self.values[key] = torch.zeros_like(z)
                for key in ("crouch_started", "crouch_guard_seen"):
                    self.values[key] = torch.zeros_like(z, dtype=torch.bool)
            if self.push_course:
                for key in ("best_push_force", "interval_push_force"):
                    self.values[key] = torch.zeros_like(z)
            for key in ("release_momentum", "release_rate", "release_pitch", "launch_quality", "last_support",
                        "push_streak", "push_start_elapsed", "push_impulse_left", "push_impulse_right",
                        "flight_pitch", "touch_pitch", "height_credit", "interval_height", "lesson_peak", "air_credit", "strict_time", "rebound_time", "lesson_time", "lesson_extension", "contact_age",
                        "early_compression", "interval_milestones", "interval_recovery",
                        "interval_landing_stability", "landing_unload_time",
                        "landing_pitch_peak_deg", "landing_pitch_rate_peak_rad_s"):
                self.values[key] = torch.zeros_like(z)
            for key in ("air_candidate", "sustained_air", "supported_launch", "height_paid", "buffer_paid", "height_reached", "strict_apex", "strict_ready", "hold_ready", "landing_supported", "rebounded",
                        "lesson_held", "lesson_extended", "lesson_buffered", "apex_checked", "lesson_apex",
                        "apex_tucked", "tuck_window", "extension_window", "settled"):
                self.values[key] = torch.zeros_like(z, dtype=torch.bool)
            self.values["before_extension"] = z.new_zeros(len(z), 2)
        self.push = torch.zeros_like(z, dtype=torch.bool)
        self.last_push_density = torch.zeros_like(z)
        self.last_clearance_density = torch.zeros_like(z)
        self.totals = {task: {} for task in ("jump", "airborne", "platform")
                       if task in schedule.tasks and not (task == "platform" and getattr(schedule, "step_up", False))}

    def reset(self, ids):
        for value in self.values.values():
            value[ids] = 0
        if self.course is not None:
            self.course.reset(ids)
        self.push[ids] = False
        self.last_push_density[ids] = self.last_clearance_density[ids] = 0.

    def begin_interval(self):
        if self.course is not None:
            self.values["interval_height"].zero_()
            self.values["interval_milestones"].zero_()
            self.values["interval_recovery"].zero_()
            self.values["interval_landing_stability"].zero_()
            if self.crouch_course is not None:
                self.values["interval_crouch_stability"].zero_()
            if self.push_course is not None:
                self.values["interval_push_force"].zero_()
        self.values["interval_landing_force"].zero_()
        self.values["interval_release_bonus"].zero_()
        self.values["interval_push_payment"].zero_()
        self.values["interval_clearance_payment"].zero_()
        if self.push_tracking is not None:
            self.values["interval_push_tracking"].zero_()

    def measure(self, observer, age, air, touching, first_air, lost_candidate,
                wheel_clearance, nonwheel_force, gravity, physics, height=None):
        if physics is None:
            raise ValueError("v8 jump objectives require measured COM, force and electrical effort")
        n = len(self.mass)
        if (physics.com_height.shape != (n,) or physics.com_vz.shape != (n,)
                or physics.wheel_force_z.shape != (n, 2)
                or physics.motor_effort.shape != (n, 4) or physics.joint_velocity.shape != (n, 4)
                or physics.chassis_clearance_lower_bound.shape != (n,)
                or (physics.pitch_momentum is not None and physics.pitch_momentum.shape != (n,))
                or (physics.pitch_rate is not None and physics.pitch_rate.shape != (n,))
                or (physics.wheel_body_x is not None and physics.wheel_body_x.shape != (n, 2))):
            raise ValueError("Invalid jump physics shapes")
        s, v = self.schedule, self.values
        ref = s.reference(age)
        active = ref["active"]
        for key in ("release_vz", "release_com_height", "air_start_age"):
            v[key][lost_candidate] = 0.
        if "fast_forward_jump" in s.spec:
            if physics.forward_speed is None:
                if (s.fast_jump_vx > 0.).any():
                    raise ValueError("Fast jump requires physical forward speed")
            else:
                fast = s.fast_jump_vx > 0.
                v["fast_runup_vx"] = torch.where(fast & (age < s.delay), physics.forward_speed, v["fast_runup_vx"])
                v["fast_release_vx"][lost_candidate] = 0.
                v["fast_release_vx"] = torch.where(fast & first_air, physics.forward_speed, v["fast_release_vx"])
        v["capture_valid"][lost_candidate] = False
        v["capture_valid"] |= first_air
        for key, measured in (("release_vz", physics.com_vz),
                              ("release_com_height", physics.com_height), ("air_start_age", age)):
            v[key] = torch.where(first_air, measured, v[key])
        # Support and true upward movement are needed: a fast spinning wheel
        # or held torque against a stop cannot earn a push velocity reward.
        support = (physics.wheel_force_z.sum(-1) > observer.weight*.1)
        upright = gravity[:, 2] < -math.cos(math.radians(20.))
        self.push = (ref["requested"] & active & (ref["push"] | ref["after_push"])
                     & ~observer.flown & ~air & support & upright & (nonwheel_force <= 2.))
        force_z = physics.wheel_force_z.sum(-1)
        effort = physics.motor_effort
        positive_power = (effort*physics.joint_velocity).clamp_min(0.).sum(-1)
        speed = physics.com_vz
        elapsed = age - s.delay
        max_start = None
        if self.course is not None:
            from wheelleg.rewards.launch import sample_launch, earned_push
            # Detect early loaded extension without paying for the downward crouch.
            guards = self.course.guards
            if guards is not None:
                min_side_f = observer.weight[:, None] * float(guards["min_side_load_bw"])
                bilateral = (physics.wheel_force_z >= min_side_f).all(-1)
            else:
                bilateral = (physics.wheel_force_z > self.course.j["force_threshold_n"]).all(-1)
            early = elapsed >= self.course.j["crouch_seconds"] - self.course.cfg["launch"]["early_push_s"]
            actual = (active & early & support & bilateral & ~air & ~observer.flown & upright
                      & (nonwheel_force <= 2.) & (physics.com_vz > 0.))
            support_valid = actual
            if self.crouch_course is not None:
                cc = self.crouch_course
                measured_h = physics.com_height if height is None else height
                start_h = s.pre_jump_height
                crouch_h, crouch_s = s.crouch_timing()
                in_crouch_measure = (self.course.lane & ref["requested"] & active & ~observer.flown
                                     & (elapsed <= crouch_s + 0.05))
                crouch_loaded = in_crouch_measure & bilateral & upright & (nonwheel_force <= 2.) & ~air
                first_crouch = in_crouch_measure & ~v["crouch_started"]
                v["crouch_min_height"] = torch.where(first_crouch, torch.minimum(start_h, measured_h), v["crouch_min_height"])
                v["crouch_min_load_bw"] = torch.where(first_crouch, torch.full_like(start_h, 10.), v["crouch_min_load_bw"])
                v["crouch_started"] |= first_crouch
                v["crouch_min_height"] = torch.where(crouch_loaded, torch.minimum(v["crouch_min_height"], measured_h), v["crouch_min_height"])
                depth_needed = (start_h - (crouch_h + float(cc["target_margin_m"]))).clamp_min(0.)
                needs_crouch = depth_needed > 1.e-6
                raw_prog = ((start_h - v["crouch_min_height"]) / depth_needed.clamp_min(1.e-6)).clamp(0., 1.)
                prog = torch.where(needs_crouch, raw_prog, torch.ones_like(raw_prog))
                v["crouch_progress"] = torch.where(v["crouch_started"], prog, v["crouch_progress"])
                crouch_gain = (v["crouch_progress"] - v["crouch_peak"]).clamp_min(0.) * crouch_loaded * needs_crouch
                v["crouch_peak"] += crouch_gain
                imm_frac = float(cc.get("immediate_milestone_fraction", 1.0))
                v["interval_milestones"] += imm_frac * float(cc["milestone_bonus"]) * crouch_gain
                crouch_guard = self.course.lane & ref["crouch"] & active & ~observer.flown & (v["push_duration"] <= 0.)
                min_side_bw = (physics.wheel_force_z.amin(-1) / observer.weight).clamp_min(0.)
                v["crouch_min_load_bw"] = torch.where(crouch_guard, torch.minimum(v["crouch_min_load_bw"], min_side_bw), v["crouch_min_load_bw"])
                v["crouch_guard_seen"] |= crouch_guard
                min_load = float(cc["min_side_load_bw"])
                unload_err = ((min_load - min_side_bw) / min_load).clamp_min(0.)
                pitch_abs_deg = torch.rad2deg(torch.atan2(-gravity[:, 0], -gravity[:, 2])).abs()
                pitch_err = ((pitch_abs_deg - float(cc["pitch_deadband_deg"])).clamp_min(0.)
                             / float(cc["pitch_scale_deg"])).square().clamp_max(9.)
                crouch_cost = (float(cc["unload_cost_per_s"]) * unload_err.square()
                               + float(cc["pitch_cost_per_s"]) * pitch_err) * crouch_guard
                v["interval_crouch_stability"] -= crouch_cost * self.dt
            if self.air_course:
                if self.crouch_course is not None:
                    cc = self.crouch_course
                    final_max = float(cc["max_push_start_after_crouch_s"])
                    early_max = float(cc.get("early_max_push_start_after_crouch_s", final_max))
                    max_after = early_max + (final_max - early_max) * self.course.strict_push
                    max_start = crouch_s + max_after
                    push_open = elapsed >= crouch_s - float(cc["early_push_s"])
                    window = (self.course.lane & ref["requested"] & active & ~observer.flown
                              & ~air & push_open & (elapsed <= max_start + self.course.cfg["launch"]["fresh_support_s"]))
                else:
                    max_start = None
                    window = (self.course.lane & ref["requested"] & active & ~observer.flown
                              & ~air & (elapsed <= guards["max_push_start_s"] + self.course.cfg["launch"]["fresh_support_s"]))
                v["request_work"] += window * positive_power * self.dt
                v["request_peak"] = torch.maximum(v["request_peak"], window * force_z / observer.weight)
                if self.push_course is not None:
                    # 5 ms ground-force lead-in shaping: pays immediately when bilateral wheel load
                    # exceeds body weight under positive leg motor work, decaying smoothly to 0 with strict_push.
                    pc = self.push_course
                    force_eligible = window & bilateral & upright & (nonwheel_force <= 2.) & (positive_power > 0.)
                    min_side_bw_sym = (physics.wheel_force_z.amin(-1) / (0.5 * observer.weight)).clamp_min(0.)
                    excess_bw = ((min_side_bw_sym - float(pc["force_min_bw"]))
                                 / (float(pc["force_full_bw"]) - float(pc["force_min_bw"]))).clamp(0., 1.)
                    power_gate = (positive_power / float(pc["power_ref_w"])).clamp(0., 1.)
                    force_score = force_eligible.float() * excess_bw * power_gate
                    best_f = torch.maximum(v["best_push_force"], force_score)
                    f_pot = float(pc["force_potential_bonus"]) * (best_f - v["best_push_force"])
                    v["best_push_force"] = best_f
                    f_rate = float(pc["force_rate_per_s"]) * self.dt * force_score
                    v["interval_push_force"] += (1. - self.course.strict_push) * (f_pot + f_rate)
                actual = window & bilateral & upright & (nonwheel_force <= 2.) & (speed > 0.)
                v["basic_push_streak"] = torch.where(actual, v["basic_push_streak"] + self.dt, 0.)
                v["basic_impulse_left"] += actual * physics.wheel_force_z[:, 0].clamp_min(0.) * self.dt
                v["basic_impulse_right"] += actual * physics.wheel_force_z[:, 1].clamp_min(0.) * self.dt
                basic_valid = (actual
                               & (v["basic_push_streak"] >= float(guards["min_push_duration_s"]) - 1.e-7)
                               & (v["basic_impulse_left"] >= float(guards["min_side_impulse_ns"]))
                               & (v["basic_impulse_right"] >= float(guards["min_side_impulse_ns"])))
                strict_confirmed, earned = earned_push(self, physics, elapsed, actual, positive_power,
                                                       max_push_start=max_start)
                strict = self.course.strict_push
                blended = (1. - strict) * speed.clamp_min(0.) + strict * earned
                speed = torch.where(self.course.lane, blended, speed)
                support_valid = torch.where(strict >= .8, strict_confirmed, basic_valid)
            elif guards is not None:
                v["push_streak"] = torch.where(actual, v["push_streak"] + self.dt, 0.)
                first_start = actual & (v["push_start_elapsed"] == 0.)
                v["push_start_elapsed"] = torch.where(first_start, elapsed.clamp_min(1.e-6), v["push_start_elapsed"])
                v["push_impulse_left"] += actual * physics.wheel_force_z[:, 0].clamp_min(0.) * self.dt
                v["push_impulse_right"] += actual * physics.wheel_force_z[:, 1].clamp_min(0.) * self.dt
                support_valid = actual & (v["push_streak"] >= float(guards["min_push_duration_s"]) - 1.e-7)
            self.push = torch.where(self.course.lane, actual, self.push)
            sample_launch(self.course, self, observer, age, first_air, air, gravity, physics, actual,
                          support_valid=support_valid)
        utilization = effort.abs()/self.spec["leg_motor_cap_nm"]
        v["push_work"] += self.push*positive_power*self.dt
        v["push_impulse"] += self.push*(force_z-observer.weight)*self.dt
        v["push_duration"] += self.push*self.dt
        v["push_utilization_integral"] += self.push*utilization.mean(-1)*self.dt
        v["push_saturation_time"] += self.push*(utilization >= .95).float().mean(-1)*self.dt
        v["push_axis_effort_integral"] += self.push[:, None]*effort.abs()*self.dt
        v["push_axis_saturation_time"] += self.push[:, None]*(utilization >= .95)*self.dt
        v["push_axis_peak_effort"] = torch.maximum(v["push_axis_peak_effort"], self.push[:, None]*effort.abs())
        v["push_force_peak_bw"] = torch.maximum(v["push_force_peak_bw"],
            self.push*force_z/observer.weight)
        v_scale = float(self.spec["push_velocity_scale_m_s"])
        quad_shape = energy_shape(speed, v_scale**2/(2.*9.81))
        if self.push_course is not None:
            lin_shape = (speed.clamp_min(0.) / v_scale).clamp_max(1.)
            alpha_lin = float(self.push_course["linear_velocity_fraction"]) * (1. - self.course.strict_push)
            base_shape = torch.where(self.course.lane, alpha_lin * lin_shape + (1. - alpha_lin) * quad_shape, quad_shape)
        else:
            base_shape = quad_shape
        progress = self.push * base_shape
        if self.air_course:
            # Below the speed needed for an 80 mm ballistic rise, ramp in the
            # grounded exploration discount with strict_push so cold-start
            # retains positive bootstrap gradient while late training blocks bounces.
            enough = 2. * 9.81 * self.spec["minimum_flight_com_rise_m"]
            raw_fraction = (speed.square() / enough).clamp_max(1.)
            strict = self.course.strict_push
            fraction = (1. - strict) + strict * raw_fraction
            progress = torch.where(self.course.lane, progress * fraction, progress)
        best = torch.maximum(v["best_push_shape"], progress)
        gain = self.spec["push_velocity_scale"]*(best-v["best_push_shape"])
        v["best_push_shape"] = best
        if self.crouch_course is not None:
            imm_frac = float(self.crouch_course.get("immediate_milestone_fraction", 1.0))
            if imm_frac < 1.0:
                deferred_target = (1. - imm_frac) * float(self.crouch_course["milestone_bonus"]) * v["crouch_peak"] * best
                deferred_gain = (deferred_target - v["crouch_deferred_paid"]).clamp_min(0.) * self.course.lane
                v["crouch_deferred_paid"] += deferred_gain
                v["interval_milestones"] += deferred_gain
        # Improvement pays once, independent of push duration or the 200 Hz
        # sampling rate. Repeated sub-threshold bounces cannot farm velocity.
        if self.course is not None:
            gain = torch.where(self.course.lane, gain * self.course.exploration_fraction, gain)
        self.last_push_density = gain/self.dt
        v["interval_push_payment"] += gain
        if self.push_tracking is not None:
            bilateral = (physics.wheel_force_z > s.spec["jump"]["force_threshold_n"]).all(-1)
            if self.push_course is not None:
                win_limit = max_start if max_start is not None else float(self.course.guards["max_push_start_s"])
                in_track_win = ref["push"] | (self.course.lane & (self.course.strict_push < .8) & (elapsed <= win_limit))
                target_v = torch.where(ref["push"], ref["velocity"], ref["release_velocity"])
            else:
                in_track_win = ref["push"]
                target_v = ref["velocity"]
            supported = self.push & in_track_win & bilateral
            if self.air_course:
                require_valid = self.course.strict_push >= .8
                supported &= ~self.course.lane | ~require_valid | support_valid
            tracking = push_velocity_gain(speed, target_v, self.push_tracking["velocity_width_m_s"])
            v["interval_push_tracking"] += self.push_tracking["scale_per_s"]*self.dt*supported*tracking
        # Save the first collision, even when flight and landing both occur
        # inside one policy interval. Push contact never enters this payment.
        landing = active & observer.flown & touching
        force = force_z.clamp_min(0.)*landing
        v["interval_landing_force"] = torch.maximum(v["interval_landing_force"], force)
        v["landing_force_peak_bw"] = torch.maximum(v["landing_force_peak_bw"], force/observer.weight)
        first_touch = landing & ~observer.landed
        v["landing_down_vz"] = torch.where(first_touch, (-physics.com_vz).clamp_min(0.), v["landing_down_vz"])
        # Clearance uses actual wheel cylinder bottoms, including raised support.
        self.last_clearance_density = (active & observer.flown & ~observer.landed & air).float()*self.spec[
            "clearance_reward_scale"]*(-torch.expm1(-wheel_clearance.amin(-1).clamp_min(0.)/
                                                  self.spec["clearance_scale_m"]))
        v["interval_clearance_payment"] += self.last_clearance_density*self.dt
        return physics.com_vz

    def extension_ready(self, observer, wheel_clearance, vz):
        time = descent_time(wheel_clearance.amin(-1), vz)
        hold = observer.apex_hold_time >= observer.j["apex_tuck_hold_seconds"]-1e-7
        ready = (hold & (time <= self.spec["extension_lead_s"])) | (time <= self.spec["urgent_extension_lead_s"])
        if self.air_course:
            deploy = (hold & (time <= self.air_course["extension_lead_s"])) | (time <= self.spec["urgent_extension_lead_s"])
            # The original observer clock still owns the formal benchmark.
            self.values["deploy"] |= (self.course.lane & observer.flown & ~observer.landed
                                      & observer.apex_seen & (vz < 0.) & deploy)
        return (vz < 0.) & ready

    def measure_legs(self, observer, age, in_flight, air, leg_lengths, bilateral_delta):
        v, j = self.values, observer.j
        held = in_flight & air & ~observer.extension_started & (bilateral_delta >= j["minimum_bilateral_tuck_delta_m"])
        v["tuck_time"] = torch.where(held, v["tuck_time"]+self.dt, 0.)
        reached = held & (v["tuck_time"] >= self.spec["tuck_hold_s"]-1e-7)
        first = reached & ~v["tuck_held"]
        v["tuck_delay"] = torch.where(first, age-v["air_start_age"], v["tuck_delay"])
        v["tuck_held"] |= reached
        # The extension check is bilateral; the less extended leg decides.
        minimum = v["minimum_leg_lengths"]
        new = in_flight & (minimum.amin(-1) <= 0.)
        minimum = torch.where(new[:, None], leg_lengths, minimum)
        minimum = torch.where((in_flight & air)[:, None], torch.minimum(minimum, leg_lengths), minimum)
        v["minimum_leg_lengths"] = minimum
        delta = (leg_lengths-minimum).amin(-1).clamp_min(0.)
        v["reextension"] = torch.maximum(v["reextension"],
            delta*(in_flight & air & observer.extension_started & v["tuck_held"]))
        v["extended"] |= v["reextension"] >= self.spec["minimum_reextension_m"]
        v["max_tuck"] = torch.maximum(v["max_tuck"], bilateral_delta*(in_flight & air))
        return v["tuck_held"]

    def after_observe(self, observer, new_flight, landing, leg_lengths, wheel_clearance, physics):
        v = self.values
        if "fast_forward_jump" in self.schedule.spec and physics.forward_speed is not None:
            v["fast_touch_vx"] = torch.where(landing & (self.schedule.fast_jump_vx > 0.),
                                              physics.forward_speed, v["fast_touch_vx"])
        release = v["release_vz"]
        if self.air_course:
            strict = self.course.strict_push
            capped = torch.minimum(release, v["last_earned"])
            release = torch.where(self.course.lane, (1. - strict) * release + strict * capped, release)
        bonus = (new_flight & self.schedule.requesters()) * self.spec[
            "release_energy_bonus"] * energy_shape(release, self.spec["energy_height_scale_m"])
        if self.crouch_course is not None:
            bonus = torch.where(self.course.lane, bonus * self.course.crouch_scale(v), bonus)
        if self.air_course:
            held = self.course.lane * self.course.hold_share * bonus
            v["held_release"] += held
            bonus = bonus - held
        v["interval_release_bonus"] += bonus
        if self.course is not None:
            # Keep exploration credit for partial pushes. The deferred share
            # cannot be earned with a spike followed by a weak release.
            floor = self.course.exploration_fraction
            peak = torch.minimum(v["best_push_shape"], energy_shape(v["release_vz"],
                                 self.spec["push_velocity_scale_m_s"]**2/(2.*9.81)))
            if self.air_course:
                peak = torch.minimum(peak, energy_shape(release, self.spec["push_velocity_scale_m_s"]**2/(2.*9.81)))
            deferred = (new_flight & self.course.lane) * peak * self.spec["push_velocity_scale"]
            if self.crouch_course is not None:
                deferred = deferred * self.course.crouch_scale(v)
            v["interval_push_payment"] += deferred * (1.-floor) * v["launch_quality"]
        flying = observer.flown & ~observer.landed
        v["flight_com_rise"] = torch.maximum(v["flight_com_rise"],
            (physics.com_height-v["release_com_height"]).clamp_min(0.)*flying)
        v["max_wheel_clearance"] = torch.maximum(v["max_wheel_clearance"],
            wheel_clearance.amin(-1).clamp_min(0.)*flying)
        apex = observer.apex_seen & ~v["apex_sampled"]
        v["chassis_clearance_at_apex"] = torch.where(apex, physics.chassis_clearance_lower_bound,
            v["chassis_clearance_at_apex"])
        if "apex_clearance" in v:
            clear = wheel_clearance.amin(-1).clamp_min(0.)
            v["apex_clearance"] = torch.where(apex & ~observer.landed, clear, v["apex_clearance"])
        v["apex_sampled"] |= apex
        if leg_lengths is not None:
            v["touch_leg_lengths"] = torch.where(landing[:, None], leg_lengths, v["touch_leg_lengths"])
            compression = (v["touch_leg_lengths"]-leg_lengths).amin(-1).clamp_min(0.)
            v["buffer_compression"] = torch.maximum(v["buffer_compression"], compression*observer.landed)
            v["buffered"] |= v["buffer_compression"] >= self.spec["minimum_buffer_compression_m"]

    def success_ready(self):
        return (self.values["tuck_held"] & self.values["extended"] & self.values["buffered"]
                & (self.values["flight_com_rise"] >= self.spec["minimum_flight_com_rise_m"]))

    def record_outcomes(self, observer, done, terminated):
        v = self.values
        done = done & ~v["recorded"]
        for task, totals in self.totals.items():
            mask = done & self.schedule.mask(task)
            counts = dict(completed=mask, succeeded=mask & observer.succeeded & ~terminated,
                terminated=mask & terminated, flown=mask & observer.flown,
                landed=mask & observer.landed, apex_seen=mask & v["apex_sampled"],
                push_attempted=mask & (v["push_duration"] > 0.),
                tuck_held=mask & v["tuck_held"], extended=mask & v["extended"], buffered=mask & v["buffered"])
            if self.course is not None and task == "jump":
                for key in ("air_candidate", "sustained_air", "height_reached", "lesson_held", "apex_tucked", "strict_ready", "rebounded", "lesson_extended", "lesson_buffered", "settled"):
                    counts[key] = mask & v[key]
                counts["curriculum_succeeded"] = counts["succeeded"] & v["height_reached"]
                if self.crouch_course is not None:
                    crouch_ok = ((self.course.strict_push < .8)
                                 | (v["crouch_progress"] >= float(self.crouch_course["strict_min_progress"])))
                    counts["curriculum_succeeded"] &= crouch_ok
                    h0 = self.schedule.pre_jump_height
                    for label, cohort in (("low_stance", h0 < .28),
                                          ("mid_stance", (h0 >= .28) & (h0 < .36)),
                                          ("high_stance", h0 >= .36)):
                        asked = mask & cohort
                        launched = asked & observer.flown
                        crouched = asked & v["crouch_started"]
                        guarded = asked & v["crouch_guard_seen"]
                        counts[label+"_requested"] = asked
                        counts[label+"_flown"] = launched
                        counts[label+"_success"] = asked & counts["succeeded"]
                        counts[label+"_crouched"] = crouched
                        counts[label+"_guarded"] = guarded
                        for key, val, sample in (
                            ("rise", v["flight_com_rise"], launched),
                            ("clearance", v["max_wheel_clearance"], launched),
                            ("release_pitch", v["release_pitch"].abs(), launched),
                            ("crouch_min_height", v["crouch_min_height"], crouched),
                            ("crouch_progress", v["crouch_progress"], crouched),
                            ("crouch_min_load_bw", v["crouch_min_load_bw"], guarded),
                        ):
                            name = label+"_"+key+"_sum"
                            totals[name] = totals.get(name, torch.zeros((), device=mask.device)) + (val * sample).sum()
                if "fast_forward_jump" in self.schedule.spec:
                    target = self.schedule.fast_jump_vx
                    cfg = self.schedule.spec["fast_forward_jump"]
                    # Report separate cohorts; unsuccessful requests remain in the denominator.
                    for label, cohort in (("fast", target > 0.), ("over_2_5", target >= 2.5-1e-6)):
                        asked = mask & cohort
                        launched = asked & observer.flown
                        landed = asked & observer.landed
                        speed_ok = (v["fast_release_vx"]-target).abs() <= cfg["release_tolerance_m_s"]
                        counts[label+"_requested"] = asked
                        counts[label+"_flown"] = launched
                        counts[label+"_speed_launch"] = launched & speed_ok
                        counts[label+"_landed"] = landed
                        counts[label+"_success"] = asked & counts["succeeded"]
                        for key, sample in (("target", asked), ("runup", asked), ("release", launched), ("touch", landed)):
                            value = target if key == "target" else v["fast_"+key+"_vx"]
                            name = label+"_"+key+"_vx_sum"
                            totals[name] = totals.get(name, 0.)+(value*sample).sum()
                if "apex_clearance" in v:
                    full = mask & self.schedule.high_jump & (self.schedule.high_progress >= 1.)
                    reached = full & (v["apex_clearance"] >= self.schedule.spec["high_jump"]["clearance_m"][1])
                    counts.update(high_requested=full, high_reached=reached,
                                  high_landed=reached & counts["succeeded"])
                    totals["high_clearance_sum"] = totals.get("high_clearance_sum", 0.)+(v["apex_clearance"]*full).sum()
            for name, selected in counts.items():
                totals[name] = totals.get(name, torch.zeros((), device=mask.device, dtype=torch.long))+selected.sum()
            for name in ("release_vz", "flight_com_rise", "max_tuck", "max_wheel_clearance",
                         "push_work", "push_impulse", "push_duration", "push_utilization_integral",
                         "push_saturation_time", "push_force_peak_bw", "landing_force_peak_bw",
                         "landing_down_vz", "buffer_compression", "reextension", "tuck_delay", "chassis_clearance_at_apex"):
                sample = counts[self.denominator(name)]
                totals[name] = totals.get(name, torch.zeros((), device=mask.device))+(v[name]*sample).sum()
            if self.course is not None and task == "jump":
                if self.air_course:
                    for name in ("request_work", "request_peak", "apex_delta", "earned_speed"):
                        sample = counts["apex_seen" if name == "apex_delta" else "completed"]
                        totals[name] = totals.get(name, 0.) + (v[name] * sample).sum()
                for name in LAUNCH_METRICS:
                    totals[name] = totals.get(name, torch.zeros((), device=mask.device)) + (
                        v[name].abs() * counts["flown"]).sum()
                for name in ("landing_pitch_peak_deg", "landing_pitch_rate_peak_rad_s"):
                    sample = counts["landed"]
                    totals[name] = totals.get(name, torch.zeros((), device=mask.device))+(v[name]*sample).sum()
            for name in ("push_axis_effort_integral", "push_axis_peak_effort", "push_axis_saturation_time"):
                sample = counts["push_attempted"][:, None]
                totals[name] = totals.get(name, torch.zeros(4, device=mask.device))+(v[name]*sample).sum(0)
        v["recorded"] |= done

    @staticmethod
    def denominator(name):
        if name.startswith("push_"):
            return "push_attempted"
        if name == "tuck_delay":
            return "tuck_held"
        if name == "chassis_clearance_at_apex":
            return "apex_seen"
        if name in ("landing_force_peak_bw", "landing_down_vz", "buffer_compression"):
            return "landed"
        return "flown"

    def metrics(self):
        logs = {}
        units = dict(release_vz="m_s", flight_com_rise="m", max_tuck="m", max_wheel_clearance="m",
            push_work="J", push_impulse="N_s", push_duration="s", push_force_peak_bw="bodyweights",
            landing_force_peak_bw="bodyweights", landing_down_vz="m_s", buffer_compression="m",
            reextension="m", tuck_delay="s", chassis_clearance_at_apex="lower_bound_m")
        for task, totals in self.totals.items():
            prefix = "JumpSequence/"+task+"/"
            if not totals:
                continue
            counters = COUNTERS
            if self.course is not None and task == "jump":
                counters += ("air_candidate", "sustained_air", "height_reached", "curriculum_succeeded", "lesson_held", "apex_tucked", "strict_ready", "rebounded", "lesson_extended", "lesson_buffered", "settled")
                if "fast_requested" in totals:
                    for label in ("fast", "over_2_5"):
                        requested = totals[label+"_requested"].clamp_min(1.)
                        for key in ("requested", "flown", "speed_launch", "landed", "success"):
                            name = label+"_"+key
                            counters += (name,)
                            if key != "requested":
                                logs[prefix+name+"_fraction"] = totals[name]/requested
                        for key, denom in (("target", "requested"), ("runup", "requested"),
                                           ("release", "flown"), ("touch", "landed")):
                            logs[prefix+label+"_"+key+"_vx_mean_m_s"] = (
                                totals[label+"_"+key+"_vx_sum"]/totals[label+"_"+denom].clamp_min(1.))
                if "high_requested" in totals:
                    counters += ("high_requested", "high_reached", "high_landed")
                    denom = totals["high_requested"].clamp_min(1)
                    logs[prefix+"high_apex_clearance_mean_m"] = totals["high_clearance_sum"]/denom
                    logs[prefix+"high_40cm_fraction"] = totals["high_reached"]/denom
                    logs[prefix+"high_40cm_stable_fraction"] = totals["high_landed"]/denom
                if "high_stance_requested" in totals:
                    for label in ("low_stance", "mid_stance", "high_stance"):
                        requested = totals[label+"_requested"].clamp_min(1.)
                        counters += (label+"_requested",)
                        logs[prefix+label+"_flown_fraction"] = totals[label+"_flown"]/requested
                        logs[prefix+label+"_success_fraction"] = totals[label+"_success"]/requested
                        logs[prefix+label+"_rise_mean_m"] = totals[label+"_rise_sum"]/totals[label+"_flown"].clamp_min(1.)
                        logs[prefix+label+"_clearance_mean_m"] = totals[label+"_clearance_sum"]/totals[label+"_flown"].clamp_min(1.)
                        logs[prefix+label+"_release_pitch_abs_mean_deg"] = totals[label+"_release_pitch_sum"]/totals[label+"_flown"].clamp_min(1.)
                        logs[prefix+label+"_crouch_min_height_mean_m"] = totals[label+"_crouch_min_height_sum"]/totals[label+"_crouched"].clamp_min(1.)
                        logs[prefix+label+"_crouch_progress_mean"] = totals[label+"_crouch_progress_sum"]/totals[label+"_crouched"].clamp_min(1.)
                        logs[prefix+label+"_crouch_min_load_bw_mean"] = totals[label+"_crouch_min_load_bw_sum"]/totals[label+"_guarded"].clamp_min(1.)
                logs[prefix+"basic_success_fraction"] = totals["succeeded"].float()/totals["completed"].clamp_min(1)
                logs[prefix+"curriculum_success_fraction"] = totals["curriculum_succeeded"].float()/totals["completed"].clamp_min(1)
                logs[prefix+"lesson_target_mean_m"] = self.course.target[self.course.lane].mean()
                logs[prefix+"rise_target_mean_m"] = self.course.rise_target[self.course.lane].mean()
                logs[prefix+"clear_target_mean_m"] = self.course.clear_target[self.course.lane].mean()
                logs[prefix+"immediate_push_fraction_mean"] = (
                    self.course.push_fraction * self.course.exploration_fraction)[self.course.lane].mean()
                logs[prefix+"push_fraction_mean"] = self.course.push_fraction[self.course.lane].mean()
                if self.air_course:
                    logs[prefix+"strict_push_mean"] = self.course.strict_push[self.course.lane].mean()
            for name in counters:
                logs[prefix+name+"_episodes_total"] = totals[name].clone().float()
            logs[prefix+"success_fraction"] = totals["succeeded"].float()/totals["completed"].clamp_min(1)
            for name, unit in units.items():
                count = totals[self.denominator(name)]
                logs[prefix+name+"_mean_"+unit] = (totals[name]/count.clamp_min(1)).clone()
            if self.course is not None and task == "jump":
                if self.air_course:
                    for name, unit in (("request_work", "J"), ("request_peak", "bw"),
                                       ("apex_delta", "m"), ("earned_speed", "m_s")):
                        count = totals["apex_seen" if name == "apex_delta" else "completed"]
                        logs[prefix+name+"_mean_"+unit] = totals[name]/count.clamp_min(1)
                for name, unit in LAUNCH_METRICS.items():
                    logs[prefix+name+"_abs_mean_"+unit] = totals[name]/totals["flown"].clamp_min(1)
                count = totals["landed"].clamp_min(1)
                logs[prefix+"landing_pitch_peak_deg_mean_deg"] = (totals["landing_pitch_peak_deg"]/count).clone()
                logs[prefix+"landing_pitch_rate_peak_rad_s_mean_rad_s"] = (
                    totals["landing_pitch_rate_peak_rad_s"]/count).clone()
            for name in ("push_utilization_integral", "push_saturation_time"):
                label = "push_mean_torque_fraction" if name.endswith("integral") else "push_saturation_fraction"
                logs[prefix+label] = (totals[name]/totals["push_duration"].clamp_min(1e-9)).clone()
            for i, axis in enumerate(AXES):
                logs[prefix+axis+"/push_abs_effort_mean_Nm"] = (totals["push_axis_effort_integral"][i]/
                    totals["push_duration"].clamp_min(1e-9)).clone()
                logs[prefix+axis+"/push_episode_peak_mean_Nm"] = (totals["push_axis_peak_effort"][i]/
                    totals["push_attempted"].clamp_min(1)).clone()
                logs[prefix+axis+"/push_saturation_fraction"] = (totals["push_axis_saturation_time"][i]/
                    totals["push_duration"].clamp_min(1e-9)).clone()
        return logs
