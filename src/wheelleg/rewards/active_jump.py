"""Active-jump shaping only. No command, control or policy observation writes."""
from __future__ import annotations

import math

import torch

from wheelleg.rewards.launch import height_payment, validate_launch, launch_valid


def validate_course(jump):
    cfg = jump["active_sequence"]
    rows = cfg["stages"]
    if (jump.get("reward_version") != 5 or not jump.get("success_requires_tuck")
            or not rows or rows[0]["update"] != 0
            or rows[-1]["target_m"] != jump["tuck_target_delta_m"]):
        raise ValueError("Invalid active jump course or final target")
    validate_launch(cfg["launch"])
    if "air_course" in cfg:
        air = cfg["air_course"]
        if (not cfg.get("v30_guards", {}).get("defer_buffer_bonus")
                or not 0. < air["motor_work_fraction"] <= 1.
                or not 0. < air["post_apex_s"] < jump["apex_tuck_hold_seconds"]
                or not jump["sequence_objective"]["extension_lead_s"] <= air["extension_lead_s"] <= .3
                or any(not 0. <= row["hold_share"] <= 1. for row in rows)
                or any(not 0. < air[k] <= 20. for k in ("apex_deficit_cost", "braking_speed_m_s",
                                                       "placement_tuck_scale", "placement_extension_scale"))):
            raise ValueError("Invalid air course")
        if (ramp := air.get("strict_push_ramp")) is not None:
            if (not isinstance(ramp, (list, tuple)) or len(ramp) != 2
                    or any(type(v) is not int for v in ramp) or not 0 <= ramp[0] <= ramp[1]):
                raise ValueError("Invalid air_course.strict_push_ramp")
    if (crouch := cfg.get("crouch_course")) is not None:
        if not isinstance(crouch, dict) or "air_course" not in cfg:
            raise ValueError("crouch_course requires air_course")
        for key in ("target_margin_m", "early_push_s", "max_push_start_after_crouch_s",
                    "milestone_bonus", "min_side_load_bw", "unload_cost_per_s",
                    "pitch_scale_deg", "pitch_cost_per_s"):
            if not math.isfinite(float(crouch[key])) or float(crouch[key]) <= 0.:
                raise ValueError("Invalid crouch_course." + key)
        if (not math.isfinite(float(crouch["pitch_deadband_deg"])) or float(crouch["pitch_deadband_deg"]) < 0.
                or not 0. < float(crouch["min_release_factor"]) <= 1.
                or not 0. < float(crouch["strict_min_progress"]) <= 1.
                or float(crouch["early_push_s"]) >= jump["crouch_seconds"]
                or float(crouch["min_side_load_bw"]) > 0.5):
            raise ValueError("Invalid crouch_course bounds")
        if "immediate_milestone_fraction" in crouch:
            imm = float(crouch["immediate_milestone_fraction"])
            if not math.isfinite(imm) or not 0. < imm <= 1.:
                raise ValueError("Invalid crouch_course.immediate_milestone_fraction")
        if "early_max_push_start_after_crouch_s" in crouch:
            early_max = float(crouch["early_max_push_start_after_crouch_s"])
            if (not math.isfinite(early_max)
                    or early_max < float(crouch["max_push_start_after_crouch_s"])
                    or early_max > 1.0):
                raise ValueError("Invalid crouch_course.early_max_push_start_after_crouch_s")
    if (push_c := cfg.get("push_course")) is not None:
        if not isinstance(push_c, dict) or "air_course" not in cfg:
            raise ValueError("push_course requires air_course")
        if (not math.isfinite(float(push_c["linear_velocity_fraction"]))
                or not 0. <= float(push_c["linear_velocity_fraction"]) <= 1.
                or not math.isfinite(float(push_c["force_min_bw"]))
                or not 1.0 <= float(push_c["force_min_bw"]) <= 2.0
                or not math.isfinite(float(push_c["force_full_bw"]))
                or not float(push_c["force_min_bw"]) < float(push_c["force_full_bw"]) <= 4.0
                or not math.isfinite(float(push_c["power_ref_w"]))
                or float(push_c["power_ref_w"]) <= 0.
                or not math.isfinite(float(push_c["force_potential_bonus"]))
                or float(push_c["force_potential_bonus"]) < 0.
                or not math.isfinite(float(push_c["force_rate_per_s"]))
                or float(push_c["force_rate_per_s"]) < 0.):
            raise ValueError("Invalid push_course bounds")
    rise = clearance = 0.
    previous, target = -1, 0.
    for row in rows:
        if (type(row["update"]) is not int or row["update"] <= previous
                or not target < row["target_m"] <= jump["tuck_target_delta_m"]
                or not rise < row["rise_m"] <= row["clear_m"] <= 1.
                or row["clear_m"] <= clearance
                or not 0. < row["push_fraction"] <= 1.
                or not 0. < row.get("exploration_fraction", 1.) <= 1.
                or not 0. <= row["intent_cost_per_s"] <= 10.):
            raise ValueError("Invalid active jump stage")
        rise, clearance = row["rise_m"], row["clear_m"]
        previous, target = row["update"], row["target_m"]
    for key in ("inward_margin_rad", "tuck_peak_bonus", "hold_bonus", "extension_bonus",
                "buffer_bonus", "buffer_window_s", "impact_cost_scale", "landing_window_s",
                "landing_pitch_cost_per_s", "landing_pitch_scale_deg", "landing_pitch_clamp",
                "landing_alignment_per_s", "landing_alignment_sigma_m", "bounce_min_unload_s",
                "bounce_cost_per_s", "recovery_pitch_scale_deg", "recovery_speed_scale_m_s",
                "recovery_per_s", "recovery_window_s"):
        if not math.isfinite(cfg[key]) or cfg[key] <= 0.:
            raise ValueError("Invalid active jump parameter " + key)
    if (not math.isfinite(cfg["landing_backward_rate_multiplier"])
            or cfg["landing_backward_rate_multiplier"] < 1.
            or not math.isfinite(cfg["landing_pitch_deadband_deg"])
            or cfg["landing_pitch_deadband_deg"] < 0.
            or not math.isfinite(cfg["bounce_grace_s"])
            or cfg["bounce_grace_s"] < 0.
            or cfg["bounce_grace_s"] >= cfg["landing_window_s"]):
        raise ValueError("Invalid active jump landing stability bounds")
    if cfg["buffer_window_s"] > jump["landing_buffer_duration_s"]:
        raise ValueError("Compression must occur during the landing buffer")
    if (guards := cfg.get("v30_guards")) is not None:
        if (not isinstance(guards, dict)
                or not 0. < float(guards["min_push_duration_s"]) <= 0.15
                or not 0. < float(guards["min_side_load_bw"]) <= 0.5
                or not 0. < float(guards["min_side_impulse_ns"]) <= 20.
                or not 0. < float(guards["max_push_start_s"]) <= 1.0
                or not isinstance(guards["defer_buffer_bonus"], bool)
                or not isinstance(guards["separate_curriculum_success"], bool)
                or not 0. <= float(guards["push_horizontal_tracking_scale"]) <= 1.0):
            raise ValueError("Invalid active_sequence.v30_guards")


class ActiveJump:
    """Freeze a lesson at episode reset. Soft milestones never relax official success."""

    def __init__(self, schedule):
        self.schedule = schedule
        self.lane = schedule.mask("jump")
        self.j = schedule.spec["jump"]
        self.cfg = self.j["active_sequence"]
        self.air_course = self.cfg.get("air_course")
        self.crouch_course = self.cfg.get("crouch_course")
        self.push_course = self.cfg.get("push_course")
        self.guards = self.cfg.get("v30_guards")
        z = schedule.height
        self.hold_share = torch.empty_like(z)
        self.target = torch.empty_like(z)
        self.rise_target = torch.empty_like(z)
        self.clear_target = torch.empty_like(z)
        self.push_fraction = torch.empty_like(z)
        self.exploration_fraction = torch.empty_like(z)
        self.intent_cost = torch.empty_like(z)
        self.strict_push = torch.ones_like(z)
        self.reset(torch.arange(len(z), device=z.device))

    def reset(self, ids):
        mastery = getattr(self.schedule, "mastery", None)
        if mastery is not None:
            stage = self.cfg["stages"][mastery.stage_row_index(len(self.cfg["stages"]))]
        else:
            stage = next(row for row in reversed(self.cfg["stages"]) if row["update"] <= self.schedule.update)
        self.rise_target[ids] = stage["rise_m"]
        self.clear_target[ids] = stage["clear_m"]
        if high := self.schedule.spec.get("high_jump"):
            for key, value in (("clearance_m", self.clear_target), ("rise_m", self.rise_target)):
                low, top = high[key]
                lesson = low+(top-low)*self.schedule.high_progress[ids]
                value[ids] = torch.where(self.schedule.high_jump[ids], lesson, value[ids])
        if mastery is not None:
            self.strict_push[ids] = mastery.strict_push()
        elif self.air_course and (ramp := self.air_course.get("strict_push_ramp")) is not None:
            lo, hi = ramp
            self.strict_push[ids] = min(max((self.schedule.update - lo) / max(hi - lo, 1), 0.), 1.)
        else:
            self.strict_push[ids] = 1.
        self.hold_share[ids] = stage.get("hold_share", 0.) * self.strict_push[ids]
        self.target[ids] = stage["target_m"]
        self.push_fraction[ids] = stage["push_fraction"]
        self.exploration_fraction[ids] = stage.get(
            "exploration_fraction", self.cfg["launch"]["exploration_fraction"])
        self.intent_cost[ids] = stage["intent_cost_per_s"]

    def observe(self, observer, age, air, support, legs, delta, speed_error, upright,
                gravity, physics, wheel_clearance):
        """Called after the ordinary physics observer. Latch each payment once at 200 Hz."""
        seq = observer.sequence
        v, cfg = seq.values, self.cfg
        elapsed = age - self.schedule.delay
        active = (self.lane & (elapsed >= 0.) & (age < self.j["outcome_seconds"])
                  & (~self.schedule.handover_active | (elapsed < self.schedule.handover_duration)))
        flight = active & observer.flown & ~observer.landed & air & upright
        deploy = v["deploy"] if self.air_course else observer.extension_started
        tuck = flight & ~deploy
        v["tuck_window"] = tuck
        v["extension_window"] = flight & deploy
        progress = (delta / self.target).clamp(0., 1.) * tuck
        gain = (progress - v["lesson_peak"]).clamp_min(0.)
        v["lesson_peak"] += gain
        threshold = self.target.clamp_max(self.j["minimum_bilateral_tuck_delta_m"])
        holding = tuck & (delta >= threshold)
        v["lesson_time"] = torch.where(holding, v["lesson_time"] + seq.dt, 0.)
        held = holding & (v["lesson_time"] >= seq.spec["tuck_hold_s"] - 1.e-7)
        # A peak before the apex cannot be exchanged for an already extended leg.
        first_apex = observer.apex_seen & ~v["apex_checked"]
        v["apex_checked"] |= first_apex
        height_payment(self, seq, first_apex, holding, delta, wheel_clearance, physics)
        v["apex_tucked"] |= first_apex & tuck & (delta >= self.j["minimum_bilateral_tuck_delta_m"])
        # A single uninterrupted hold must include the apex. Allow
        # gradual deployment after that hold. Keep the raw pre-apex hold counter for diagnosis.
        airborne = active & observer.flown & ~observer.landed
        in_tuck_phase = airborne & ~deploy
        v["lesson_apex"] |= first_apex & holding
        v["lesson_apex"] &= ~in_tuck_phase | holding
        formal_tuck = flight & ~observer.extension_started
        strict_holding = formal_tuck & (delta >= self.j["minimum_bilateral_tuck_delta_m"])
        v["strict_apex"] |= first_apex & strict_holding
        v["strict_apex"] &= ~(airborne & ~observer.extension_started) | strict_holding
        v["strict_time"] = torch.where(strict_holding, v["strict_time"] + seq.dt, 0.)
        v["strict_ready"] |= v["strict_apex"] & (v["strict_time"] >= seq.spec["tuck_hold_s"] - 1.e-7)
        v["lesson_held"] |= held
        hold_event = held & v["lesson_apex"] & ~v["hold_ready"]
        if self.air_course:
            # Require uninterrupted contraction on both sides of the apex.
            # Keep the official 40 ms test independent of the shaping duration.
            at_apex = first_apex & active
            v["apex_delta"] = torch.where(at_apex, delta, v["apex_delta"])
            # At least one sample before the apex, then stay tucked after it.
            v["entered_tucked"] |= at_apex & holding & (v["lesson_time"] > seq.dt)
            v["post_time"] += (holding & v["lesson_apex"] & ~first_apex) * seq.dt
            high = v["flight_com_rise"] >= seq.spec["minimum_flight_com_rise_m"]
            hold_event &= high & v["entered_tucked"] & (v["post_time"] >= self.air_course["post_apex_s"] - 1.e-7)
            v["interval_release_bonus"] += hold_event * v["held_release"]
            deficit = (1. - progress) * at_apex * self.hold_share
            v["interval_milestones"] -= self.air_course["apex_deficit_cost"] * deficit
            # Allow late tuck peak credit during early exploration; tighten to pre-apex only as strict_push reaches 1.
            pre_apex = ~observer.apex_seen | first_apex
            gain = gain * (pre_apex.float() + (1. - self.strict_push) * (~pre_apex).float())
        v["hold_ready"] |= hold_event
        # Only alignment retains credit during deployment. Rewarding clearance
        # on descent would encourage delaying the extension.
        v["air_credit"] = torch.where(in_tuck_phase, progress, v["air_credit"] * v["hold_ready"])
        v["interval_clearance_payment"] -= (
            self.lane * seq.last_clearance_density * seq.dt * (1. - progress))
        v["before_extension"] = torch.where(tuck[:, None], legs, v["before_extension"])
        extension = (legs - v["before_extension"]).amin(-1).clamp_min(0.)
        eligible = v["extension_window"] & v["hold_ready"]
        # Require actual extension in flight. In the clearance dead band it
        # may be lost, but cannot be earned by ground contact.
        approaching = airborne & deploy
        amount = torch.where(eligible, extension, torch.minimum(extension, v["lesson_extension"]))
        v["lesson_extension"] = torch.where(approaching, amount, v["lesson_extension"])
        need = (.5 * threshold).clamp_max(seq.spec["minimum_reextension_m"])
        v["lesson_extended"] = v["lesson_extension"] >= need
        extend_event = active & observer.landed & (v["contact_age"] == 0.) & v["lesson_extended"]
        strict = v["strict_ready"]
        formal = v["lesson_extension"]
        if self.air_course:
            # Keep the V31 pre-contact comparator independent of the earlier
            # reward window. A change to timing alone must not buy success.
            anchor = torch.where(formal_tuck[:, None], legs, v["formal_anchor"])
            v["formal_anchor"] = anchor
            distance = (legs - anchor).amin(-1).clamp_min(0.)
            previous = v["formal_extension"]
            retained = torch.where(flight & strict, distance, torch.minimum(previous, distance))
            formal = torch.where(airborne & observer.extension_started, retained, previous)
            v["formal_extension"] = formal
        v["reextension"] = torch.where(self.lane, formal * strict, v["reextension"])
        v["extended"] = torch.where(self.lane, v["reextension"] >= seq.spec["minimum_reextension_m"],
                                    v["extended"])
        landed = active & observer.landed
        v["contact_age"] += landed * seq.dt
        supported = landed & support & upright
        v["landing_supported"] = supported
        # A second flight cannot supply the compression missing at first contact.
        v["rebound_time"] = torch.where(landed & air, v["rebound_time"] + seq.dt, 0.)
        v["rebounded"] |= ((v["contact_age"] <= cfg["buffer_window_s"] + 1.e-7)
                           & (v["rebound_time"] >= cfg["bounce_min_unload_s"] - 1.e-7))
        window = supported & ~v["rebounded"] & (v["contact_age"] <= cfg["buffer_window_s"] + 1.e-7)
        compression = (v["touch_leg_lengths"] - legs).amin(-1).clamp_min(0.)
        v["early_compression"] = torch.maximum(v["early_compression"], compression * window)
        buffered = v["early_compression"] >= seq.spec["minimum_buffer_compression_m"]
        buffer_event = window & buffered & v["lesson_extended"] & ~v["lesson_buffered"]
        v["lesson_buffered"] |= buffer_event
        v["buffer_compression"] = torch.where(self.lane, v["early_compression"], v["buffer_compression"])
        v["buffered"] = torch.where(self.lane, buffered & v["extended"] & ~v["rebounded"], v["buffered"])
        defer_buffer = bool(self.guards is not None and self.guards["defer_buffer_bonus"])
        buffer_pay = torch.zeros_like(buffer_event) if defer_buffer else buffer_event
        # Delay the second half of height (and V30 buffer_bonus) until the rebound window has closed.
        window_closed = (v["contact_age"] > cfg["buffer_window_s"] + 1.e-7)
        if self.air_course:
            window_closed &= v["contact_age"] <= cfg["buffer_window_s"] + seq.dt + 1.e-7
        if defer_buffer:
            buffer_settled = supported & v["lesson_buffered"] & ~v["rebounded"] & ~v["buffer_paid"] & window_closed
            v["buffer_paid"] |= buffer_settled
            buffer_pay = buffer_settled
        if self.air_course:
            # Preserve a graded signal for short deployments, paid only at
            # first contact using the last in-air geometry.
            first_touch = landed & (v["contact_age"] <= seq.dt + 1.e-7)
            deployed = (v["lesson_extension"] / need).clamp(0., 1.)
            extend_event = first_touch * v["hold_ready"] * deployed
            # Settle at window close, never wait for an arbitrary later
            # recovery. More compression beyond the threshold earns nothing.
            braking = torch.exp(-(physics.com_vz / self.air_course["braking_speed_m_s"]).square())
            calm = torch.exp(-(physics.pitch_rate / cfg["launch"]["rate_rad_s"]).square())
            buffer_pay = buffer_pay * braking * calm
        v["interval_milestones"] += (cfg["tuck_peak_bonus"] * gain + cfg["hold_bonus"] * hold_event
                                     + cfg["extension_bonus"] * extend_event + cfg["buffer_bonus"] * buffer_pay)
        verified = (supported & v["lesson_buffered"] & ~v["rebounded"] & ~v["height_paid"]
                    & window_closed & launch_valid(v, cfg["launch"]))
        v["height_paid"] |= verified
        bonus = cfg["launch"]["height_bonus"]
        if high := self.schedule.spec.get("high_jump"):
            # Keep the same hold and buffered-landing gates as the base course.
            score = (v["apex_clearance"]/self.clear_target).clamp(0., 1.)
            bonus = bonus + high["extra_bonus"]*self.schedule.high_jump*score.square()
        v["interval_height"] += (0.5 * bonus * v["height_credit"]
                                 * (hold_event.float() + verified.float()))
        pitch_deg = torch.rad2deg(torch.atan2(-gravity[:, 0], -gravity[:, 2]))
        wy = physics.pitch_rate
        landing_win = landed & (v["contact_age"] <= cfg["landing_window_s"] + 1.e-7)
        v["landing_pitch_peak_deg"] = torch.maximum(v["landing_pitch_peak_deg"], pitch_deg.abs() * landing_win)
        v["landing_pitch_rate_peak_rad_s"] = torch.maximum(v["landing_pitch_rate_peak_rad_s"], wy.abs() * landing_win)
        rate_mult = torch.where(wy < 0., cfg["landing_backward_rate_multiplier"], 1.)
        rate_cost = wy.square() * rate_mult
        pitch_err = ((pitch_deg.abs() - cfg["landing_pitch_deadband_deg"]).clamp_min(0.)
                     / cfg["landing_pitch_scale_deg"]).square()
        back_pitch = ((pitch_deg - cfg["landing_pitch_deadband_deg"]).clamp_min(0.)
                      / cfg["landing_pitch_scale_deg"]).square()
        pitch_penalty = cfg["landing_pitch_cost_per_s"] * (
            rate_cost + pitch_err + back_pitch).clamp_max(cfg["landing_pitch_clamp"])
        bounce_win = landing_win & (v["contact_age"] >= cfg["bounce_grace_s"] - 1.e-7)
        v["landing_unload_time"] = torch.where(bounce_win & ~support, v["landing_unload_time"] + seq.dt, 0.)
        bouncing = bounce_win & (v["landing_unload_time"] >= cfg["bounce_min_unload_s"] - 1.e-7)
        bounce_penalty = cfg["bounce_cost_per_s"] * bouncing
        v["interval_landing_stability"] -= (landing_win * pitch_penalty + bounce_penalty) * seq.dt
        pitch_calm = torch.exp(-(pitch_deg / cfg["recovery_pitch_scale_deg"]).square())
        tracking = torch.exp(-(speed_error / cfg["recovery_speed_scale_m_s"]).square())
        recover = supported & (v["contact_age"] <= cfg["recovery_window_s"])
        v["interval_recovery"] += recover * tracking * pitch_calm * cfg["recovery_per_s"] * seq.dt
        if physics is not None and physics.wheel_body_x is not None:
            x_offset = float(self.j.get("air_alignment_x_offset_m", 0.))
            wheel_align = torch.exp(
                -((physics.wheel_body_x - x_offset) / cfg["landing_alignment_sigma_m"]).square()).mean(-1)
            v["interval_recovery"] += (
                (supported & landing_win) * wheel_align * pitch_calm * cfg["landing_alignment_per_s"] * seq.dt)
        v["settled"] |= landed & (observer.stable_time >= self.j["landing_hold_seconds"] - 1.e-7)

    def air_shapes(self, observer, legs, release, alignment):
        v = observer.sequence.values
        bilateral = (release - legs).clamp_min(0.)
        progress = (bilateral / self.target[:, None]).clamp_max(1.)
        # Unilateral movement helps exploration but cannot clear a milestone.
        tuck = .85 * progress.amin(-1) + .15 * progress.mean(-1)
        residual = (.5 * self.target).clamp_max(self.j["landing_extension_delta_m"])
        shape = torch.exp(-((bilateral - residual[:, None]) / self.j["landing_extension_sigma_m"]).square())
        moved = (legs - v["before_extension"]).amin(-1).clamp_min(0.)
        fraction = (moved / observer.sequence.spec["minimum_reextension_m"]).clamp_max(1.)
        extension = shape.amin(-1) * fraction * v["hold_ready"]
        align = alignment * v["air_credit"] * (v["tuck_window"] | v["extension_window"])
        if self.air_course:
            # Keep other lanes and the actor-facing reference unchanged.
            unilateral = .15 * (1. - self.strict_push)
            blended_tuck = (1. - unilateral) * progress.amin(-1) + unilateral * progress.mean(-1)
            tuck = blended_tuck * self.air_course["placement_tuck_scale"] / self.j["air_tuck_scale"]
            extension = extension * self.air_course["placement_extension_scale"] / self.j["air_extension_scale"]
        return align, tuck * v["tuck_window"], extension * v["extension_window"]

    def intent_penalty(self, observer, desired, measured):
        """Negative-only cost while short of the lesson. No credit for an unloaded command."""
        def relative(x):
            return torch.stack((x[:, 1] - x[:, 0], x[:, 2] - x[:, 3]), -1)
        v = observer.sequence.values
        error = relative(desired) - relative(measured)
        margin = self.cfg["inward_margin_rad"]
        shortfall = (1. + error / margin).clamp_min(0.)
        # A smooth slope through the extended stop helps escape saturated commands.
        cost = (shortfall / (1. + shortfall)).mean(-1)
        return -self.intent_cost * v["tuck_window"] * (1. - v["air_credit"]) * cost

    def crouch_scale(self, v):
        if self.crouch_course is None:
            return 1.
        min_f = float(self.crouch_course["min_release_factor"])
        crouch_q = min_f + (1. - min_f) * v["crouch_progress"]
        return (1. - self.strict_push) + self.strict_push * crouch_q

    def adjust(self, terms, observer, policy_dt):
        v = observer.sequence.values
        for name in ("jump_push_velocity", "jump_release_energy", "jump_push_tracking"):
            if name in terms:
                terms[name] = torch.where(self.lane, terms[name] * self.push_fraction, terms[name])
        floor = self.exploration_fraction
        quality = floor + (1.-floor)*v["launch_quality"]
        terms["jump_release_energy"] = torch.where(self.lane, terms["jump_release_energy"] * quality,
                                                   terms["jump_release_energy"])
        terms["jump_high_clearance"] = v["interval_height"] / policy_dt
        terms["jump_impact"] = torch.where(self.lane, terms["jump_impact"] * self.cfg["impact_cost_scale"],
                                           terms["jump_impact"])
        # A straight-legged touchdown is not a completed landing maneuver.
        unearned = self.lane & observer.landing_event & ~v["lesson_extended"]
        terms["jump_events"] -= unearned * (self.j["event_bonuses"]["landing"] / policy_dt)
        terms["jump_milestones"] = v["interval_milestones"] / policy_dt
        terms["jump_recovery"] = v["interval_recovery"] / policy_dt
        terms["jump_landing_stability"] = v["interval_landing_stability"] / policy_dt
        if self.crouch_course is not None:
            terms["jump_crouch_stability"] = v["interval_crouch_stability"] / policy_dt
        if self.push_course is not None:
            terms["jump_push_force"] = torch.where(
                self.lane, (v["interval_push_force"] / policy_dt) * self.push_fraction, 0.)
