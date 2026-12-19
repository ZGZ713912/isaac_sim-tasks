"""Active-jump shaping only. No command, control or policy observation writes."""
from __future__ import annotations

import math

import torch

from .launch import height_payment, validate_launch, launch_valid


def validate_course(jump):
    cfg = jump["active_sequence"]
    rows = cfg["stages"]
    if (jump.get("reward_version") != 5 or not jump.get("success_requires_tuck")
            or not rows or rows[0]["update"] != 0
            or rows[-1]["target_m"] != jump["tuck_target_delta_m"]):
        raise ValueError("Invalid active jump course or final target")
    validate_launch(cfg["launch"])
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
        self.guards = self.cfg.get("v30_guards")
        z = schedule.height
        self.target = torch.empty_like(z)
        self.rise_target = torch.empty_like(z)
        self.clear_target = torch.empty_like(z)
        self.push_fraction = torch.empty_like(z)
        self.exploration_fraction = torch.empty_like(z)
        self.intent_cost = torch.empty_like(z)
        self.reset(torch.arange(len(z), device=z.device))

    def reset(self, ids):
        stage = next(row for row in reversed(self.cfg["stages"]) if row["update"] <= self.schedule.update)
        self.rise_target[ids] = stage["rise_m"]
        self.clear_target[ids] = stage["clear_m"]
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
        tuck = flight & ~observer.extension_started
        v["tuck_window"] = tuck
        v["extension_window"] = flight & observer.extension_started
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
        in_tuck_phase = active & observer.flown & ~observer.landed & ~observer.extension_started
        v["lesson_apex"] |= first_apex & holding
        v["lesson_apex"] &= ~in_tuck_phase | holding
        strict_holding = tuck & (delta >= self.j["minimum_bilateral_tuck_delta_m"])
        v["strict_apex"] |= first_apex & strict_holding
        v["strict_apex"] &= ~in_tuck_phase | strict_holding
        v["strict_time"] = torch.where(strict_holding, v["strict_time"] + seq.dt, 0.)
        v["strict_ready"] |= v["strict_apex"] & (v["strict_time"] >= seq.spec["tuck_hold_s"] - 1.e-7)
        v["lesson_held"] |= held
        hold_event = held & v["lesson_apex"] & ~v["hold_ready"]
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
        approaching = active & observer.flown & ~observer.landed & observer.extension_started
        amount = torch.where(eligible, extension, torch.minimum(extension, v["lesson_extension"]))
        v["lesson_extension"] = torch.where(approaching, amount, v["lesson_extension"])
        need = (.5 * threshold).clamp_max(seq.spec["minimum_reextension_m"])
        v["lesson_extended"] = v["lesson_extension"] >= need
        extend_event = active & observer.landed & (v["contact_age"] == 0.) & v["lesson_extended"]
        strict = v["strict_ready"]
        v["reextension"] = torch.where(self.lane, v["lesson_extension"] * strict, v["reextension"])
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
        if defer_buffer:
            buffer_settled = supported & v["lesson_buffered"] & ~v["rebounded"] & ~v["buffer_paid"] & window_closed
            v["buffer_paid"] |= buffer_settled
            buffer_pay = buffer_settled
        v["interval_milestones"] += (cfg["tuck_peak_bonus"] * gain + cfg["hold_bonus"] * hold_event
                                     + cfg["extension_bonus"] * extend_event + cfg["buffer_bonus"] * buffer_pay)
        verified = (supported & v["lesson_buffered"] & ~v["rebounded"] & ~v["height_paid"]
                    & window_closed & launch_valid(v, cfg["launch"]))
        v["height_paid"] |= verified
        v["interval_height"] += (0.5 * cfg["launch"]["height_bonus"] * v["height_credit"]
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
