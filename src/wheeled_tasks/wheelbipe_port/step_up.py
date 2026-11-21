"""Chassis-first step ascent, measured only by the reward and evaluator."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

STEP_UP_REWARD_NAMES = ("platform_progress", "platform_events", "platform_impact", "platform_recovery")
MILESTONES = ("high_stance", "body_up", "wheels_up", "knees_folded", "hips_under", "success")
PREPARE, APPROACH, LIFT, FOLD, RETURN_HIP, SETTLE = range(len(MILESTONES))
PROGRESS_TERMS = ("raise", "approach", "body_push", "wheel_lift", "knee_flex", "hip_return")
CONTACT_EVENTS = ("riser_contact", "strike", "base_touch", "leg_touch")


def validate_step_up(platform, jump, max_stance_height):
    heights = platform["lane_heights_m"]
    unlock = platform["unlock"]
    speed = platform["speed_range_m_s"]
    start = platform["start_distance_m"]
    if (not heights or any(not math.isfinite(h) or not .15 <= h <= .27 for h in heights)
            or not .15 <= unlock["start_height_m"] <= unlock["final_height_m"] <= .27
            or not 0 <= unlock["start_update"] <= unlock["full_update"]
            or not 0. < speed[0] <= speed[1] <= 1.5 or not .45 <= start[0] <= start[1]
            or platform["episode_seconds"] < 6. or platform["length_m"] <= 1.
            or platform["width_m"] <= .6 or platform["flat_offset_m"] <= speed[1]*platform["episode_seconds"]+1.):
        raise ValueError("Invalid step-up lanes, drive speeds or unlock schedule")
    c = platform["step_up"]
    scales = [v for k, v in c.items() if k not in ("progress_bonuses", "event_bonuses")]
    progress = c["progress_bonuses"]
    if (set(progress) != set(PROGRESS_TERMS)
            or any(not math.isfinite(v) or v <= 0. for v in (*scales, *progress.values()))
            or c["settle_tilt_deg"] >= 45.
            or not jump["standing_height_m"] < c["high_stance_height_m"] <= max_stance_height
            or c["high_stance_height_m"]-c["high_stance_height_tolerance_m"] <= jump["standing_height_m"]
            or not c["high_stance_hold_s"] <= c["stand_before_drive_s"]
            or c["stand_before_drive_s"]+c["forward_ramp_s"]+c["settle_seconds"] >= platform["episode_seconds"]
            or c["high_stance_start_radius_m"] >= start[0]-c["body_approach_zone_m"]
            or c["high_stance_max_speed_m_s"] >= speed[0]
            or c["transition_longitudinal_scale"] > 1.
            or c["rim_gate_distance_m"] > .08 or c["rim_gate_distance_m"] >= c["body_approach_zone_m"]
            or c["knee_flex_deg"] >= 70. or c["hip_return_deg"] >= 180.
            or c["drive_on_margin_m"] >= platform["length_m"]
            or c["impact_window_s"] > c["settle_seconds"]
            or c["max_impact_bodyweights"] <= jump["impact_soft_bodyweights"]):
        raise ValueError("Invalid step-up phase thresholds or reward scales")
    bonuses = c["event_bonuses"]
    if (set(bonuses) != {*MILESTONES, "failed"}
            or not all(0. < bonuses[k] <= 2. for k in MILESTONES)
            or not -2. <= bonuses["failed"] < 0.):
        raise ValueError("Invalid step-up event payments")


@dataclass
class StepUpPhysics:
    chassis: torch.Tensor
    belly_z: torch.Tensor
    wheel_xy: torch.Tensor
    wheel_bottom: torch.Tensor
    wheel_extent_x: torch.Tensor
    wheel_body_x: torch.Tensor
    wheel_force: torch.Tensor
    base_force: torch.Tensor
    leg_force: torch.Tensor
    knee: torch.Tensor
    hip: torch.Tensor
    velocity: torch.Tensor
    gravity: torch.Tensor


class StepUpObserver:
    """Advance at most one stage per observed physics tick."""
    def __init__(self, schedule, dt, mass):
        self.s, self.dt = schedule, dt
        self.p, self.j = schedule.spec["platform"], schedule.spec["jump"]
        self.c = self.p["step_up"]
        self.weight = mass*9.81
        self.stage = torch.zeros_like(mass, dtype=torch.long)
        self.events = {key: torch.zeros_like(mass, dtype=torch.bool)
                       for key in (*MILESTONES, *CONTACT_EVENTS, "physical_done_candidate", "early_termination", "failed")}
        self.interval = {key: torch.zeros_like(mass) for key in ("progress", "impact", "recovery")}
        self.progress_weights = mass.new_tensor([self.c["progress_bonuses"][name] for name in PROGRESS_TERMS])
        self.best_progress = mass.new_zeros((len(mass), len(PROGRESS_TERMS)))
        for key in ("riser_touched", "struck", "base_touch", "leg_touch", "early_lift", "success", "finished",
                    "finish_event", "touch_seen", "transitioning", "body_push_closed", "physical_done_seen"):
            setattr(self, key, torch.zeros_like(mass, dtype=torch.bool))
        for key in ("entry_x", "entry_gap", "knee_at_lift", "hip_at_tuck"):
            setattr(self, key, torch.zeros_like(mass[:, None].expand(-1, 2)))
        for key in ("support_time", "landing_impact_bw", "touch_time", "progress_m", "body_push_depth_m",
                    "last_rim_support_time", "high_stance_time_s", "preparation_height_peak_m"):
            setattr(self, key, torch.zeros_like(mass))

    def reset(self, ids):
        for key, value in vars(self).items():
            if isinstance(value, torch.Tensor) and key not in ("weight", "progress_weights"):
                value[ids] = 0
        for value in (*self.events.values(), *self.interval.values()):
            value[ids] = 0

    def begin_interval(self):
        self.finish_event.zero_()
        for value in (*self.events.values(), *self.interval.values()):
            value.zero_()

    def lanes(self):
        from .mixed_curriculum import OVER
        return self.s.mask("platform") & (self.s.mode == OVER)

    def preparing(self):
        return self.lanes() & (self.stage == PREPARE)

    def mask_physical_termination(self, terminate):
        lanes = self.lanes()
        masked = lanes & terminate
        self.events["physical_done_candidate"] |= masked & ~self.physical_done_seen
        self.physical_done_seen |= masked
        return terminate & ~lanes

    def observe(self, age, state):
        c, p, j = self.c, self.p, self.j
        near, rise = p["near_edge_x_m"], self.s.rise
        wheel_x, wheel_y = state.wheel_xy.unbind(-1)
        chassis_x, chassis_y, chassis_z = state.chassis.unbind(-1)
        world_z_force = state.wheel_force[..., 2]
        loaded = world_z_force > j["force_threshold_n"]
        rim_gap = near-(wheel_x+state.wheel_extent_x)
        at_riser = (rim_gap <= c["rim_gate_distance_m"]) & (rim_gap >= -.015) & (wheel_x < near)
        low_wheels = ((wheel_x < near) & (state.wheel_bottom.abs() < j["landing_clearance_m"])).all(-1)
        deck_width = p["width_m"]/2
        body_on_deck = ((chassis_x >= near+c["body_entry_margin_m"]) & (chassis_x <= near+p["length_m"])
                        & (chassis_y.abs() <= deck_width))
        stage = self.stage
        active = self.lanes() & ~self.finished
        belly_clear = state.belly_z-rise
        base_load = state.base_force.norm(dim=-1)
        leg_load = state.leg_force.norm(dim=-1).amax(-1)
        contact_threshold = j["force_threshold_n"]
        at_face = (at_riser & (rim_gap <= .006) & (state.wheel_bottom < rise[:, None]-.015))
        force_x = state.wheel_force[..., 0]
        wheel_touch = (at_face & (force_x < -contact_threshold)).any(-1)
        wheel_strike = (at_face & (force_x < -c["wheel_strike_force_n"])).any(-1)
        for event, contact, seen in (("strike", wheel_strike, self.struck),
                                     ("base_touch", base_load > contact_threshold, self.base_touch),
                                     ("leg_touch", leg_load > contact_threshold, self.leg_touch)):
            self.events[event] |= active & ~self.success & contact & ~seen
            seen |= active & ~self.success & contact
        self.transitioning = (active & (stage >= APPROACH) & (stage < SETTLE)
                              & (chassis_x >= near-c["body_approach_zone_m"]))

        upright = state.gravity[:, 2] <= -math.cos(math.radians(c["settle_tilt_deg"]))
        vz = state.velocity[:, 2]
        high_target = c["high_stance_height_m"]
        standing = j["standing_height_m"]
        rise_progress = ((chassis_z-standing)/(high_target-standing)).clamp(0., 1.)
        from_start = chassis_x-self.s.start_x
        near_start = torch.hypot(from_start, chassis_y) <= c["high_stance_start_radius_m"]
        wheels_bearing = low_wheels & loaded.all(-1)
        wheels_only = wheels_bearing & (base_load <= contact_threshold) & (leg_load <= contact_threshold)
        prep = (active & (stage == PREPARE) & near_start & upright & wheels_only
                & (state.velocity[:, :2].norm(dim=-1) <= c["high_stance_max_speed_m_s"]))
        stable_high = (prep & ((chassis_z-high_target).abs() <= c["high_stance_height_tolerance_m"])
                       & (vz.abs() <= c["settle_vertical_speed_m_s"]))
        self.high_stance_time_s = torch.where(stable_high, self.high_stance_time_s+self.dt, 0.)
        high_stance = stable_high & (self.high_stance_time_s >= c["high_stance_hold_s"]-1e-7)
        self.preparation_height_peak_m = torch.maximum(self.preparation_height_peak_m,
            torch.where(prep, chassis_z, 0.))
        approach = active & (stage == APPROACH) & wheels_bearing & upright
        approach_score = (from_start/(near-self.s.start_x).clamp_min(.01)).clamp(0., 1.)*rise_progress

        gap = state.wheel_bottom-state.belly_z[:, None]
        rear = (self.entry_x-state.wheel_body_x)/c["wheel_rear_shift_m"]
        lift = (gap-self.entry_gap)/c["wheel_rise_relative_m"]
        tuck = (self.knee_at_lift-state.knee)/math.radians(c["knee_flex_deg"])
        hip_delta = state.hip-self.hip_at_tuck
        hip_turn = torch.atan2(hip_delta.sin(), hip_delta.cos()).abs()/math.radians(c["hip_return_deg"])
        under = ((state.wheel_body_x.abs() <= c["wheel_under_chassis_m"])
                 & (gap <= -c["wheel_below_belly_m"]))

        # Wheels stay geometrically low while weight may transfer to a leg
        # or the belly. Only a measured upward contact can replace wheel load.
        body_and_legs = torch.cat((state.base_force[:, None], state.leg_force), dim=1)
        upward_support = ((body_and_legs[..., 2] > contact_threshold)
                          & (body_and_legs[..., 2] > body_and_legs[..., :2].norm(dim=-1))).any(-1)
        at_edge_supported = at_riser.all(-1) & low_wheels & (loaded.all(-1) | upward_support)
        contact_at_edge = (active & (stage >= APPROACH)
                           & (wheel_touch | (at_edge_supported & body_on_deck & upward_support)))
        self.events["riser_contact"] |= contact_at_edge & ~self.riser_touched
        self.riser_touched |= contact_at_edge
        rim_support = (active & ((stage == APPROACH) | (stage == LIFT)) & at_edge_supported
                       & ~self.body_push_closed)
        self.last_rim_support_time = torch.where(rim_support, age, self.last_rim_support_time)
        wheel_high_unloaded = ~loaded & (state.wheel_bottom > c["early_lift_height_m"])
        lift_start = (active & (stage == LIFT) & self.riser_touched & body_on_deck & wheel_high_unloaded.any(-1)
                      & (age-self.last_rim_support_time <= c["lift_after_rim_support_s"]))
        self.body_push_closed |= lift_start
        pushing_body = (rim_support & (belly_clear >= -c["belly_clearance_tolerance_m"])
                        & (chassis_y.abs() <= deck_width))
        body_up = pushing_body & (stage == APPROACH) & body_on_deck
        wheels_up = (active & (stage == LIFT) & self.body_push_closed & body_on_deck
                     & ((rear >= 1.) & (lift >= 1.) & (gap >= c["wheel_above_belly_m"])
                        & (state.wheel_bottom >= rise[:, None])).all(-1))
        knees_folded = active & (stage == FOLD) & (tuck >= 1.).all(-1)
        hips_under = active & (stage == RETURN_HIP) & (under & (hip_turn >= 1.) & (tuck >= .6)).all(-1)

        # As in the jump reward, only improvements in bounded stage progress
        # pay. Rocking or lingering in the same pose cannot repeat a bonus.
        push_depth = torch.where(pushing_body, (chassis_x-near).clamp_min(0.), 0.)
        self.body_push_depth_m = torch.maximum(self.body_push_depth_m, push_depth)
        body_score = -torch.expm1(-push_depth/c["body_push_scale_m"])
        lift_score = torch.minimum(rear, lift).clamp(0., 1.).mean(-1)
        hip_score = hip_turn.clamp(0., 1.).mean(-1)*(1.-state.wheel_body_x.abs().mean(-1)/.35).clamp_min(0.)
        progress = torch.stack((rise_progress, approach_score, body_score, lift_score,
                                tuck.clamp(0., 1.).mean(-1), hip_score), dim=-1)
        matching = torch.stack((prep, approach, pushing_body, (stage == LIFT) & self.body_push_closed,
                                stage == FOLD, stage == RETURN_HIP), dim=-1)
        best = torch.maximum(self.best_progress, torch.where(matching & active[:, None], progress, 0.))
        self.interval["progress"] += ((best-self.best_progress)*self.progress_weights).sum(-1)
        self.best_progress.copy_(best)

        prematurely_up = (active[:, None] & ~self.body_push_closed[:, None]
                          & (stage <= LIFT)[:, None] & (wheel_x < near) & wheel_high_unloaded)
        self.early_lift |= prematurely_up.any(-1)

        sweep_origin = (pushing_body & body_on_deck)[:, None]
        self.entry_x = torch.where(sweep_origin, state.wheel_body_x, self.entry_x)
        self.entry_gap = torch.where(sweep_origin, gap, self.entry_gap)
        self.knee_at_lift = torch.where(wheels_up[:, None], state.knee, self.knee_at_lift)
        self.hip_at_tuck = torch.where(knees_folded[:, None], state.hip, self.hip_at_tuck)

        on_deck = ((wheel_x >= near) & (wheel_x <= near+p["length_m"]) & (wheel_y.abs() < deck_width)
                   & ((state.wheel_bottom-rise[:, None]).abs() < j["landing_clearance_m"]))
        support = on_deck & loaded
        contact = active & (stage >= LIFT) & support.any(-1)
        self.touch_time = torch.where(contact & ~self.touch_seen, age, self.touch_time)
        self.touch_seen |= contact
        impact_window = contact & (age <= self.touch_time+c["impact_window_s"])
        force = torch.where(support, world_z_force, 0.).sum(-1)/self.weight
        peak = torch.maximum(self.landing_impact_bw, torch.where(impact_window, force, 0.))
        soft = j["impact_soft_bodyweights"]
        self.interval["impact"] += (peak-soft).clamp_min(0.)-(self.landing_impact_bw-soft).clamp_min(0.)
        self.landing_impact_bw.copy_(peak)

        height_error = chassis_z-rise-high_target
        speed_error = state.velocity[:, 0]-self.s.commands[:, 0]
        landed_under = active & (stage >= SETTLE) & (under & support).all(-1)
        stable = (landed_under & upright & (base_load <= contact_threshold)
                  & (leg_load <= contact_threshold)
                  & (height_error.abs() <= c["settle_height_error_m"])
                  & (speed_error.abs() <= c["settle_speed_error_m_s"])
                  & (vz.abs() <= c["settle_vertical_speed_m_s"]))
        self.support_time = torch.where(stable, self.support_time+self.dt, 0.)
        progress_m = (wheel_x.amin(-1)-near).clamp_min(0.)
        self.progress_m = torch.maximum(self.progress_m, torch.where(landed_under, progress_m, 0.))
        success = (stable & (stage == SETTLE) & (self.support_time >= c["settle_seconds"]-1e-7)
                   & (progress_m >= c["drive_on_margin_m"]) & (self.landing_impact_bw <= c["max_impact_bodyweights"]))
        self.success |= success
        recovery = torch.exp(-((height_error/c["settle_height_error_m"]).square()
                              +(speed_error/c["settle_speed_error_m_s"]).square()
                              +(vz/c["settle_vertical_speed_m_s"]).square()))
        self.interval["recovery"] += torch.where(landed_under & upright, recovery, 0.)*self.dt

        transitions = (high_stance, body_up, wheels_up, knees_folded, hips_under, success)
        for name, transition in zip(MILESTONES, transitions):
            self.events[name] |= transition
        self.stage = stage+sum(change.long() for change in transitions)

    def finish(self, done, terminated):
        finished = done & self.lanes() & ~self.finished
        self.finish_event |= finished
        failed_finish = finished & (terminated | (self.support_time < self.c["settle_seconds"]-1e-7))
        self.success &= ~failed_finish
        self.events["success"] &= ~failed_finish
        self.events["early_termination"] |= finished & terminated
        self.events["failed"] |= finished & ~self.success
        self.finished |= finished

    def reward_terms(self, policy_dt):
        i, j = self.interval, self.j
        events = sum(bonus*self.events[name] for name, bonus in self.c["event_bonuses"].items())
        return dict(platform_progress=i["progress"]/policy_dt, platform_events=events/policy_dt,
                    platform_impact=-j["dense_scale"]*i["impact"]/j["impact_scale_bodyweights"]/policy_dt,
                    platform_recovery=j["dense_scale"]*i["recovery"]/policy_dt)

    def metrics(self):
        prefix = "StepUp/"
        values = {prefix+name+"_count_per_step": event.sum().float() for name, event in self.events.items()}
        values.update({prefix+"finished_count_per_step": self.finish_event.sum().float(),
                       prefix+"successful_finished_count_per_step": (self.finish_event & self.success).sum().float(),
                       prefix+"early_lift_finished_count_per_step": (self.finish_event & self.early_lift).sum().float(),
                       prefix+"preparation_height_peak_m": self.preparation_height_peak_m.amax(),
                       prefix+"body_push_depth_peak_m": self.body_push_depth_m.amax(),
                       prefix+"landing_impact_peak_bodyweights": self.landing_impact_bw.amax(),
                       prefix+"drive_on_progress_peak_m": self.progress_m.amax()})
        return values
