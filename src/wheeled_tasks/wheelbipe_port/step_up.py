"""Chassis-first step ascent, measured only by the reward and evaluator."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

STEP_UP_REWARD_NAMES = ("platform_progress", "platform_events", "platform_impact", "platform_recovery")
MILESTONES = ("body_up", "wheels_up", "knees_folded", "hips_under", "success")


def validate_step_up(platform, jump):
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
    if (any(not math.isfinite(v) or v <= 0. for v in (*scales, *c["progress_bonuses"]))
            or len(c["progress_bonuses"]) != 4 or c["settle_tilt_deg"] >= 45.
            or c["transition_longitudinal_scale"] > 1.
            or c["rim_gate_distance_m"] > .08 or c["rim_gate_distance_m"] >= c["body_approach_zone_m"]
            or c["knee_flex_deg"] >= 70. or c["hip_return_deg"] >= 180.
            or c["drive_on_margin_m"] >= platform["length_m"]
            or c["impact_window_s"] > c["settle_seconds"]
            or c["max_impact_bodyweights"] <= jump["impact_soft_bodyweights"]):
        raise ValueError("Invalid step-up phase thresholds or reward scales")
    bonuses = c["event_bonuses"]
    if (set(bonuses) != {*MILESTONES, "strike", "failed"}
            or not all(0. < bonuses[k] <= 2. for k in MILESTONES)
            or not all(-2. <= bonuses[k] < 0. for k in ("strike", "failed"))):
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
    other_force: torch.Tensor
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
        self.events = {key: torch.zeros_like(mass, dtype=torch.bool) for key in (*MILESTONES, "strike", "failed")}
        self.interval = {key: torch.zeros_like(mass) for key in ("progress", "impact", "recovery")}
        self.progress_weights = mass.new_tensor(self.c["progress_bonuses"])
        self.best_progress = torch.zeros_like(mass[:, None].expand(-1, 4))
        for key in ("struck", "early_lift", "success", "finished", "finish_event", "touch_seen",
                    "transitioning", "body_push_closed"):
            setattr(self, key, torch.zeros_like(mass, dtype=torch.bool))
        for key in ("entry_x", "entry_gap", "knee_at_lift", "hip_at_tuck"):
            setattr(self, key, torch.zeros_like(mass[:, None].expand(-1, 2)))
        for key in ("support_time", "landing_impact_bw", "touch_time", "progress_m", "body_push_depth_m",
                    "last_rim_support_time"):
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

    def observe(self, age, state):
        c, p, j = self.c, self.p, self.j
        near, rise = p["near_edge_x_m"], self.s.rise
        wheel_x, wheel_y = state.wheel_xy.unbind(-1)
        chassis_x, chassis_y, chassis_z = state.chassis.unbind(-1)
        world_z_force = state.wheel_force[..., 2]
        loaded = world_z_force > j["force_threshold_n"]
        rim_gap = near-(wheel_x+state.wheel_extent_x)
        at_riser = (rim_gap <= c["rim_gate_distance_m"]) & (rim_gap >= -.015) & (wheel_x < near)
        on_low_floor = (wheel_x < near) & loaded & (state.wheel_bottom.abs() < j["landing_clearance_m"])
        deck_width = p["width_m"]/2
        body_on_deck = ((chassis_x >= near+c["body_entry_margin_m"]) & (chassis_x <= near+p["length_m"])
                        & (chassis_y.abs() <= deck_width))
        stage = self.stage
        lane = self.lanes() & ~self.finished
        belly_clear = state.belly_z-rise
        belly_ok = ((stage < 5) & body_on_deck & (belly_clear.abs() <= c["belly_support_tolerance_m"])
                    & (state.base_force[:, 2] > 0.)
                    & (state.base_force[:, :2].norm(dim=-1) <= .5*state.base_force[:, 2])
                    & (state.base_force.norm(dim=-1) <= c["belly_support_limit_bodyweights"]*self.weight))
        wheel_strike = ((rim_gap <= .006) & (wheel_x < near+.02)
                        & (state.wheel_bottom < rise[:, None]-.015)
                        & (state.wheel_force[..., 0] < -c["wheel_strike_force_n"])).any(-1)
        body_strike = ((state.base_force.norm(dim=-1) > c["body_strike_force_n"]) & ~belly_ok
                       | (state.other_force > c["body_strike_force_n"]))
        strike = lane & ~self.struck & ~self.success & (wheel_strike | body_strike)
        self.events["strike"] |= strike
        self.struck |= strike
        active = lane & ~self.struck
        self.transitioning = active & (stage < 4) & (chassis_x >= near-c["body_approach_zone_m"])

        gap = state.wheel_bottom-state.belly_z[:, None]
        rear = (self.entry_x-state.wheel_body_x)/c["wheel_rear_shift_m"]
        lift = (gap-self.entry_gap)/c["wheel_rise_relative_m"]
        tuck = (self.knee_at_lift-state.knee)/math.radians(c["knee_flex_deg"])
        hip_delta = state.hip-self.hip_at_tuck
        hip_turn = torch.atan2(hip_delta.sin(), hip_delta.cos()).abs()/math.radians(c["hip_return_deg"])
        under = ((state.wheel_body_x.abs() <= c["wheel_under_chassis_m"])
                 & (gap <= -c["wheel_below_belly_m"]))

        at_edge_on_wheels = (at_riser & on_low_floor).all(-1)
        rim_support = active & (stage <= 1) & at_edge_on_wheels
        self.last_rim_support_time = torch.where(rim_support, age, self.last_rim_support_time)
        wheel_high_unloaded = ~loaded & (state.wheel_bottom > c["early_lift_height_m"])
        lift_start = (active & (stage == 1) & body_on_deck & wheel_high_unloaded.any(-1)
                      & (age-self.last_rim_support_time <= c["lift_after_rim_support_s"]))
        self.body_push_closed |= lift_start
        body_up = (active & (stage == 0) & body_on_deck & (belly_clear >= -c["belly_support_tolerance_m"])
                   & at_edge_on_wheels)
        wheels_up = (active & (stage == 1) & self.body_push_closed & body_on_deck
                     & ((rear >= 1.) & (lift >= 1.) & (gap >= c["wheel_above_belly_m"])
                        & (state.wheel_bottom >= rise[:, None])).all(-1))
        knees_folded = active & (stage == 2) & (tuck >= 1.).all(-1)
        hips_under = active & (stage == 3) & (under & (hip_turn >= 1.) & (tuck >= .6)).all(-1)

        # As in the jump reward, only improvements in bounded stage progress
        # pay. Rocking or lingering in the same pose cannot repeat a bonus.
        pushing_body = (active & (stage <= 1) & ~self.body_push_closed
                        & (belly_clear >= -c["belly_support_tolerance_m"])
                        & (chassis_y.abs() <= deck_width)
                        & at_edge_on_wheels)
        push_depth = torch.where(pushing_body, (chassis_x-near).clamp_min(0.), 0.)
        self.body_push_depth_m = torch.maximum(self.body_push_depth_m, push_depth)
        body_score = -torch.expm1(-push_depth/c["body_push_scale_m"])
        lift_score = torch.minimum(rear, lift).clamp(0., 1.).mean(-1)
        hip_score = hip_turn.clamp(0., 1.).mean(-1)*(1.-state.wheel_body_x.abs().mean(-1)/.35).clamp_min(0.)
        progress = torch.stack((body_score, lift_score,
                                tuck.clamp(0., 1.).mean(-1), hip_score), dim=-1)
        matching = stage[:, None] == torch.arange(4, device=stage.device)
        matching[:, 0] = pushing_body
        matching[:, 1] &= self.body_push_closed
        best = torch.maximum(self.best_progress, torch.where(matching & active[:, None], progress, 0.))
        self.interval["progress"] += ((best-self.best_progress)*self.progress_weights).sum(-1)
        self.best_progress.copy_(best)

        prematurely_up = (active[:, None] & ~self.body_push_closed[:, None]
                          & (stage <= 1)[:, None] & (wheel_x < near) & wheel_high_unloaded)
        self.early_lift |= prematurely_up.any(-1)

        self.entry_x = torch.where(body_up[:, None], state.wheel_body_x, self.entry_x)
        self.entry_gap = torch.where(body_up[:, None], gap, self.entry_gap)
        self.knee_at_lift = torch.where(wheels_up[:, None], state.knee, self.knee_at_lift)
        self.hip_at_tuck = torch.where(knees_folded[:, None], state.hip, self.hip_at_tuck)

        on_deck = ((wheel_x >= near) & (wheel_x <= near+p["length_m"]) & (wheel_y.abs() < deck_width)
                   & ((state.wheel_bottom-rise[:, None]).abs() < j["landing_clearance_m"]))
        support = on_deck & loaded
        contact = active & (stage >= 1) & support.any(-1)
        self.touch_time = torch.where(contact & ~self.touch_seen, age, self.touch_time)
        self.touch_seen |= contact
        impact_window = contact & (age <= self.touch_time+c["impact_window_s"])
        force = torch.where(support, world_z_force, 0.).sum(-1)/self.weight
        peak = torch.maximum(self.landing_impact_bw, torch.where(impact_window, force, 0.))
        soft = j["impact_soft_bodyweights"]
        self.interval["impact"] += (peak-soft).clamp_min(0.)-(self.landing_impact_bw-soft).clamp_min(0.)
        self.landing_impact_bw.copy_(peak)

        upright = state.gravity[:, 2] <= -math.cos(math.radians(c["settle_tilt_deg"]))
        height_error = chassis_z-rise-j["standing_height_m"]
        speed_error = state.velocity[:, 0]-self.s.commands[:, 0]
        vz = state.velocity[:, 2]
        landed_under = active & (stage >= 4) & (under & support).all(-1)
        stable = (landed_under & upright & (state.base_force.norm(dim=-1) <= j["force_threshold_n"])
                  & (state.other_force <= j["force_threshold_n"])
                  & (height_error.abs() <= c["settle_height_error_m"])
                  & (speed_error.abs() <= c["settle_speed_error_m_s"])
                  & (vz.abs() <= c["settle_vertical_speed_m_s"]))
        self.support_time = torch.where(stable, self.support_time+self.dt, 0.)
        progress_m = (wheel_x.amin(-1)-near).clamp_min(0.)
        self.progress_m = torch.maximum(self.progress_m, torch.where(landed_under, progress_m, 0.))
        success = (stable & (stage == 4) & (self.support_time >= c["settle_seconds"]-1e-7)
                   & (progress_m >= c["drive_on_margin_m"]) & (self.landing_impact_bw <= c["max_impact_bodyweights"]))
        self.success |= success
        recovery = torch.exp(-((height_error/c["settle_height_error_m"]).square()
                              +(speed_error/c["settle_speed_error_m_s"]).square()
                              +(vz/c["settle_vertical_speed_m_s"]).square()))
        self.interval["recovery"] += torch.where(landed_under & upright, recovery, 0.)*self.dt

        transitions = (body_up, wheels_up, knees_folded, hips_under, success)
        for name, transition in zip(MILESTONES, transitions):
            self.events[name] |= transition
        self.stage = stage+sum(change.long() for change in transitions)

    def finish(self, done, terminated):
        finished = done & self.lanes() & ~self.finished
        self.finish_event |= finished
        self.success &= ~(finished & terminated)
        self.events["success"] &= ~(finished & terminated)
        self.events["failed"] |= finished & ~self.success & ~self.struck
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
                       prefix+"body_push_depth_peak_m": self.body_push_depth_m.amax(),
                       prefix+"landing_impact_peak_bodyweights": self.landing_impact_bw.amax(),
                       prefix+"drive_on_progress_peak_m": self.progress_m.amax()})
        return values
