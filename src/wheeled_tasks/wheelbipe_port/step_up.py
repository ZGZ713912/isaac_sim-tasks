"""Chassis-first step ascent, measured only by the reward and evaluator."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

STEP_UP_REWARD_NAMES = ("platform_progress", "platform_events", "platform_impact", "platform_recovery")
MILESTONES = ("high_stance", "body_up", "wheels_up", "knees_folded", "hips_under")
FULL_ASCENT, KNEE_RECOVERY, HIP_RECOVERY, GROUND_RECOVERY = range(4)
PRACTICE_NAMES = ("full_ascent", "knee_recovery", "hip_recovery", "ground_recovery")
PROGRESS_TERMS = ("approach", "body_push", "wheel_lift", "knee_flex", "hip_return", "deck_support")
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
    practice = platform["recovery_practice"]
    depth = practice["chassis_past_edge_m"]
    gap = practice["wheel_above_belly_m"]
    swept, folded = practice["swept_leg_reach_m"], practice["folded_leg_reach_m"]
    start_deck, full_deck = practice["deck_ramp_updates"]
    settling = practice["passive_settle_s"]
    if (practice["forward_request"] != "sampled_from_reset"
            or not 0 <= practice["enable_update"] <= start_deck < full_deck
            or not 0. < practice["ground_final_fraction"] < 1.
            or not .02 <= settling <= .5 or not math.isclose(settling*50., round(settling*50.))
            or not 0. <= practice["final_fraction"] <= practice["start_fraction"] <= 1.
            or not 0. <= practice["knee_practice_fraction"] <= 1.
            or not 0. < depth[0] <= depth[1] <= .25
            or not 0. < gap[0] <= gap[1] <= .06
            or not .162 <= folded[0] <= folded[1] < swept[0] <= swept[1] <= .377
            or not 0. < practice["spawn_clearance_m"] <= .01):
        raise ValueError("Invalid step-up recovery sampling")
    c = platform["step_up"]
    scales = [v for k, v in c.items() if k not in ("progress_bonuses", "event_bonuses")]
    progress = c["progress_bonuses"]
    if (set(progress) != set(PROGRESS_TERMS)
            or any(not math.isfinite(v) or v <= 0. for v in (*scales, *progress.values()))
            or not c["high_stance_tilt_deg"] <= c["settle_tilt_deg"] < 45.
            or not jump["standing_height_m"] < c["high_stance_height_m"] <= max_stance_height
            or c["high_stance_height_m"]-c["high_stance_height_tolerance_m"] <= jump["standing_height_m"]
            or not c["high_stance_hold_s"] <= c["stand_before_drive_s"]
            or c["stand_before_drive_s"]+c["forward_ramp_s"]+c["settle_seconds"] >= platform["episode_seconds"]
            or c["high_stance_start_radius_m"] >= start[0]-c["body_approach_zone_m"]
            or c["high_stance_max_speed_m_s"] >= speed[0]
            or c["transition_longitudinal_scale"] > 1.
            or c["rim_gate_distance_m"] > .08
            or not c["rim_gate_distance_m"] < c["rim_progress_band_m"] < c["body_approach_zone_m"]
            or c["knee_flex_deg"] >= 70. or c["hip_return_deg"] >= 180.
            or c["drive_on_scale_m"] >= platform["length_m"]
            or c["impact_window_s"] > c["settle_seconds"]
            or c["settle_min_height_m"] >= jump["standing_height_m"]
            or c["settle_nonwheel_load_bodyweights"] >= .5):
        raise ValueError("Invalid step-up phase thresholds or reward scales")
    bonuses = c["event_bonuses"]
    if (set(bonuses) != {"success", "failed"}
            or not 0. < bonuses["success"] <= 2.
            or not -2. <= bonuses["failed"] <= 0.):
        raise ValueError("Invalid step-up event payments")


def recovery_reset_pose(lookup, collision_support, platform, past_edge, rise, leg_reach, wheel_gap, hip_z, wheel_radius):
    """Place a closed-chain pose just above the deck, with its wheels behind the chassis."""
    belly = collision_support.bounds["base_link"][0][2]
    length = leg_reach[:, None].expand(-1, 2)
    wheel_z = belly+wheel_gap[:, None]+wheel_radius
    angle = torch.acos((-(wheel_z-hip_z)/length).clamp(-1., 1.))
    q = lookup.sample(length, angle)
    rotations, positions = collision_support.body_frames(q)
    required_height = []
    for body,(lower, upper) in collision_support.bounds.items():
        rotation = rotations[body]
        center = positions[body]+(rotation@((lower+upper)/2.)[:,None]).squeeze(-1)
        extent = (rotation.abs()@((upper-lower)/2.)[:,None]).squeeze(-1)
        x = center[:,0]+past_edge
        overlaps_top = ((x+extent[:,0] >= 0.) & (x-extent[:,0] <= platform["length_m"])
                        & (center[:,1].abs()-extent[:,1] <= platform["width_m"]/2.))
        surface = torch.where(overlaps_top, rise, 0.)
        required_height.append(surface-center[:,2]+extent[:,2])
    root_z = torch.stack(required_height, dim=-1).amax(-1)+platform["recovery_practice"]["spawn_clearance_m"]
    return q, root_z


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
    pitch_rate: torch.Tensor


class StepUpObserver:
    """Shape physical progress and record the reference motion independently."""
    def __init__(self, schedule, dt, mass):
        self.s, self.dt = schedule, dt
        self.p, self.j = schedule.spec["platform"], schedule.spec["jump"]
        self.c = self.p["step_up"]
        self.passive_settle_s = self.p["recovery_practice"]["passive_settle_s"]
        self.weight = mass*9.81
        self.milestones = {key: torch.zeros_like(mass, dtype=torch.bool) for key in MILESTONES}
        self.events = {key: torch.zeros_like(mass, dtype=torch.bool)
                       for key in (*MILESTONES, *CONTACT_EVENTS, "upper_wheel_support", "both_wheels_on_deck",
                                   "practice_handoff", "practice_supported_handoff",
                                   "physical_done_candidate", "early_termination", "success", "failed")}
        self.interval = {key: torch.zeros_like(mass) for key in ("progress", "impact", "recovery")}
        self.standing = {key: torch.zeros_like(mass) for key in ("support", "height_error_m", "speed_error_m_s")}
        self.progress_weights = mass.new_tensor([self.c["progress_bonuses"][name] for name in PROGRESS_TERMS])
        self.best_progress = mass.new_zeros((len(mass), len(PROGRESS_TERMS)))
        for key in ("riser_touched", "struck", "base_touch", "leg_touch", "early_lift", "success", "finished",
                    "finish_event", "touch_seen", "dual_support_seen", "transitioning", "physical_done_seen",
                    "practice_placed", "practice_started"):
            setattr(self, key, torch.zeros_like(mass, dtype=torch.bool))
        for key in ("entry_x", "rim_proximity", "knee_at_lift", "hip_at_tuck", "tuck_peak", "last_knee", "tuck"):
            setattr(self, key, torch.zeros_like(mass[:, None].expand(-1, 2)))
        self.wheel_was_above_belly = torch.zeros_like(self.entry_x, dtype=torch.bool)
        self.previous_clear = torch.zeros_like(self.wheel_was_above_belly)
        for key in ("support_time", "landing_impact_bw", "touch_time", "progress_m", "body_push_depth_m",
                    "high_stance_time_s", "preparation_height_peak_m", "deck_support_fraction", "transition_weight",
                    "practice_initial_wheel_gap_m"):
            setattr(self, key, torch.zeros_like(mass))

    def reset(self, ids):
        for key, value in vars(self).items():
            if isinstance(value, torch.Tensor) and key not in ("weight", "progress_weights"):
                value[ids] = 0
        for value in (*self.milestones.values(), *self.events.values(), *self.interval.values(), *self.standing.values()):
            value[ids] = 0

    def begin_interval(self):
        self.finish_event.zero_()
        for value in (*self.events.values(), *self.interval.values()):
            value.zero_()

    def lanes(self):
        from .mixed_curriculum import OVER
        return self.s.mask("platform") & (self.s.mode == OVER)

    def passive(self, age):
        return (self.s.step_up_practice != FULL_ASCENT) & (age+1e-7 < self.passive_settle_s)

    def mask_physical_termination(self, terminate):
        lanes = self.lanes()
        masked = lanes & terminate
        self.events["physical_done_candidate"] |= masked & ~self.physical_done_seen
        self.physical_done_seen |= masked
        return terminate & ~lanes

    def _record(self, name, reached, seen):
        first = reached & ~seen
        self.events[name] |= first
        seen |= reached
        return first

    def observe(self, age, state):
        c, p, j = self.c, self.p, self.j
        ground = self.s.step_up_practice == GROUND_RECOVERY
        pre_folded = self.s.step_up_practice == HIP_RECOVERY
        near, rise = p["near_edge_x_m"], torch.where(ground, 0., self.s.rise)
        wheel_x, wheel_y = state.wheel_xy.unbind(-1)
        chassis_x, chassis_y, chassis_z = state.chassis.unbind(-1)
        world_z_force = state.wheel_force[..., 2]
        contact_threshold = j["force_threshold_n"]
        loaded = world_z_force > contact_threshold
        rim_gap = near-(wheel_x+state.wheel_extent_x)
        at_riser = (rim_gap <= c["rim_gate_distance_m"]) & (rim_gap >= -.015) & (wheel_x < near)
        low_wheels = (wheel_x < near) & (state.wheel_bottom.abs() < j["landing_clearance_m"])
        deck_width = p["width_m"]/2
        running = self.lanes() & ~self.finished
        active = running & ~self.passive(age)
        practice = self.s.step_up_practice != FULL_ASCENT
        in_course = (chassis_y.abs() <= deck_width) & (chassis_x <= near+p["length_m"])
        depth = (chassis_x-near).clamp_min(0.)
        body_transfer = (depth/c["body_entry_margin_m"]).clamp(0., 1.)
        body_on_deck = in_course & (body_transfer >= 1.)
        belly_clear = state.belly_z-rise
        base_load = state.base_force.norm(dim=-1)
        leg_load = state.leg_force.norm(dim=-1).sum(-1)
        at_face = (at_riser & (rim_gap <= .006) & (state.wheel_bottom < rise[:, None]-.015))
        force_x = state.wheel_force[..., 0]
        wheel_touch = (at_face & (force_x < -contact_threshold)).any(-1)
        wheel_strike = (at_face & (force_x < -c["wheel_strike_force_n"])).any(-1)
        for event, contact, seen in (("strike", wheel_strike, self.struck),
                                     ("base_touch", base_load > contact_threshold, self.base_touch),
                                     ("leg_touch", leg_load > contact_threshold, self.leg_touch)):
            self._record(event, active & contact, seen)

        body_and_legs = torch.cat((state.base_force[:, None], state.leg_force), dim=1)
        upward_support = ((body_and_legs[..., 2] > contact_threshold)
                          & (body_and_legs[..., 2] > body_and_legs[..., :2].norm(dim=-1))).any(-1)
        low_support = low_wheels & (loaded | upward_support[:, None])
        edge_supported = (at_riser & low_support).all(-1)
        self._record("riser_contact", active & (wheel_touch | (edge_supported & body_on_deck & upward_support)),
                     self.riser_touched)

        under_on_floor = state.wheel_body_x.abs() <= c["wheel_under_chassis_m"]
        over_deck = (wheel_x >= near) & (wheel_x <= near+p["length_m"]) & (wheel_y.abs() < deck_width)
        support = loaded & torch.where(ground[:, None], under_on_floor, over_deck)
        support &= (state.wheel_bottom-rise[:, None]).abs() < j["landing_clearance_m"]
        contact = active & support.any(-1)
        dual_support = active & support.all(-1)
        self.deck_support_fraction = support.float().mean(-1)
        first_touch = self._record("upper_wheel_support", contact, self.touch_seen)
        self._record("both_wheels_on_deck", dual_support, self.dual_support_seen)
        self.touch_time = torch.where(first_touch, age, self.touch_time)

        high_target = c["high_stance_height_m"]
        before_drive = age <= c["stand_before_drive_s"]
        driving = active & in_course & (self.s.commands[:, 0] > 0.)
        runup = driving & ~practice
        manoeuvring = in_course & (driving | (active & practice))
        from_start = chassis_x-self.s.start_x
        ahead = (from_start/(near-self.s.start_x).clamp_min(.01)).clamp(0., 1.)
        upright_score = (-state.gravity[:, 2]).clamp(0., 1.)
        approach_score = torch.where(runup, ahead, 0.)

        # Keep a broader proximity gradient for sending the chassis. Rearward
        # lift uses the closer loaded approach that preceded the sweep.
        rim_band = c["rim_progress_band_m"]
        rim_score = ((rim_band-rim_gap)/(rim_band-c["rim_gate_distance_m"])).clamp(0., 1.)
        rim_score = rim_score * (wheel_y.abs() <= deck_width)
        grounded_rim = torch.where(runup[:, None] & low_support, rim_score, 0.)
        near_rim = ((2.-rim_gap/c["rim_gate_distance_m"]).clamp(0., 1.))* (grounded_rim > 0.)
        rear = ((self.entry_x-state.wheel_body_x)/c["wheel_rear_shift_m"]).clamp(0., 1.)
        self.entry_x = torch.where(near_rim > 0., state.wheel_body_x, self.entry_x)
        self.rim_proximity = torch.maximum(self.rim_proximity, near_rim)

        push_support = grounded_rim.mean(-1)
        self.body_push_depth_m = torch.maximum(self.body_push_depth_m, torch.where(push_support > 0., depth, 0.))
        body_score = -torch.expm1(-depth/c["body_push_scale_m"])*push_support
        lift_height = torch.maximum(rise, state.belly_z+c["wheel_above_belly_m"]).clamp_min(.01)
        clearance = (state.wheel_bottom/lift_height[:, None]).clamp(0., 1.)
        lift_context = self.rim_proximity*body_transfer[:, None]
        lift_score = torch.where(runup, (clearance*lift_context*rear).mean(-1), 0.)
        top_depth = (wheel_x-near).clamp(0., p["length_m"])
        top_depth = torch.where(ground[:, None], 0., top_depth)
        support_score = (support*(.5+.5*(top_depth/c["drive_on_scale_m"]).clamp_max(1.))).mean(-1)

        gap = state.wheel_bottom-state.belly_z[:, None]
        placed = running & practice & ~self.practice_placed
        self.practice_initial_wheel_gap_m = torch.where(placed, gap.amin(-1), self.practice_initial_wheel_gap_m)
        self.practice_placed |= placed
        first_practice = active & practice & ~self.practice_started
        self.practice_started |= first_practice
        self.events["practice_handoff"] |= first_practice
        self.events["practice_supported_handoff"] |= first_practice & upward_support
        transfer = torch.where(practice, 1., lift_context.amax(-1))
        self.transition_weight = active*in_course*transfer*(1.-self.deck_support_fraction)
        self.transitioning = self.transition_weight > 0.
        limb_context = torch.where(practice[:, None], 1., lift_context)
        above_belly = torch.where(ground[:, None], 1., (gap/c["wheel_above_belly_m"]).clamp(0., 1.))
        above = manoeuvring[:, None] & (above_belly > 0.) & (limb_context > 0.)
        ready_at_reset = first_practice[:, None] & pre_folded[:, None]
        first_clear = (above | ready_at_reset) & ~self.wheel_was_above_belly
        self.knee_at_lift = torch.where(first_clear, state.knee, self.knee_at_lift)
        cued_tuck = math.radians(c["knee_flex_deg"])
        knee_change = ((self.last_knee-state.knee)/cued_tuck)*self.wheel_was_above_belly
        legal_fold = above & self.previous_clear
        increment = torch.where(legal_fold, knee_change, knee_change.clamp_max(0.))
        self.tuck = (self.tuck+increment).clamp(0., 1.)
        self.last_knee.copy_(state.knee)
        self.previous_clear.copy_(above)
        self.wheel_was_above_belly |= first_clear
        tuck = self.tuck
        fold = tuck*above_belly*limb_context*manoeuvring[:, None]
        tuck_from_practice = torch.where(pre_folded[:, None],
            (1.-(state.knee-self.knee_at_lift).clamp_min(0.)/cued_tuck).clamp(0., 1.), tuck)
        first_tuck = ((fold > 0.) & (self.tuck_peak == 0.)) | ready_at_reset
        self.hip_at_tuck = torch.where(first_tuck, state.hip, self.hip_at_tuck)
        self.tuck_peak = torch.maximum(self.tuck_peak, torch.where(ready_at_reset, 1., fold))
        knee_score = (fold*~pre_folded[:, None]).mean(-1)
        under_x = (1.-state.wheel_body_x.abs()/(2.*c["wheel_under_chassis_m"])).clamp(0., 1.)
        below_belly = (-gap/c["wheel_below_belly_m"]).clamp(0., 1.)
        hip_delta = self.hip_at_tuck-state.hip
        hip_turn = torch.atan2(hip_delta.sin(), hip_delta.cos()).clamp_min(0.)
        turn = (hip_turn/math.radians(c["hip_return_deg"])).clamp_max(1.)
        hip_score = (under_x*below_belly*turn*tuck_from_practice*self.tuck_peak*limb_context).mean(-1)

        # Each objective pays for improvements independently, once per trial.
        progress = torch.stack((approach_score, body_score, lift_score, knee_score*manoeuvring,
                                hip_score*manoeuvring, support_score), dim=-1)
        best = torch.maximum(self.best_progress, torch.where(active[:, None], progress, 0.))
        paid = (best-self.best_progress)*~first_practice[:, None]
        self.interval["progress"] += (paid*self.progress_weights).sum(-1)
        self.best_progress.copy_(best)

        vz = state.velocity[:, 2]
        near_start = torch.hypot(from_start, chassis_y) <= c["high_stance_start_radius_m"]
        stable_high = (active & ~practice & before_drive & near_start
                       & (upright_score >= math.cos(math.radians(c["high_stance_tilt_deg"])))
                       & (low_wheels & loaded).all(-1) & (base_load <= contact_threshold) & (leg_load <= contact_threshold)
                       & ((chassis_z-high_target).abs() <= c["high_stance_height_tolerance_m"])
                       & (state.velocity[:, :2].norm(dim=-1) <= c["high_stance_max_speed_m_s"])
                       & (vz.abs() <= c["settle_vertical_speed_m_s"]))
        self.high_stance_time_s = torch.where(stable_high, self.high_stance_time_s+self.dt, 0.)
        self.preparation_height_peak_m = torch.maximum(self.preparation_height_peak_m,
            torch.where(active & ~practice & before_drive, chassis_z, 0.))
        self._record("high_stance", self.high_stance_time_s >= c["high_stance_hold_s"]-1e-7,
                     self.milestones["high_stance"])
        self._record("body_up", runup & body_on_deck & edge_supported & (
            belly_clear >= -c["belly_clearance_tolerance_m"]), self.milestones["body_up"])

        # The reference knee and hip sequence is diagnostic. Success and
        # geometric reward also cover other viable ways to reach the deck.
        wheel_lifted = manoeuvring & ~ground & ((gap >= c["wheel_above_belly_m"])
                         & (state.wheel_bottom >= rise[:, None]) & (limb_context > 0.)).all(-1)
        knees_folded = manoeuvring & ((tuck >= 1.) & (above_belly > 0.)).all(-1)
        under = (state.wheel_body_x.abs() <= c["wheel_under_chassis_m"]) & (gap <= -c["wheel_below_belly_m"])
        hips_under = manoeuvring & (self.milestones["knees_folded"] | pre_folded) & (
            under & (turn >= 1.) & (tuck_from_practice >= .6)).all(-1)
        self._record("wheels_up", wheel_lifted, self.milestones["wheels_up"])
        self._record("knees_folded", knees_folded, self.milestones["knees_folded"])
        self._record("hips_under", hips_under, self.milestones["hips_under"])
        early = ((wheel_x < near) & ~loaded & (state.wheel_bottom > c["early_lift_height_m"])
                 & (self.rim_proximity < 1.)).any(-1)
        self.early_lift |= active & ~practice & early

        impact_window = contact & (age <= self.touch_time+c["impact_window_s"])
        force = torch.where(support, world_z_force, 0.).sum(-1)/self.weight
        peak = torch.maximum(self.landing_impact_bw, torch.where(impact_window, force, 0.))
        soft = j["impact_soft_bodyweights"]
        self.interval["impact"] += (peak-soft).clamp_min(0.)-(self.landing_impact_bw-soft).clamp_min(0.)
        self.landing_impact_bw.copy_(peak)

        standing_height = chassis_z-rise
        self.standing["support"].copy_(dual_support)
        self.standing["height_error_m"] = torch.where(dual_support, (standing_height-self.s.height).abs(), 0.)
        self.standing["speed_error_m_s"] = torch.where(dual_support, (state.velocity[:, 0]-self.s.commands[:, 0]).abs(), 0.)
        stable = (dual_support & (upright_score >= math.cos(math.radians(c["settle_tilt_deg"])))
                  & ((base_load+leg_load) <= c["settle_nonwheel_load_bodyweights"]*self.weight)
                  & (standing_height >= c["settle_min_height_m"])
                  & (vz.abs() <= c["settle_vertical_speed_m_s"]))
        self.support_time = torch.where(stable, self.support_time+self.dt, 0.)
        self.progress_m = torch.maximum(self.progress_m, torch.where(dual_support, top_depth.amin(-1), 0.))
        pitch = torch.atan2(state.gravity[:, 0], -state.gravity[:, 2])
        pitch_error = (pitch/math.radians(c["recovery_pitch_scale_deg"])).square()
        pitch_motion = (state.pitch_rate/c["recovery_pitch_rate_scale_rad_s"]).square()
        recovery = self.deck_support_fraction*upright_score*torch.exp(-.5*(pitch_error+pitch_motion))
        self.interval["recovery"] += torch.where(contact, recovery, 0.)*self.dt

    def finish(self, done, terminated):
        finished = done & self.lanes() & ~self.finished
        self.finish_event |= finished
        stable_finish = finished & ~terminated & (self.support_time >= self.c["settle_seconds"]-1e-7)
        self.success |= stable_finish
        self.events["success"] |= stable_finish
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
        peaks = self.best_progress.amax(dim=0)
        values.update({prefix+name+"_progress_fraction_peak": peaks[i] for i,name in enumerate(PROGRESS_TERMS)})
        for kind, name in enumerate(PRACTICE_NAMES):
            finished = self.finish_event & (self.s.step_up_practice == kind)
            values[prefix+name+"_finished_count_per_step"] = finished.sum().float()
            values[prefix+name+"_successful_count_per_step"] = (finished & self.success).sum().float()
        values.update({prefix+"finished_count_per_step": self.finish_event.sum().float(),
                       prefix+"successful_finished_count_per_step": (self.finish_event & self.success).sum().float(),
                       prefix+"early_lift_finished_count_per_step": (self.finish_event & self.early_lift).sum().float(),
                       prefix+"preparation_height_peak_m": self.preparation_height_peak_m.amax(),
                       prefix+"body_push_depth_peak_m": self.body_push_depth_m.amax(),
                       prefix+"landing_impact_peak_bodyweights": self.landing_impact_bw.amax(),
                       prefix+"drive_on_progress_peak_m": self.progress_m.amax()})
        count = self.standing["support"].sum()
        values[prefix+"dual_support_env_count"] = count
        for name in ("height_error_m", "speed_error_m_s"):
            values[prefix+"dual_support_"+name] = self.standing[name].sum()/count.clamp_min(1.)
        return values
