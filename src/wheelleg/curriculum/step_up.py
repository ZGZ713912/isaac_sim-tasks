"""Chassis-first step ascent, measured only by the reward and evaluator."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

GROUND_FOLD_TRACKING = "platform_ground_fold_tracking"
STEP_UP_REWARD_NAMES = ("platform_progress", "platform_events", "platform_impact", "platform_recovery",
                        GROUND_FOLD_TRACKING)
MILESTONES = ("high_stance", "body_up", "wheels_up", "knees_folded", "hips_under")
FULL_ASCENT, KNEE_RECOVERY, HIP_RECOVERY, GROUND_RECOVERY = range(4)
PRACTICE_NAMES = ("full_ascent", "knee_recovery", "hip_recovery", "ground_recovery")
PROGRESS_TERMS = ("approach", "body_push", "wheel_lift", "knee_flex", "hip_return", "deck_support")
CONTACT_EVENTS = ("riser_contact", "strike", "base_touch", "leg_touch")
REWARD_DIAGNOSTICS = (
    *STEP_UP_REWARD_NAMES, "track_height_exp_tight", "track_height_square", "motion_tracking",
    "motion_error", "level_pitch", "flat_orientation_y_v", "level_roll", "joint_torque",
    "leg_joint_acc", "stand_still_lin_vel",
)


def validate_step_up(platform, jump, max_stance_height):
    heights = platform["lane_heights_m"]
    unlock = platform["unlock"]
    speed = platform["speed_range_m_s"]
    start = platform["start_distance_m"]
    near_start = platform["near_start_distance_m"]
    early_near, late_near = platform["near_start_fraction"]
    if (not heights or any(not math.isfinite(h) or not .15 <= h <= .27 for h in heights)
            or not .15 <= unlock["start_height_m"] <= unlock["final_height_m"] <= .27
            or not 0 <= unlock["start_update"] <= unlock["full_update"]
            or not 0. < speed[0] <= speed[1] <= 1.5 or not .45 <= start[0] <= start[1]
            or not .30 <= near_start[0] <= near_start[1] < start[0]
            or not 0. <= late_near <= early_near <= 1.
            or platform["episode_seconds"] < 6. or platform["length_m"] <= 1.
            or platform["width_m"] <= .6 or platform["flat_offset_m"] <= speed[1]*platform["episode_seconds"]+1.):
        raise ValueError("Invalid step-up lanes, drive speeds or unlock schedule")
    practice = platform["recovery_practice"]
    sequence = practice.get("ground_sequence")
    if sequence is not None and (not 0. < sequence["return_knee_tolerance_deg"] <= 10.
            or not 0. < sequence["fold_rod_tolerance_deg"] <= 10.
            or not 0. < sequence["return_rod_length_tolerance_m"] <= .025
            or not math.isfinite(sequence["wheel_contact_friction_multiplier"])
            or sequence["wheel_contact_friction_multiplier"] <= 0.):
        raise ValueError("Invalid ground recovery sequence settings")
    tracking = sequence.get("fold_tracking") if sequence is not None else None
    if tracking is not None and (not 0. < tracking["cost_per_s"] <= 20.
            or not sequence["fold_rod_tolerance_deg"] <= tracking["direction_scale_deg"] <= 90.
            or not .10 <= tracking["folded_rod_reference_m"] <= .20):
        raise ValueError("Invalid ground fold tracking settings")
    depth = practice["chassis_past_edge_m"]
    hip_depth = practice["hip_chassis_past_edge_m"]
    gap = practice["wheel_above_belly_m"]
    swept, folded = practice["swept_leg_reach_m"], practice["folded_leg_reach_m"]
    start_deck, full_deck = practice["deck_ramp_updates"]
    ground_settle = practice["ground_passive_settle_s"]
    deck_settle = practice["deck_passive_settle_s"]
    if (practice["forward_request"] != "sampled_from_reset"
            or not 0 <= practice["enable_update"] <= start_deck < full_deck
            or not 0. < practice["ground_final_fraction"] < 1.
            or not .02 <= deck_settle <= ground_settle <= .5
            or any(not math.isclose(t*50., round(t*50.)) for t in (ground_settle, deck_settle))
            or not 0. <= practice["final_fraction"] <= practice["start_fraction"] <= 1.
            or not 0. <= practice["knee_practice_fraction"] <= 1.
            or not 0. < depth[0] <= depth[1] <= .25
            or not 0. < hip_depth[0] <= hip_depth[1] <= .25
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
            or not 0. < c["transition_roll_scale"] <= 1.
            or not 0. < c["front_contact_reward_fraction"] < 1.
            or not c["rim_progress_band_m"] < c["front_contact_zone_m"] < near_start[0]
            or c["rim_gate_distance_m"] > .08
            or not c["rim_gate_distance_m"] < c["rim_progress_band_m"] < c["body_approach_zone_m"]
            or not 0. < c["folded_knee_angle_deg"] < c["knee_flex_deg"] < 70.
            or c["hip_return_deg"] >= 180.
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


def ground_recovery_wheel_friction(baseline, ground, multiplier):
    """Scale both contact coefficients once from their sampled baseline."""
    return baseline*torch.where(ground, multiplier, 1.)[:, None, None]


def virtual_leg_pose(hip_to_wheel_xz):
    """Sagittal angle (rear-positive from body-down) and length of each virtual rod."""
    x, z = hip_to_wheel_xz.unbind(-1)
    return torch.atan2(-x, -z), torch.hypot(x, z)


def _wrapped_delta(angle, reference):
    delta = angle-reference
    return torch.atan2(delta.sin(), delta.cos())


@dataclass
class StepUpPhysics:
    chassis: torch.Tensor
    belly_z: torch.Tensor
    wheel_xy: torch.Tensor
    wheel_bottom: torch.Tensor
    wheel_extent_x: torch.Tensor
    wheel_body_x: torch.Tensor
    virtual_leg_xz: torch.Tensor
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
        practice = self.p["recovery_practice"]
        self.ground_sequence = practice.get("ground_sequence")
        self.ground_tracking = self.ground_sequence.get("fold_tracking") if self.ground_sequence else None
        deck_settle = practice["deck_passive_settle_s"]
        self.settle_times = mass.new_tensor((0., deck_settle, deck_settle, practice["ground_passive_settle_s"]))
        self.weight = mass*9.81
        self.milestones = {key: torch.zeros_like(mass, dtype=torch.bool) for key in MILESTONES}
        self.events = {key: torch.zeros_like(mass, dtype=torch.bool)
                       for key in (*MILESTONES, *CONTACT_EVENTS, "front_riser_contact",
                                   "upper_wheel_support", "both_wheels_on_deck",
                                   "ground_wheel_support", "both_wheels_under_on_ground",
                                   "practice_handoff", "practice_supported_handoff", "deck_clear_at_handoff",
                                   "physical_done_candidate", "early_termination", "success", "failed")}
        if self.ground_sequence is not None:
            for key in ("ground_fold_ready", "ground_hip_return", "ground_balance_started"):
                self.events[key] = torch.zeros_like(mass, dtype=torch.bool)
        self.interval = {key: torch.zeros_like(mass) for key in ("impact", "recovery", "ground_fold_tracking")}
        self.standing = {key: torch.zeros_like(mass) for key in ("height_error_m", "speed_error_m_s")}
        self.standing["support"] = torch.zeros_like(mass, dtype=torch.bool)
        self.progress_weights = mass.new_tensor([self.c["progress_bonuses"][name] for name in PROGRESS_TERMS])
        self.best_progress = mass.new_zeros((len(mass), len(PROGRESS_TERMS)))
        self.progress_payment = torch.zeros_like(self.best_progress)
        for key in ("riser_touched", "struck", "base_touch", "leg_touch", "early_lift", "success", "finished",
                    "finish_event", "touch_seen", "dual_support_seen", "transitioning", "physical_done_seen",
                    "practice_placed", "practice_started", "upper_support_now", "front_touched",
                    "knees_near_extended_stop", "wheel_below_rim", "ground_folded", "ground_balancing",
                    "ground_returned", "ground_returning", "ground_retry_fold", "ground_fold_active",
                    "ground_fold_candidate"):
            setattr(self, key, torch.zeros_like(mass, dtype=torch.bool))
        for key in ("entry_x", "rim_proximity", "knee_at_lift", "hip_at_tuck", "wheel_x_at_tuck",
                    "tuck_peak", "last_knee", "tuck", "ground_knee_start", "ground_rod_angle_start",
                    "ground_rod_length_start", "ground_rod_angle_at_fold", "ground_rod_length_at_fold",
                    "ground_knee_at_fold", "ground_fold_depth"):
            setattr(self, key, torch.zeros_like(mass[:, None].expand(-1, 2)))
        self.wheel_was_above_belly = torch.zeros_like(self.entry_x, dtype=torch.bool)
        self.previous_clear = torch.zeros_like(self.wheel_was_above_belly)
        for key in ("support_time", "landing_impact_bw", "touch_time", "progress_m", "body_push_depth_m",
                    "high_stance_time_s", "preparation_height_peak_m", "support_fraction", "transition_weight",
                    "height_transition_weight", "posture_transition_weight", "front_contact_x",
                    "practice_initial_wheel_gap_m", "practice_handoff_wheel_gap_m", "ground_fold_rod_error_deg",
                    "ground_fold_worst_knee_deg", "ground_fold_min_shorten_m"):
            setattr(self, key, torch.zeros_like(mass))

    def reset(self, ids):
        for key, value in vars(self).items():
            if isinstance(value, torch.Tensor) and key not in ("weight", "progress_weights", "settle_times"):
                value[ids] = 0
        for value in (*self.milestones.values(), *self.events.values(), *self.interval.values(), *self.standing.values()):
            value[ids] = 0

    def begin_interval(self):
        self.finish_event.zero_()
        self.progress_payment.zero_()
        for value in (*self.events.values(), *self.interval.values()):
            value.zero_()

    def lanes(self):
        from wheelleg.curriculum.mixed import OVER
        return self.s.mask("platform") & (self.s.mode == OVER)

    def forward_motion(self, velocity, heading, body_speed):
        """Use the signed approach axis and facing direction for obstacle lanes."""
        approach = self.s.mask("platform") & (self.s.step_up_practice != GROUND_RECOVERY)
        facing = ((1.+heading[:, 0])*.5).clamp(0., 1.)
        return torch.where(approach, velocity[:, 0], body_speed), torch.where(approach, facing, 1.)

    def passive_duration(self, ids=None):
        mode = self.s.step_up_practice if ids is None else self.s.step_up_practice[ids]
        return self.settle_times[mode]

    def passive(self, age):
        return age+1e-7 < self.passive_duration()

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

    def _ground_progress(self, state, active, first_practice, dual_support):
        # 40 degrees is the mechanical reference for the score, not a stage gate.
        knee_tolerance = math.radians(self.ground_sequence["return_knee_tolerance_deg"])
        rod_tolerance = math.radians(self.ground_sequence["fold_rod_tolerance_deg"])
        length_tolerance = self.ground_sequence["return_rod_length_tolerance_m"]
        knee = state.knee.clamp_min(0.)
        angle, length = virtual_leg_pose(state.virtual_leg_xz)
        self.ground_knee_start = torch.where(first_practice[:, None], knee, self.ground_knee_start)
        self.ground_rod_angle_start = torch.where(first_practice[:, None], angle, self.ground_rod_angle_start)
        self.ground_rod_length_start = torch.where(first_practice[:, None], length, self.ground_rod_length_start)
        shortened = self.ground_rod_length_start-length
        offset = _wrapped_delta(self.ground_rod_angle_start, angle)
        angle_error = offset.abs()
        turn_from_start = offset*self.ground_rod_angle_start.sign()
        direction_held = (angle_error <= rod_tolerance).all(-1)
        knee_delta = (self.ground_knee_start-knee)/self.ground_knee_start.clamp_min(knee_tolerance)
        bilateral_shrink = ((shortened > 0.) & (knee_delta > 0.)).all(-1)
        tracking = self.ground_tracking
        reference = tracking["folded_rod_reference_m"] if tracking is not None else .162
        span = (self.ground_rod_length_start-reference).clamp_min(.01)
        rod_delta = shortened/span
        depth = torch.minimum(knee_delta.clamp(0., 1.), rod_delta.clamp(0., 1.))

        moving = active & ~self.ground_balancing
        folding = moving & ~self.ground_returning
        shape_held = (((knee-self.ground_knee_at_fold).abs() <= knee_tolerance)
                      & ((length-self.ground_rod_length_at_fold).abs() <= length_tolerance)).all(-1)
        toward_down = (turn_from_start > 0.) & (angle.abs() < self.ground_rod_angle_start.abs())
        turn_started = ((turn_from_start > rod_tolerance) & toward_down).any(-1)
        turn_started &= (toward_down | (angle_error <= rod_tolerance)).all(-1)
        # Stay in fold while aligned, refreshing the shape as the robot retracts.
        # To start the swing there must be an actual prior bilateral fold, and
        # the robot must still have that shape as it starts turning toward body-down.
        enter_return = (folding & ~self.ground_retry_fold & self.ground_fold_candidate
                        & turn_started & shape_held & bilateral_shrink)
        lost_fold = moving & self.ground_returning & ~shape_held
        near_start = (direction_held & (shortened.abs() <= length_tolerance).all(-1)
                      & ((knee-self.ground_knee_start).abs() <= knee_tolerance).all(-1))
        self.ground_retry_fold = ((self.ground_retry_fold & ~(folding & near_start))
                                  | (folding & ~direction_held & ~enter_return) | lost_fold)
        valid_fold = folding & direction_held & ~self.ground_retry_fold
        candidate = valid_fold & bilateral_shrink
        self._record("ground_fold_ready", candidate, self.ground_folded)
        self.ground_fold_candidate = candidate
        self.ground_rod_angle_at_fold = torch.where(candidate[:, None], angle, self.ground_rod_angle_at_fold)
        self.ground_rod_length_at_fold = torch.where(candidate[:, None], length, self.ground_rod_length_at_fold)
        self.ground_knee_at_fold = torch.where(candidate[:, None], knee, self.ground_knee_at_fold)
        self.ground_fold_depth = torch.where(candidate[:, None], depth, self.ground_fold_depth)
        returning = moving & ((self.ground_returning & shape_held) | enter_return)
        self.ground_returning = (self.ground_returning & ~lost_fold) | enter_return
        direction_quality = (1.-(angle_error/rod_tolerance).square()).clamp(0., 1.)
        fold = (depth*direction_quality).amin(-1)
        if tracking is not None:
            ang_cost = angle_error/(angle_error+math.radians(tracking["direction_scale_deg"]))
            fold_error = 1.+ang_cost-(1.-ang_cost)*depth
            # After a miss, reward returning to the original aligned pose, not
            # shortening at a different angle or holding a fold that cannot advance.
            retry_error = 1.+ang_cost+.5*(rod_delta.abs().clamp_max(1.)+knee_delta.abs().clamp_max(1.))
            live_error = torch.where(self.ground_retry_fold, retry_error.mean(-1), fold_error.mean(-1))
            # Turning early cannot erase the unused fold credit. Use the shape
            # when leaving the fold axis, even after the legs extend to stand.
            committed = self.ground_returning | self.ground_balancing
            cost = torch.where(committed, 1.-self.ground_fold_depth.mean(-1), live_error)
            self.interval["ground_fold_tracking"] -= torch.where(active, cost, 0.)*(tracking["cost_per_s"]*self.dt)

        # Reward angular progress immediately, even when the initial swing makes |wheel x| larger.
        start_angle = self.ground_rod_angle_at_fold
        toward_down = _wrapped_delta(start_angle, angle)*start_angle.sign() > 0.
        swing = ((start_angle.abs()-angle.abs())/start_angle.abs().clamp_min(rod_tolerance)).clamp(0., 1.)
        swing = (swing*toward_down*self.ground_fold_depth).amin(-1)
        self._record("ground_hip_return", returning & (swing > 0.), self.ground_returned)
        at_body = ((state.wheel_body_x.abs() <= self.c["wheel_under_chassis_m"])
                   & (state.virtual_leg_xz[..., 1] < 0.)).all(-1)
        self._record("ground_balance_started", returning & at_body & (swing > 0.) & dual_support,
                     self.ground_balancing)
        self.ground_fold_active = folding & ~enter_return
        self.ground_fold_rod_error_deg = torch.rad2deg(angle_error.amax(-1))
        self.ground_fold_worst_knee_deg = 40.+torch.rad2deg(state.knee.amax(-1))
        self.ground_fold_min_shorten_m = shortened.amin(-1)
        return fold*valid_fold, swing*returning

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
        entry = chassis_x-near
        depth = entry.clamp_min(0.)
        body_transfer = (depth/c["body_entry_margin_m"]).clamp(0., 1.)
        body_on_deck = in_course & (body_transfer >= 1.)
        belly_clear = state.belly_z-rise
        base_load = state.base_force.norm(dim=-1)
        leg_load = state.leg_force.norm(dim=-1).sum(-1)
        at_face = (at_riser & (rim_gap <= .006) & (state.wheel_bottom < rise[:, None]-.015))
        force_x = state.wheel_force[..., 0]
        face_load = at_face & (force_x < -contact_threshold)
        wheel_touch = face_load.any(-1)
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
        plane_contact = loaded & ((state.wheel_bottom-rise[:, None]).abs() < j["landing_clearance_m"])
        support = plane_contact & torch.where(ground[:, None], under_on_floor, over_deck)
        contact = active & support.any(-1)
        dual_support = active & support.all(-1)
        self.support_fraction = support.float().mean(-1)
        self.upper_support_now = contact & ~ground
        first_touch = contact & ~self.touch_seen
        first_dual = dual_support & ~self.dual_support_seen
        self.events["upper_wheel_support"] |= first_touch & ~ground
        self.events["both_wheels_on_deck"] |= first_dual & ~ground
        self.events["ground_wheel_support"] |= first_touch & ground
        self.events["both_wheels_under_on_ground"] |= first_dual & ground
        self.touch_seen |= contact
        self.dual_support_seen |= dual_support
        self.touch_time = torch.where(first_touch, age, self.touch_time)

        high_target = c["high_stance_height_m"]
        before_drive = age <= c["stand_before_drive_s"]
        driving = active & in_course & (self.s.commands[:, 0] > 0.)
        runup = driving & ~practice
        manoeuvring = in_course & (driving | (active & practice))
        front_zone = c["front_contact_zone_m"]
        front_contact = runup & (entry >= -front_zone) & (entry < 0.) & (state.base_force[:, 0] < -contact_threshold)
        first_front = self._record("front_riser_contact", front_contact, self.front_touched)
        self.front_contact_x = torch.where(first_front, entry, self.front_contact_x)
        front_progress = ((entry-self.front_contact_x)/(-self.front_contact_x).clamp_min(.01)).clamp(0., 1.)
        front_progress *= self.front_touched & runup
        from_start = chassis_x-self.s.start_x
        ahead = (from_start/(near-self.s.start_x).clamp_min(.01)).clamp(0., 1.)
        upright_score = (-state.gravity[:, 2]).clamp(0., 1.)
        approach_score = torch.where(runup, ahead, 0.)

        # Keep a broader proximity gradient for sending the chassis. Rearward
        # lift uses the closer loaded approach that preceded the sweep.
        rim_band = c["rim_progress_band_m"]
        rim_score = ((rim_band-rim_gap)/(rim_band-c["rim_gate_distance_m"])).clamp(0., 1.)
        rim_score = rim_score * (wheel_y.abs() <= deck_width)
        body_supported = upward_support & (belly_clear >= -c["belly_clearance_tolerance_m"])
        rim_support = low_support | face_load | (at_riser & body_supported[:, None])
        supported_rim = torch.where(runup[:, None] & rim_support, rim_score, 0.)
        near_rim = ((2.-rim_gap/c["rim_gate_distance_m"]).clamp(0., 1.))*(supported_rim > 0.)
        forward_anchor = (near_rim > 0.) & ((self.rim_proximity == 0.) | (state.wheel_body_x > self.entry_x))
        self.entry_x = torch.where(forward_anchor, state.wheel_body_x, self.entry_x)
        self.rim_proximity = torch.maximum(self.rim_proximity, near_rim)
        rear = ((self.entry_x-state.wheel_body_x)/c["wheel_rear_shift_m"]).clamp(0., 1.)

        held_rim = self.rim_proximity*(runup & body_on_deck & body_supported)[:, None]
        push_support = torch.maximum(supported_rim, held_rim).mean(-1)
        push_support = torch.maximum(push_support, (self.front_touched & runup & body_on_deck & body_supported).float())
        self.body_push_depth_m = torch.maximum(self.body_push_depth_m, torch.where(push_support > 0., depth, 0.))
        front_share = c["front_contact_reward_fraction"]*self.front_touched
        body_score = front_share*front_progress-(1.-front_share)*torch.expm1(-depth/c["body_push_scale_m"])*push_support
        lift_height = torch.maximum(rise, state.belly_z+c["wheel_above_belly_m"]).clamp_min(.01)
        clearance = (state.wheel_bottom/lift_height[:, None]).clamp(0., 1.)
        margin = c["body_entry_margin_m"]
        supported_entry = ((entry+margin)/(2.*margin)).clamp(0., 1.)*body_supported
        lift_context = self.rim_proximity*torch.maximum(body_transfer, supported_entry)[:, None]
        runup_lift = (clearance*lift_context*rear).mean(-1)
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
        minimum_gap = gap.amin(-1)
        self.practice_handoff_wheel_gap_m = torch.where(first_practice, minimum_gap, self.practice_handoff_wheel_gap_m)
        self.events["deck_clear_at_handoff"] |= first_practice & ~ground & (minimum_gap > 0.)
        transfer = torch.where(practice, 1., lift_context.amax(-1))
        self.transition_weight = active*in_course*transfer*(1.-self.support_fraction)
        self.transitioning = self.transition_weight > 0.
        front_blend = ((entry+front_zone)/(front_zone-c["rim_progress_band_m"])).clamp(0., 1.)
        limb_context = torch.where(practice[:, None], 1., lift_context)
        above_belly = torch.where(ground[:, None], 1., (gap/c["wheel_above_belly_m"]).clamp(0., 1.))
        deck_lift = (above_belly*((state.wheel_bottom-rise[:, None])/c["wheel_above_belly_m"]).clamp(0., 1.)).mean(-1)
        lift_score = torch.where(runup, runup_lift, torch.where(practice & ~ground & in_course, deck_lift, 0.))
        above = manoeuvring[:, None] & (above_belly > 0.) & (limb_context > 0.)
        ready_at_reset = first_practice[:, None] & pre_folded[:, None]
        first_clear = (above | ready_at_reset) & ~self.wheel_was_above_belly
        self.knee_at_lift = torch.where(first_clear, state.knee, self.knee_at_lift)
        cued_tuck = math.radians(c["knee_flex_deg"])
        fold_range = (self.knee_at_lift-math.radians(c["folded_knee_angle_deg"])).clamp_min(cued_tuck)
        knee_change = ((self.last_knee-state.knee)/fold_range)*self.wheel_was_above_belly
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
        self.wheel_x_at_tuck = torch.where(first_tuck, state.wheel_body_x, self.wheel_x_at_tuck)
        self.tuck_peak = torch.maximum(self.tuck_peak, torch.where(ready_at_reset, 1., fold))
        knee_score = (fold*~pre_folded[:, None]).mean(-1)
        under_x = (1.-state.wheel_body_x.abs()/(2.*c["wheel_under_chassis_m"])).clamp(0., 1.)
        below_belly = (-gap/c["wheel_below_belly_m"]).clamp(0., 1.)
        under_body = under_x*below_belly
        on_support_plane = plane_contact & (ground[:, None] | over_deck)
        recovery_load = (under_body*on_support_plane).amax(-1)
        self.height_transition_weight = self.transition_weight*(1.-recovery_load)
        under_margin = 2.*(1.-state.wheel_body_x.abs()/c["wheel_under_chassis_m"]).clamp(0., .5)
        bilateral_under = (under_margin*below_belly).amin(-1)
        carried_weight = (torch.where(on_support_plane, world_z_force, 0.).sum(-1)/self.weight).clamp(0., 1.)
        pitch_release = (active & in_course & (practice | (runup & (transfer > 0.)))).float()
        pitch_release = torch.maximum(pitch_release, front_blend*(self.front_touched & runup))
        self.posture_transition_weight = pitch_release*(1.-bilateral_under*carried_weight)
        hip_delta = self.hip_at_tuck-state.hip
        hip_turn = torch.atan2(hip_delta.sin(), hip_delta.cos()).clamp_min(0.)
        turn = (hip_turn/math.radians(c["hip_return_deg"])).clamp_max(1.)
        return_distance = (-self.wheel_x_at_tuck).clamp_min(c["wheel_under_chassis_m"])
        return_progress = ((state.wheel_body_x-self.wheel_x_at_tuck)/return_distance).clamp(0., 1.)
        rim_crossing = (-rim_gap/state.wheel_extent_x.clamp_min(.01)).clamp(0., 1.)
        rim_clearance = (1.+(state.wheel_bottom-rise[:, None])/c["rim_return_clearance_band_m"]).clamp(0., 1.)
        cleared_rim = torch.where(ground[:, None], 1., rim_crossing*rim_clearance)
        placement = return_progress*(.45+.35*cleared_rim+.20*under_body)
        tuck_quality = torch.minimum(tuck_from_practice, self.tuck_peak)
        hip_score = (placement*turn*tuck_quality*limb_context).mean(-1)
        if self.ground_sequence is not None:
            ground_active = active & ground
            ground_fold, ground_hip = self._ground_progress(
                state, ground_active, first_practice & ground, dual_support & ground)
            knee_score = torch.where(ground, ground_fold, knee_score)
            hip_score = torch.where(ground, ground_hip, hip_score)
            support_score = torch.where(ground & ~self.ground_balancing, 0., support_score)
            before_balance = ground_active & ~self.ground_balancing
            self.posture_transition_weight = torch.where(ground_active, before_balance.float(), self.posture_transition_weight)
            self.height_transition_weight = torch.where(ground_active, before_balance.float(), self.height_transition_weight)

        # Each objective pays for improvements independently, once per trial.
        progress = torch.stack((approach_score, body_score, lift_score, knee_score*manoeuvring,
                                hip_score*manoeuvring, support_score), dim=-1)
        best = torch.maximum(self.best_progress, torch.where(active[:, None], progress, 0.))
        paid = (best-self.best_progress)*~first_practice[:, None]
        self.progress_payment += paid*self.progress_weights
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
        knees_folded = manoeuvring & ((tuck*fold_range >= cued_tuck-1.e-6) & (above_belly > 0.)).all(-1)
        under = (state.wheel_body_x.abs() <= c["wheel_under_chassis_m"]) & (gap <= -c["wheel_below_belly_m"])
        retained = torch.where(pre_folded[:, None], tuck_from_practice >= .6, tuck*fold_range >= .6*cued_tuck)
        hips_under = manoeuvring & (self.milestones["knees_folded"] | pre_folded) & (
            under & (turn >= 1.) & retained).all(-1)
        self._record("wheels_up", wheel_lifted, self.milestones["wheels_up"])
        self._record("knees_folded", knees_folded, self.milestones["knees_folded"])
        self._record("hips_under", hips_under, self.milestones["hips_under"])
        self.knees_near_extended_stop = manoeuvring & ~dual_support & (state.knee >= math.radians(68.)).all(-1)
        self.wheel_below_rim = (manoeuvring & ~ground
                               & (at_riser & (state.wheel_bottom < rise[:,None]-.015)).any(-1))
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
        if self.ground_sequence is not None:
            stable &= ~ground | self.ground_balancing
        self.support_time = torch.where(stable, self.support_time+self.dt, 0.)
        self.progress_m = torch.maximum(self.progress_m, torch.where(dual_support, top_depth.amin(-1), 0.))
        pitch = torch.atan2(state.gravity[:, 0], -state.gravity[:, 2])
        pitch_error = (pitch/math.radians(c["recovery_pitch_scale_deg"])).square()
        pitch_motion = (state.pitch_rate/c["recovery_pitch_rate_scale_rad_s"]).square()
        pitch_weight = 1.-self.posture_transition_weight
        recovery = self.support_fraction*(1.-pitch_weight*(1.-upright_score))
        recovery *= torch.exp(-.5*pitch_weight*(pitch_error+pitch_motion))
        recovery_contact = contact if self.ground_sequence is None else contact & (~ground | self.ground_balancing)
        self.interval["recovery"] += torch.where(recovery_contact, recovery, 0.)*self.dt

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
        return dict(platform_progress=self.progress_payment.sum(-1)/policy_dt, platform_events=events/policy_dt,
                     platform_impact=-j["dense_scale"]*i["impact"]/j["impact_scale_bodyweights"]/policy_dt,
                     platform_recovery=self.c["supported_recovery_reward_per_s"]*i["recovery"]/policy_dt,
                     platform_ground_fold_tracking=i["ground_fold_tracking"]/policy_dt)

    def adjust_posture_terms(self, terms, pitch_rate):
        # Ordinary level bonuses and costs assume wheel support. Allow a rocking
        # chassis to recover, then restore their full weight as it gets onto the wheels.
        pitch = 1.-self.posture_transition_weight
        roll = 1.-(1.-self.c["transition_roll_scale"])*self.posture_transition_weight
        for scale, names in (
                (pitch, ("level_pitch", "flat_orientation_y", "flat_orientation_y_v", "flat_orientation_y_exp",
                         "flat_pitch_l1", "flat_pitch_tanh")),
                (roll, ("level_roll", "flat_orientation_x", "flat_orientation_x_v", "flat_orientation_x_exp"))):
            for name in names:
                if name in terms:
                    terms[name] = terms[name]*scale
        if "ang_vel_xy" in terms:
            terms["ang_vel_xy"] = (terms["ang_vel_xy"]-self.posture_transition_weight*pitch_rate.square()).clamp_min(0.)

    def reward_metrics(self, paid_terms, age, numerical_reset):
        from wheelleg.eval.diagnostics import grouped_sum

        active = self.lanes() & ~self.passive(age) & ~numerical_reset
        terms = tuple(name for name in REWARD_DIAGNOSTICS if name in paid_terms)
        values = torch.cat((torch.stack((active, self.knees_near_extended_stop, self.wheel_below_rim,
                            *(paid_terms[name] for name in terms)), dim=-1), self.progress_payment), dim=-1)
        totals = grouped_sum(self.s.step_up_practice, values*active[:,None], len(PRACTICE_NAMES))
        labels = ("samples", "knees_at_extension_envs", "wheel_below_rim_envs",
                  *terms, *("progress_"+name for name in PROGRESS_TERMS))
        return {f"StepUp/reward/{name}/{label}_sum_per_step": totals[i,j]
                for i,name in enumerate(PRACTICE_NAMES) for j,label in enumerate(labels)}

    def metrics(self):
        prefix = "StepUp/"
        values = {prefix+name+"_count_per_step": event.sum().float() for name, event in self.events.items()}
        if self.ground_sequence is not None:
            folding = self.ground_fold_active
            count = folding.sum().float()
            values[prefix+"ground_fold/env_count"] = count
            values[prefix+"ground_fold/retry_env_count"] = (folding & self.ground_retry_fold).sum().float()
            committed = self.ground_returning | self.ground_balancing
            values[prefix+"ground_fold/committed_depth_fraction_mean"] = torch.where(
                committed, self.ground_fold_depth.amin(-1), 0.).sum()/committed.sum().clamp_min(1)
            for label in ("rod_error_deg", "worst_knee_deg", "min_shorten_m"):
                signal = getattr(self, "ground_fold_"+label)
                values[prefix+"ground_fold/"+label+"_mean"] = torch.where(folding, signal, 0.).sum()/count.clamp_min(1.)
        peaks = self.best_progress.amax(dim=0)
        values.update({prefix+name+"_progress_fraction_peak": peaks[i] for i,name in enumerate(PROGRESS_TERMS)})
        for kind, name in enumerate(PRACTICE_NAMES):
            finished = self.finish_event & (self.s.step_up_practice == kind)
            values[prefix+name+"_finished_count_per_step"] = finished.sum().float()
            values[prefix+name+"_successful_count_per_step"] = (finished & self.success).sum().float()
            if kind == FULL_ASCENT:
                for event in (*MILESTONES, "riser_contact", "front_riser_contact"):
                    full_event = (self.s.step_up_practice == kind) & self.events[event]
                    values[prefix+name+"_"+event+"_count_per_step"] = full_event.sum().float()
            elif kind in (KNEE_RECOVERY, HIP_RECOVERY):
                handoff = (self.s.step_up_practice == kind) & self.events["practice_handoff"]
                values[prefix+name+"_handoff_count_per_step"] = handoff.sum().float()
                values[prefix+name+"_clear_handoff_count_per_step"] = (handoff & self.events["deck_clear_at_handoff"]).sum().float()
                values[prefix+name+"_handoff_min_wheel_gap_sum_m_per_step"] = (self.practice_handoff_wheel_gap_m*handoff).sum()
        values.update({prefix+"finished_count_per_step": self.finish_event.sum().float(),
                       prefix+"successful_finished_count_per_step": (self.finish_event & self.success).sum().float(),
                       prefix+"early_lift_finished_count_per_step": (self.finish_event & self.early_lift).sum().float(),
                       prefix+"preparation_height_peak_m": self.preparation_height_peak_m.amax(),
                       prefix+"body_push_depth_peak_m": self.body_push_depth_m.amax(),
                       prefix+"landing_impact_peak_bodyweights": self.landing_impact_bw.amax(),
                       prefix+"drive_on_progress_peak_m": self.progress_m.amax()})
        count = self.standing["support"].sum()
        values[prefix+"dual_support_env_count"] = count.float()
        for name in ("height_error_m", "speed_error_m_s"):
            values[prefix+"dual_support_"+name] = self.standing[name].sum()/count.clamp_min(1.)
        ground = self.s.step_up_practice == GROUND_RECOVERY
        for surface, mode in (("ground", ground), ("deck", ~ground)):
            count = (self.standing["support"] & mode).sum()
            support_prefix = prefix+surface+"_dual_support_"
            values[support_prefix+"env_count"] = count.float()
            for name in ("height_error_m", "speed_error_m_s"):
                values[support_prefix+name] = (self.standing[name]*mode).sum()/count.clamp_min(1.)
        return values
