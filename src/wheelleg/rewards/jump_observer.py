"""Jump and platform contact-driven episode observers and reward calculators."""
from __future__ import annotations

import math
import torch

from wheelleg.curriculum.validation import DRIVE_OFF, FLAT, OVER

class JumpObserver:
    """Physical events affect payment only, never command references or timing."""
    def __init__(self, schedule, dt, mass):
        self.schedule, self.dt = schedule, dt
        self.j = schedule.spec["jump"]
        self.weight = mass*9.81
        z = schedule.height
        for name in ("air_time", "stable_time", "peak_height", "force_peak", "interval_force_peak"):
            setattr(self, name, torch.zeros_like(z))
        # v3 air shaping is relative to the two wheel-to-chassis leg-length
        # proxies at physical flight onset. This makes the target reachable for
        # the current mechanism and prevents one wheel from earning a bilateral
        # tuck payment by itself.
        self.release_leg_length = torch.zeros_like(z)
        self.release_leg_lengths = torch.zeros(z.shape[0], 2, device=z.device, dtype=z.dtype)
        self.max_bilateral_tuck_delta = torch.zeros_like(z)
        self.apex_hold_time = torch.zeros_like(z)
        self.apex_seen = torch.zeros_like(z,dtype=torch.bool)
        self.extension_started = torch.zeros_like(z,dtype=torch.bool)
        self.last_air_alignment = torch.zeros_like(z)
        self.last_air_tuck = torch.zeros_like(z)
        self.last_air_extension = torch.zeros_like(z)
        self.landing_contact_time = torch.zeros_like(z)
        self.landing_buffer_time = torch.zeros_like(z)
        self.landing_buffer_h0 = torch.zeros_like(z)
        self.landing_buffer_v0 = torch.zeros_like(z)
        self.landing_buffer_acc = torch.zeros_like(z)
        self.landing_buffer_duration = torch.zeros_like(z)
        self.last_landing_buffer_height = torch.zeros_like(z)
        self.last_landing_buffer_velocity = torch.zeros_like(z)
        for name in ("tuck_seen", "landing_buffer_active", "landing_buffer_used", "flown", "landed", "succeeded", "failed", "liftoff_event", "landing_event", "success_event", "timeout_event"):
            setattr(self, name, torch.zeros_like(z, dtype=torch.bool))
        self.sequence = None
        if self.j.get("reward_version", 1) >= 5:
            from wheelleg.rewards.jump_objectives import JumpSequence
            self.sequence = JumpSequence(schedule, dt, mass)

    def reset(self, ids):
        if self.sequence is not None:
            self.sequence.reset(ids)
        for value in vars(self).values():
            if isinstance(value, torch.Tensor) and value is not self.weight:
                value[ids] = 0

    def begin_interval(self):
        if self.sequence is not None:
            self.sequence.begin_interval()
        for name in ("liftoff_event", "landing_event", "success_event", "timeout_event", "interval_force_peak"):
            getattr(self, name).zero_()

    def observe(self, age, height, velocity, gravity, wheel_clearance, wheel_force, nonwheel_force,
                horizontal_speed_error=None, leg_lengths=None, on_top=None, physics=None):
        j, s = self.j, self.schedule
        # Platform requests share the jump physics; tuck/apex gates stay jump-lane only.
        jump, drop, jump_lane = s.requesters(), s.mask("airborne"), s.mask("jump")
        eligible = drop | (jump & (age >= s.delay))
        handover = s.handover_active & ((age - s.delay) >= s.handover_duration)
        eligible &= ~handover
        air = (wheel_clearance > j["clearance_m"]).all(-1) & (wheel_force <= j["force_threshold_n"]).all(-1)
        support = (wheel_clearance < j["landing_clearance_m"]).all(-1) & (wheel_force > j["force_threshold_n"]).all(-1)
        v4 = j.get("reward_version",1) >= 4
        first_air = eligible & air & (self.air_time <= 0.) & ~self.flown
        # A failed provisional flight must not donate a convenient release
        # baseline or a previously compressed leg to the next real takeoff.
        lost_candidate = eligible & ~air & ~self.flown
        touching = (wheel_clearance < j["landing_clearance_m"]).any(-1) & (wheel_force > j["force_threshold_n"]).any(-1)
        phase_vz = velocity[:, 2]
        if self.sequence is not None:
            phase_vz = self.sequence.measure(self, age, air, touching, first_air, lost_candidate,
                wheel_clearance, nonwheel_force, gravity, physics, height=height)
        if v4:
            for name in ("release_leg_length", "max_bilateral_tuck_delta"):
                value = getattr(self,name)
                value[lost_candidate] = 0.
            self.release_leg_lengths[lost_candidate] = 0.
        self.air_time = torch.where(eligible & air, self.air_time+self.dt, 0.)
        liftoff = (jump & ~self.flown & (self.air_time >= j["minimum_air_seconds"]-1e-7)
                   & (phase_vz > j["minimum_release_vz_m_s"]))
        if self.sequence is not None:
            # A reset/preparation rebound is not an actuated jump. Require a
            # measured supported push before the first accepted flight.
            liftoff &= self.sequence.values["push_duration"] > 0.
            if self.sequence.course is not None:
                # Count physical air before speed and recent-support rejection.
                values = self.sequence.values
                values["air_candidate"] |= jump_lane & first_air
                values["sustained_air"] |= jump_lane & (self.air_time >= j["minimum_air_seconds"]-1e-7)
                liftoff &= ~jump_lane | self.sequence.values["supported_launch"]
        self.liftoff_event |= liftoff
        new_flight = liftoff | (drop & (self.air_time >= j["minimum_air_seconds"]-1e-7))
        self.flown |= new_flight
        if v4:
            in_flight = eligible & self.flown & ~self.landed
            new_apex = in_flight & ~self.apex_seen & (phase_vz <= j["flight_ascent_vz_threshold_m_s"])
            self.apex_hold_time = torch.where(in_flight & self.apex_seen,
                self.apex_hold_time+self.dt,self.apex_hold_time)
            self.apex_seen |= new_apex
            ready = (self.apex_hold_time >= j["apex_tuck_hold_seconds"]-1e-7)
            if self.sequence is not None:
                ready = self.sequence.extension_ready(self, wheel_clearance, phase_vz)
            self.extension_started |= in_flight & self.apex_seen & ready
        # Mirror WheelBipe's landing pre-contact window: contact must persist
        # briefly before a reward-only quadratic reference is created. The
        # policy remains the sole controller; no state or force is written.
        contact_window = self.flown & ~self.landing_buffer_used
        self.landing_contact_time = torch.where(
            contact_window & touching,
            self.landing_contact_time + self.dt,
            torch.where(contact_window, torch.zeros_like(self.landing_contact_time),
                        self.landing_contact_time),
        )
        duration = max(float(j.get("landing_buffer_duration_s", .3)), self.dt)
        active_buffer = self.landing_buffer_active
        next_buffer_time = torch.where(
            active_buffer,
            torch.minimum(self.landing_buffer_time + self.dt,
                          torch.full_like(self.landing_buffer_time, duration)),
            self.landing_buffer_time,
        )
        buffer_done = active_buffer & (next_buffer_time >= duration-1e-7)
        self.landing_buffer_time = next_buffer_time
        self.landing_buffer_active &= ~buffer_done
        target_height = float(j.get("landing_buffer_target_height_m", .24))
        can_start_buffer = (
            contact_window & touching
            & ~self.landing_buffer_active
            & (self.landing_contact_time >= float(j.get("landing_buffer_start_contact_s", .02))-1e-7)
            & (velocity[:, 2] < -float(j.get("landing_buffer_min_down_vz_m_s", .2)))
            & (height > target_height+float(j.get("landing_buffer_min_height_margin_m", .02)))
        )
        end_vz = min(float(j.get("landing_buffer_end_vz_m_s", 0.)), 0.)
        buffer_duration = torch.full_like(self.landing_buffer_duration, duration)
        displacement = target_height-height
        ref_v0 = 2.*displacement/duration-end_vz
        acceleration = (end_vz-ref_v0)/duration
        self.landing_buffer_active |= can_start_buffer
        self.landing_buffer_used |= can_start_buffer
        self.landing_buffer_time = torch.where(can_start_buffer,
                                               torch.zeros_like(self.landing_buffer_time),
                                               self.landing_buffer_time)
        self.landing_buffer_h0 = torch.where(can_start_buffer, height, self.landing_buffer_h0)
        self.landing_buffer_v0 = torch.where(can_start_buffer, ref_v0, self.landing_buffer_v0)
        self.landing_buffer_acc = torch.where(can_start_buffer, acceleration, self.landing_buffer_acc)
        self.landing_buffer_duration = torch.where(can_start_buffer, buffer_duration,
                                                   self.landing_buffer_duration)
        if leg_lengths is not None:
            if leg_lengths.shape != (len(self.weight), 2):
                raise ValueError("leg_lengths must have shape (num_envs, 2)")
            # Capture the geometry at the first measured flight sample.  The
            # observer is the only owner of this state; the command reference
            # remains a function of the request clock.
            capture = (first_air if v4 else new_flight) & (self.release_leg_length <= 0.)
            self.release_leg_lengths = torch.where(capture[:, None], leg_lengths.detach(),
                                                   self.release_leg_lengths)
            self.release_leg_length = torch.where(capture, leg_lengths.detach().mean(-1),
                                                  self.release_leg_length)
            in_flight = self.flown & ~self.landed & eligible
            release = torch.where(self.release_leg_lengths > 0., self.release_leg_lengths,
                                  leg_lengths.detach())
            bilateral_delta = (release-leg_lengths.detach()).clamp_min(0.).amin(-1)
            measure_tuck = (eligible & air & ~self.landed) if v4 else in_flight
            self.max_bilateral_tuck_delta = torch.where(
                measure_tuck,
                torch.maximum(self.max_bilateral_tuck_delta, bilateral_delta),
                self.max_bilateral_tuck_delta,
            )
            minimum_tuck = float(j.get("minimum_bilateral_tuck_delta_m", 0.04))
            measured = self.max_bilateral_tuck_delta if v4 else bilateral_delta
            if self.sequence is not None:
                self.tuck_seen |= self.sequence.measure_legs(self, age, in_flight, air, leg_lengths, bilateral_delta)
            else:
                self.tuck_seen |= in_flight & (measured >= minimum_tuck)
        height_sample = eligible
        if self.sequence is not None and self.sequence.course is not None:
            height_sample = eligible & (~jump_lane | (self.flown & ~self.landed & air))
        self.peak_height = torch.where(height_sample, torch.maximum(self.peak_height, height), self.peak_height)
        landing = eligible & self.flown & ~self.landed & touching
        self.landing_event |= landing
        self.landed |= landing
        if self.sequence is not None:
            self.sequence.after_observe(self, new_flight, landing, leg_lengths, wheel_clearance, physics)
        self.force_peak = torch.maximum(self.force_peak, wheel_force.sum(-1)*eligible)
        self.interval_force_peak = torch.maximum(self.interval_force_peak, wheel_force.sum(-1)*eligible)
        speed_error = velocity[:, :2].norm(dim=-1) if horizontal_speed_error is None else horizontal_speed_error
        calm = ((gravity[:, 2] < -math.cos(math.radians(12))) & (speed_error < .15)
                & (velocity[:, 2].abs() < .15) & ((height-j["standing_height_m"]).abs() < .035)
                & (nonwheel_force <= 2.))
        stable = eligible & self.landed & support & calm
        self.stable_time = torch.where(stable, self.stable_time+self.dt, 0.)
        if self.sequence is not None and self.sequence.course is not None:
            if leg_lengths is None:
                raise ValueError("Active jump rewards require measured leg lengths")
            upright = (gravity[:, 2] < -math.cos(math.radians(20))) & (nonwheel_force <= 2.)
            self.sequence.course.observe(self, age, air, support, leg_lengths, bilateral_delta,
                                         speed_error, upright, gravity, physics, wheel_clearance)
        apex_ok = drop | (self.peak_height >= s.apex-.025)
        if "high_jump" in s.spec:
            # Both wheel bottoms at the same physical apex, never a union of peaks.
            apex_ok &= ~s.high_jump | (self.sequence.values["apex_clearance"] >= self.sequence.course.clear_target)
        if s.has_platform:
            # A step jump counts only once both wheels are supported on top;
            # the edge itself enforces the clearance instead of an apex gate.
            over = s.mask("platform") & (s.mode == OVER)
            on_top = torch.zeros_like(over) if on_top is None else on_top
            apex_ok = torch.where(over, on_top, apex_ok)
        tuck_required = bool(j.get("success_requires_tuck", False))
        # Airborne is a passive drop diagnostic and must not be forced through
        # the active-jump tuck gate.  If a caller omits leg geometry, retain
        # the historical observer behavior for v1-v3. V4 fails closed if jump
        # geometry is omitted; the native environment always supplies it.
        if leg_lengths is not None:
            tuck_required_mask = jump_lane if tuck_required else torch.zeros_like(jump_lane)
            tuck_ok = (~tuck_required_mask) | self.tuck_seen
        elif v4:
            tuck_ok = ~jump_lane if tuck_required else torch.ones_like(jump_lane)
        else:
            tuck_ok = torch.ones_like(self.succeeded)
        if self.sequence is not None:
            tuck_ok &= ~jump | self.sequence.success_ready()
            if self.sequence.course is not None:
                from wheelleg.rewards.launch import launch_valid
                tuck_ok &= ~jump_lane | launch_valid(self.sequence.values, self.sequence.course.cfg["launch"])
        if "fast_forward_jump" in s.spec:
            measured = self.sequence.values
            fast = s.fast_jump_vx > 0.
            cfg = s.spec["fast_forward_jump"]
            speed_ok = ((measured["fast_release_vx"]-s.fast_jump_vx).abs() <= cfg["release_tolerance_m_s"])
            speed_ok &= ((measured["fast_touch_vx"]-s.fast_jump_vx).abs() <= cfg["touch_tolerance_m_s"])
            tuck_ok &= ~fast | speed_ok
        success = (eligible & ~self.succeeded & ~self.failed & apex_ok
                    & (self.stable_time >= j["landing_hold_seconds"]-1e-7) & tuck_ok)
        self.success_event |= success
        self.succeeded |= success
        timeout = eligible & ~self.succeeded & ~self.failed & (age >= j["outcome_seconds"])
        # Close the request once. The next ordinary command must not buy a late jump success.
        timeout |= handover & ~self.succeeded & ~self.failed
        self.timeout_event |= timeout
        self.failed |= timeout

    def reward_terms(self, age, height, vz, wheel_body, policy_dt):
        j, s = self.j, self.schedule
        ref = s.reference(age)
        active = ref["active"]
        flight = self.flown & ~self.landed & active
        height_phase = active & ~flight
        height_error = height-ref["height"]
        x_offset = float(j.get("air_alignment_x_offset_m", 0.))
        placement = torch.exp(-((wheel_body[:, :, 0]-x_offset)/.08).square()).mean(-1)
        legs = wheel_body[:, :, (0, 2)].norm(dim=-1)
        self.last_air_alignment.zero_()
        self.last_air_tuck.zero_()
        self.last_air_extension.zero_()
        self.last_landing_buffer_height.zero_()
        self.last_landing_buffer_velocity.zero_()
        landing_buffer_payment = torch.zeros_like(height)
        buffer_active = torch.zeros_like(active, dtype=torch.bool)
        buffer_height_ref = height
        if j.get("reward_version", 1) >= 3:
            # Record geometry once if this observer is being used standalone;
            # the native environment captures it during the physics observer.
            leg_mean = legs.mean(-1)
            first_flight = flight & (self.release_leg_length <= 0.)
            self.release_leg_lengths = torch.where(first_flight[:, None], legs.detach(),
                                                   self.release_leg_lengths)
            self.release_leg_length = torch.where(first_flight, leg_mean.detach(),
                                                  self.release_leg_length)
            release = torch.where(self.release_leg_lengths > 0., self.release_leg_lengths,
                                  leg_mean.detach()[:, None])
            bilateral_delta = (release-legs).clamp_min(0.).amin(-1)
            tuck_target = float(j.get("tuck_target_delta_m", .08))
            tuck_sigma = float(j.get("tuck_sigma_m", .04))
            progress = (bilateral_delta/tuck_target).clamp(0., 1.)
            target_shape = torch.exp(-((bilateral_delta-tuck_target)/tuck_sigma).square())
            tuck = .5*progress+.5*target_shape
            if self.sequence is not None:
                # More retraction must not lose the v4 Gaussian target payment.
                tuck = progress
            if j.get("reward_version",1) >= 4:
                # Early asymmetric progress must receive a gradient, while
                # the event gate continues to require both legs together.
                per_leg_delta = (release-legs).clamp_min(0.)
                per_leg = (.5*(per_leg_delta/tuck_target).clamp(0.,1.)
                    +.5*torch.exp(-((per_leg_delta-tuck_target)/tuck_sigma).square())).mean(-1)
                if self.sequence is not None:
                    per_leg = (per_leg_delta/tuck_target).clamp(0., 1.).mean(-1)
                weight = j["per_leg_progress_weight"]
                tuck = (1.-weight)*tuck+weight*per_leg
            extension_target = float(j.get("landing_extension_delta_m", .03))
            extension_sigma = float(j.get("landing_extension_sigma_m", .03))
            extension = torch.exp(-((bilateral_delta-extension_target)/extension_sigma).square())
            ascent = vz >= float(j.get("flight_ascent_vz_threshold_m_s", 0.))
            # Keep the tucked geometry through the apex and for a short
            # measured hold.  Only after that phase does the descent payment
            # prefer the smaller residual tuck used for landing.
            tuck_phase = ascent | (self.air_time < float(j.get("tuck_hold_seconds", .1)))
            if j.get("reward_version",1) >= 4:
                # Latched in the physical observer; continuous-air resets or
                # a noisy upward rebound cannot restart the tuck stage.
                tuck_phase = ~self.extension_started
            air_alignment_scale = float(j.get("air_alignment_scale", .25))
            air_tuck_scale = float(j.get("air_tuck_scale", 1.))
            air_extension_scale = float(j.get("air_extension_scale", .5))
            self.last_air_alignment = flight.float()*placement
            self.last_air_tuck = flight.float()*tuck_phase.float()*tuck
            self.last_air_extension = flight.float()*(~tuck_phase).float()*extension
            placement = (air_alignment_scale*placement
                         +air_tuck_scale*tuck_phase.float()*tuck
                         +air_extension_scale*(~tuck_phase).float()*extension)
            if self.sequence is not None and self.sequence.course is not None:
                course = self.sequence.course
                align, tuck, extend = course.air_shapes(self, legs, release, self.last_air_alignment)
                self.last_air_alignment = torch.where(course.lane, align, self.last_air_alignment)
                self.last_air_tuck = torch.where(course.lane, tuck, self.last_air_tuck)
                self.last_air_extension = torch.where(course.lane, extend, self.last_air_extension)
                shaped = air_alignment_scale*align + air_tuck_scale*tuck + air_extension_scale*extend
                placement = torch.where(course.lane, shaped, placement)
            buffer_active = self.landing_buffer_active & active
            buffer_duration = self.landing_buffer_duration.clamp_min(policy_dt)
            buffer_t = torch.minimum(self.landing_buffer_time.clamp_min(0.), buffer_duration)
            buffer_height_ref = (self.landing_buffer_h0
                                 +self.landing_buffer_v0*buffer_t
                                 +.5*self.landing_buffer_acc*buffer_t.square())
            buffer_velocity_ref = self.landing_buffer_v0+self.landing_buffer_acc*buffer_t
            height_sigma = float(j.get("landing_buffer_height_sigma_m", .01))
            velocity_sigma = float(j.get("landing_buffer_velocity_sigma_m_s", .25))
            self.last_landing_buffer_height = buffer_active.float()*torch.exp(
                -((height-buffer_height_ref)/height_sigma).square())
            self.last_landing_buffer_velocity = buffer_active.float()*torch.exp(
                -((vz-buffer_velocity_ref)/velocity_sigma).square())
            landing_buffer_payment = (
                float(j.get("landing_buffer_height_scale", 1.)) * self.last_landing_buffer_height
                +float(j.get("landing_buffer_velocity_scale", .5)) * self.last_landing_buffer_velocity
            )
        else:
            target_leg = torch.where(vz > 0, .18, .25)
            placement += torch.exp(-((legs-target_leg[:, None])/.06).square()).mean(-1)
        bonuses = j["event_bonuses"]
        events = (bonuses["liftoff"]*self.liftoff_event+bonuses["landing"]*self.landing_event
                  +bonuses["success"]*self.success_event+bonuses["timeout"]*self.timeout_event)
        if j.get("reward_version", 1) >= 2:
            # Center preparation tracking on an idle robot. Waiting at pre-jump
            # height must never earn the jump reward after a missed push.
            idle_error = s.pre_jump_height-ref["height"]
            tracking = (torch.exp(-(height_error/.035).square())
                        -torch.exp(-(idle_error/.035).square()))
            preparing = active & (ref["crouch"] | ref["push"])
            if self.sequence is not None:
                preparing = active & ref["crouch"]
                if self.sequence.course is not None:
                    # Do not ask an already extending chassis to track a descending reference.
                    preparing &= ~(self.sequence.course.lane & (self.sequence.values["push_duration"] > 0.))
            recovery = active & self.landed
            recovery_height_error = torch.where(buffer_active,
                                                height-buffer_height_ref,
                                                height_error)
            if self.sequence is not None and self.sequence.course is not None:
                # The buffer reference continues during a bounce. Airborne
                # tracking cannot substitute for loaded recovery.
                valid = ~self.sequence.course.lane | self.sequence.values["landing_supported"]
                # An early touchdown must not be rewarded for tracking the airborne height.
                ordinary = self.sequence.course.lane & ~buffer_active
                recovery_height_error = torch.where(ordinary, height - j["standing_height_m"], recovery_height_error)
                recovery = recovery & valid
                landing_buffer_payment = landing_buffer_payment * valid
            missed = active & ref["after_push"] & ~self.flown
            velocity_gain = (torch.exp(-((vz-ref["velocity"])/.5).square())
                             -torch.exp(-(ref["velocity"]/.5).square()))
            progress = (vz/ref["release_velocity"]).clamp(-1., 1.)
            terms = dict(
                jump_height=j["dense_scale"]*(4*preparing*tracking
                    +recovery*(2*torch.exp(-(recovery_height_error/.035).square())-1.)
                    +landing_buffer_payment
                    -j["missed_takeoff_cost_per_second"]*missed),
                jump_push_velocity=j["dense_scale"]*ref["push"]*(6*velocity_gain+4*progress),
                jump_air_placement=j["dense_scale"]*2*flight*placement,
                jump_impact=-j["dense_scale"]*((self.interval_force_peak/self.weight-j["impact_soft_bodyweights"])
                    .clamp_min(0.)/j["impact_scale_bodyweights"]).clamp_max(5.),
                jump_events=events/policy_dt)
            if self.sequence is not None:
                sequence = self.sequence
                terms["jump_push_velocity"] = sequence.values["interval_push_payment"]/policy_dt
                terms["jump_release_energy"] = sequence.values["interval_release_bonus"]/policy_dt
                terms["jump_clearance"] = sequence.values["interval_clearance_payment"]/policy_dt
                if sequence.push_tracking is not None:
                    terms["jump_push_tracking"] = sequence.values["interval_push_tracking"]/policy_dt
                terms["jump_impact"] = -j["dense_scale"]*((sequence.values["interval_landing_force"]/
                    self.weight-j["impact_soft_bodyweights"]).clamp_min(0.)/j["impact_scale_bodyweights"]).clamp_max(5.)
                if sequence.course is not None:
                    sequence.course.adjust(terms, self, policy_dt)
            return terms
        return dict(jump_height=j["dense_scale"]*height_phase*(4*torch.exp(-(height_error/.035).square())
                       -torch.log1p((height_error/.06).square())),
                    jump_push_velocity=j["dense_scale"]*ref["push"]*(6*torch.exp(-((vz-ref["velocity"])/.5).square())
                       -2*(ref["velocity"]-vz).clamp_min(0.)),
                    jump_air_placement=j["dense_scale"]*2*flight*placement,
                    jump_impact=-j["dense_scale"]*((self.interval_force_peak/self.weight-j["impact_soft_bodyweights"])
                       .clamp_min(0.)/j["impact_scale_bodyweights"]).clamp_max(5.),
                    jump_events=events/policy_dt)


class PlatformObserver:
    """Step-up / drive-off payments from true box geometry and contact.

    Reward and diagnostics only: nothing here reaches the actor, the command
    clock or the request trigger. Wheel arrays are (N, 2); positions env-local.
    """
    EVENTS = ("strike_event", "top_land_event", "drop_land_event", "drop_success_event", "drop_timeout_event")

    def __init__(self, schedule, dt, mass):
        self.schedule, self.dt = schedule, dt
        self.p, self.j = schedule.spec["platform"], schedule.spec["jump"]
        self.weight = mass*9.81
        z = schedule.height
        for name in ("drop_stable_time", "drop_clock", "interval_force_peak", "min_clearance"):
            setattr(self, name, torch.zeros_like(z))
        for name in ("seen_top", "top_landed", "struck", "dropped", "drop_landed", "drop_succeeded",
                     "drop_failed", *self.EVENTS):
            setattr(self, name, torch.zeros_like(z, dtype=torch.bool))
        self.min_clearance.fill_(1.)

    def reset(self, ids):
        for value in vars(self).values():
            if isinstance(value, torch.Tensor) and value is not self.weight:
                value[ids] = 0
        self.min_clearance[ids] = 1.

    def begin_interval(self):
        for name in (*self.EVENTS, "interval_force_peak"):
            getattr(self, name).zero_()

    def lanes(self):
        s = self.schedule
        return s.mask("platform") & (s.mode != FLAT)

    def observe(self, age, wheel_xy, wheel_bottom, support, wheel_force, wheel_force_x,
                height, velocity, gravity, speed_error, nonwheel_force):
        """wheel_bottom is height above the floor; support the box height under each wheel."""
        s, p, j = self.schedule, self.p, self.j
        lanes = self.lanes()
        over = lanes & (s.mode == OVER)
        rise = s.rise[:, None]
        clear = wheel_bottom-support
        threshold = j["force_threshold_n"]
        supported = (clear < j["landing_clearance_m"]) & (wheel_force > threshold)
        top = lanes & (support > 0.).all(-1) & supported.all(-1)
        floor = (support <= 0.).all(-1) & supported.all(-1)
        near, radius = p["near_edge_x_m"], j["wheel_radius_m"]
        # Wheel actually against the vertical face: within 5 mm of touching it,
        # below the top edge, and pushed back. Braking friction on the floor
        # further away is not a strike.
        face = ((wheel_xy[..., 0] > near-radius-.005) & (wheel_xy[..., 0] < near)
                & (wheel_bottom < rise-.01) & (wheel_force_x < -p["strike_force_n"])).any(-1)
        strike = over & ~self.struck & ~self.top_landed & face
        self.strike_event |= strike
        self.struck |= strike
        landed_top = over & ~self.top_landed & top
        self.top_land_event |= landed_top
        self.top_landed |= landed_top
        self.seen_top |= top
        near_face = (wheel_xy[..., 0] > near-.25) & (wheel_xy[..., 0] < near+.05)
        gap = torch.where(near_face, wheel_bottom-rise, 1.).amin(-1)
        self.min_clearance = torch.where(over & ~self.top_landed, torch.minimum(self.min_clearance, gap), self.min_clearance)
        # Leaving the box (both wheel centres off it) counts as the drop even if
        # a wheel slides down the far corner instead of flying clear.
        drop = lanes & self.seen_top & ~self.dropped & (support <= 0.).all(-1)
        self.dropped |= drop
        land = self.dropped & ~self.drop_landed & floor
        self.drop_land_event |= land
        self.drop_landed |= land
        self.drop_clock = torch.where(self.dropped, self.drop_clock+self.dt, self.drop_clock)
        calm = ((gravity[:, 2] < -math.cos(math.radians(12))) & (speed_error < .2)
                & (velocity[:, 2].abs() < .15) & ((height-j["standing_height_m"]).abs() < .035)
                & (nonwheel_force <= 2.))
        stable = self.drop_landed & floor & calm
        self.drop_stable_time = torch.where(stable, self.drop_stable_time+self.dt, 0.)
        success = (lanes & self.drop_landed & ~self.drop_succeeded & ~self.drop_failed
                   & (self.drop_stable_time >= j["landing_hold_seconds"]-1e-7))
        self.drop_success_event |= success
        self.drop_succeeded |= success
        timeout = (lanes & self.seen_top & ~self.drop_succeeded & ~self.drop_failed
                   & (age >= p["outcome_seconds"]))
        self.drop_timeout_event |= timeout
        self.drop_failed |= timeout
        window = self.dropped & (self.drop_clock < .5)
        self.interval_force_peak = torch.maximum(self.interval_force_peak, wheel_force.sum(-1)*window)

    def reward_terms(self, age, wheel_xy, wheel_bottom, policy_dt):
        s, p, j = self.schedule, self.p, self.j
        over = self.lanes() & (s.mode == OVER)
        ref = s.reference(age)
        near = p["near_edge_x_m"]
        before, after = p["clearance_zone_m"]
        zone = (wheel_xy[..., 0] > near-before) & (wheel_xy[..., 0] < near+after)
        score = ((wheel_bottom-s.rise[:, None])/p["clearance_scale_m"]).clamp(-1., 1.)
        weight = zone.float()
        clearance = (score*weight).sum(-1)/weight.sum(-1).clamp_min(1.)
        # Flight only: wheels on the floor during the push are expected.
        active = over & ref["after_push"] & ~self.top_landed & ~self.struck & zone.any(-1)
        b = p["event_bonuses"]
        events = (b["strike"]*self.strike_event+b["top_land"]*self.top_land_event
                  +b["drop_land"]*self.drop_land_event+b["drop_success"]*self.drop_success_event
                  +b["drop_timeout"]*self.drop_timeout_event)
        return dict(
            platform_clearance=j["dense_scale"]*p["clearance_weight"]*active*clearance,
            platform_events=events/policy_dt,
            platform_impact=-j["dense_scale"]*((self.interval_force_peak/self.weight-j["impact_soft_bodyweights"])
                .clamp_min(0.)/j["impact_scale_bodyweights"]).clamp_max(5.))


