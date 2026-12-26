"""Reward-only terrain geometry and physical observers, independent of Isaac Sim.

All rewards returned here are densities. Event impulses are divided by policy_dt;
the inherited reward entry applies weights and policy_dt exactly once.
"""
from __future__ import annotations

import math

import torch


STEP_DOWN_SUPPORT_TERMS = ("step_down_body_height", "step_down_leg_reach", "step_down_vertical_speed")


def roll_pitch_deg(gravity):
    return (torch.rad2deg(torch.atan2(gravity[:, 1], -gravity[:, 2])),
            torch.rad2deg(torch.atan2(-gravity[:, 0], -gravity[:, 2])))


def deadband_square(angle, deadband, scale, clamp):
    return ((angle.abs()-deadband).clamp_min(0.)/scale).square().clamp_max(clamp)


def level_costs(roll, pitch, settings, valid):
    return dict(level_roll=valid*deadband_square(
                    roll, settings["roll_deadband_deg"], settings["roll_scale_deg"], settings["clamp"]),
                level_pitch=valid*deadband_square(
                    pitch, settings["pitch_deadband_deg"], settings["pitch_scale_deg"], settings["clamp"]))


def slope_geometry(angle, yaw, cfg):
    """Top normal, scalar-first quaternion and centre, in the terrain frame."""
    st, ct, sy, cy = angle.sin(), angle.cos(), yaw.sin(), yaw.cos()
    normal = torch.stack((st*cy, st*sy, ct), -1)
    quat = torch.stack(((yaw/2).cos()*(angle/2).cos(), -(yaw/2).sin()*(angle/2).sin(),
                       (yaw/2).cos()*(angle/2).sin(), (yaw/2).sin()*(angle/2).cos()), -1)
    z0 = cfg["box_length_m"]/2*st+cfg["edge_clearance_m"]
    center = -normal*cfg["box_thickness_m"]/2
    center[..., 2] += z0
    return normal, quat, center


def slope_height(xy, angle, yaw, cfg):
    shape = (-1,)+(1,)*(xy.dim()-2)
    a, y = angle.reshape(shape), yaw.reshape(shape)
    u = xy[..., 0]*y.cos()+xy[..., 1]*y.sin()
    v = -xy[..., 0]*y.sin()+xy[..., 1]*y.cos()
    z0 = cfg["box_length_m"]/2*a.sin()+cfg["edge_clearance_m"]
    inside = (u.abs() <= cfg["box_length_m"]/2*a.cos()) & (v.abs() <= cfg["box_width_m"]/2)
    return torch.where(inside, z0-a.tan()*u, 0.)


def slope_leg_lengths(height, angle, slope_yaw, robot_yaw):
    side_y = torch.tensor([.218, -.219], device=height.device, dtype=height.dtype)
    side_h = -side_y*angle.tan()[:, None]*(slope_yaw-robot_yaw).sin()[:, None]
    return (height[:, None]-.06-side_h).clamp(.17, .37)


class PositionHold:
    def __init__(self, schedule):
        self.s, self.spec = schedule, schedule.spec["position_hold"]
        z = schedule.height
        self.anchor = torch.zeros(len(z), 2, device=z.device)
        self.jump_anchor = torch.zeros_like(self.anchor)
        for name in ("clock", "radius", "radius_max"):
            setattr(self, name, torch.zeros_like(z))
        for name in ("valid", "prev_zero", "jump_captured"):
            setattr(self, name, torch.zeros_like(z, dtype=torch.bool))
        self.scale = torch.zeros_like(z)
        for name in self.spec["lanes"]:
            self.scale[schedule.mask(name)] = self.spec["lane_scale"][name]

    def reset(self, ids):
        for name in ("anchor", "jump_anchor", "clock", "radius", "radius_max", "valid", "prev_zero", "jump_captured"):
            getattr(self, name)[ids] = 0

    def update(self, xy, command, dt, *, blocked=None, request=None, jump_return=None, immediate=None):
        empty = torch.zeros_like(self.valid)
        blocked = empty if blocked is None else blocked
        request = empty if request is None else request
        jump_return = empty if jump_return is None else jump_return
        immediate = empty if immediate is None else immediate
        capture = request & ~self.jump_captured
        self.jump_anchor.copy_(torch.where(capture[:, None], xy, self.jump_anchor))
        self.jump_captured |= request
        zero = (command[:, :2].abs().amax(-1) < 1e-6) & (self.scale > 0.) & ~blocked
        new = zero & ~self.prev_zero
        self.valid &= zero & ~new
        self.clock = torch.where(zero, torch.where(new, 0., self.clock)+dt, 0.)
        ready = zero & ~self.valid & ((self.clock >= self.spec["settle_s"]-1e-7) | immediate)
        # A settled in-place jump is measured against its request location,
        # rather than silently accepting the new landing location as zero drift.
        ready |= zero & jump_return & self.jump_captured & ~self.valid
        target = torch.where((jump_return & self.jump_captured)[:, None], self.jump_anchor, xy)
        self.anchor.copy_(torch.where(ready[:, None], target, self.anchor))
        self.valid |= ready
        self.prev_zero = zero
        self.radius = torch.where(self.valid, (xy-self.anchor).norm(dim=-1), 0.)
        self.radius_max = torch.maximum(self.radius_max, self.radius)

    def reward_terms(self):
        c, d = self.spec, self.radius
        return dict(position_hold=self.scale*self.valid*torch.exp(-(d/c["hold_sigma_m"]).square()),
            position_drift=self.scale*self.valid*deadband_square(d, c["drift_deadband_m"], c["drift_scale_m"], c["drift_clamp"]))


class StepDownObserver:
    EVENTS = ("success_event", "stumble_event", "timeout_event")
    CONTACT_HEIGHT_TOLERANCE_M = .025

    def __init__(self, schedule, dt, mass, *, max_leg_reach=None):
        self.s, self.dt, self.cfg, self.weight = schedule, dt, schedule.spec["step_down"], mass*9.81
        z = schedule.height
        for name in ("land_time", "max_tilt_w", "stable_time", "force_peak_interval", "force_peak"):
            setattr(self, name, torch.zeros_like(z))
        self.min_ratio_w = torch.ones_like(z)
        for name in ("seen_top", "edge_left", "landed", "stumble", "success", "timeout", "window", "interval_window", *self.EVENTS):
            setattr(self, name, torch.zeros_like(z, dtype=torch.bool))
        self.support_cfg = self.cfg.get("support_recovery")
        self.active_suspension = bool(
            self.support_cfg is not None and self.support_cfg.get("mode") == "active_suspension"
        )
        if self.support_cfg is not None:
            if max_leg_reach is None:
                raise ValueError("Step-down support requires the CAD leg reach limits")
            limit = torch.as_tensor(max_leg_reach, device=z.device, dtype=z.dtype)
            self.reach_limit = limit-self.support_cfg["leg_reach_margin_m"]
            if limit.shape != (2,) or not (self.reach_limit.isfinite() & (self.reach_limit > 0.)).all():
                raise ValueError("Step-down support requires two positive leg reach limits after margin")
            self.wheel_radius = schedule.spec["jump"]["wheel_radius_m"]
            self.height_limit = self.reach_limit.amin()+self.wheel_radius
            self.top_height = torch.zeros_like(z)
            self.edge_time = torch.zeros_like(z)
            self.wheel_departed = z.new_zeros((len(z), 2), dtype=torch.bool)
            self.lower_contact = torch.zeros_like(self.wheel_departed)
            self.departed_at = z.new_zeros((len(z), 2))
            self.first_support_delay = z.new_zeros((len(z), 2))
            self.support_acquired = torch.zeros_like(self.wheel_departed)
            self.support_delay_integral = torch.zeros_like(z)
            self.support_cost = z.new_zeros((len(z), len(STEP_DOWN_SUPPORT_TERMS)))
            if self.active_suspension:
                for name in ("both_depart_time", "both_depart_height", "dual_hold_time",
                             "descent_start_time", "pre_land_drop_max", "max_tilt_pre_desc", "milestone_bonus"):
                    setattr(self, name, torch.zeros_like(z))
                for name in ("both_departed", "dual_hold_done"):
                    setattr(self, name, torch.zeros_like(z, dtype=torch.bool))

    def reset(self, ids):
        for name, value in vars(self).items():
            if isinstance(value, torch.Tensor) and name not in ("weight", "reach_limit", "height_limit"):
                value[ids] = 1. if name == "min_ratio_w" else 0.

    def begin_interval(self):
        for name in (*self.EVENTS, "force_peak_interval", "interval_window"):
            getattr(self, name).zero_()
        if self.support_cfg is not None:
            self.support_cost.zero_()
            if self.active_suspension:
                self.milestone_bonus.zero_()

    def observe(self, age, xy, bottom, support, force_z, height, vz, roll, pitch, speed, cmd, nonwheel,
                *, leg_reach=None):
        c = self.cfg
        lane = self.s.mask("step_down") & self.s.terrain.active
        loaded = force_z > self.s.spec["jump"]["force_threshold_n"]
        touching = loaded & ((bottom-support).abs() < self.CONTACT_HEIGHT_TOLERANCE_M)
        on_top = lane & (support > 0.).all(-1) & touching.all(-1)
        self.seen_top |= on_top
        past_edge = xy[..., 0] > c["box_length_m"]
        low_contact = (support == 0.) & touching
        acquired = None
        if self.support_cfg is None:
            left = self.seen_top & past_edge.any(-1)
        else:
            upper = self.s.terrain.terrain_height
            nominal = self.s.height+upper
            tolerance = c["calm"]["height_error_m"]
            self.top_height = torch.where(on_top & ~self.edge_left,
                height.clamp(nominal-tolerance, nominal+tolerance), self.top_height)
            # A wheel centre can pass the lip while its cylinder still carries load on the corner.
            upper_contact = loaded & ((bottom-upper[:, None]).abs() < self.CONTACT_HEIGHT_TOLERANCE_M)
            departed = (lane & self.seen_top & ~self.landed)[:, None] & past_edge & ~upper_contact
            first_departure = departed & ~self.wheel_departed
            self.departed_at = torch.where(first_departure, age[:, None], self.departed_at)
            self.wheel_departed |= departed
            left = self.wheel_departed.any(-1)
            self.edge_time = torch.where(left & ~self.edge_left, age, self.edge_time)
            low_contact &= self.wheel_departed & past_edge
            self.lower_contact.copy_(low_contact)
            acquired = low_contact & ~self.support_acquired
            self.first_support_delay = torch.where(acquired,
                age[:, None]-self.departed_at, self.first_support_delay)
            self.support_acquired |= low_contact
            # Diagnostic integral only; the reach/height costs favor prompt
            # support without rewarding high extension/contact velocity.
            waiting = self.wheel_departed & ~low_contact & ~self.timeout[:, None]
            self.support_delay_integral += waiting.float().mean(-1)*self.dt
        self.edge_left |= left & lane
        landed = self.edge_left & ~self.landed & low_contact.all(-1)
        self.land_time = torch.where(landed, age, self.land_time)
        self.landed |= landed
        dual_hold_now = None
        if self.active_suspension:
            sc = self.support_cfg
            hold_height = self.top_height.minimum(self.height_limit)
            upper_floor = self.s.terrain.terrain_height + sc["upper_leg_min_body_height_m"]
            single_end = torch.maximum(hold_height, upper_floor).minimum(self.top_height)
            p0 = ((age - self.edge_time) / sc["reach_limit_descent_s"]).clamp(0., 1.)
            h0 = self.top_height + (single_end - self.top_height) * p0.square() * (3. - 2. * p0)
            both_now = self.wheel_departed.all(-1)
            first_both = both_now & ~self.both_departed
            self.both_depart_height = torch.where(first_both, h0, self.both_depart_height)
            self.both_depart_time = torch.where(first_both, age, self.both_depart_time)
            self.both_departed |= both_now
            holding = lane & self.landed & ~self.dual_hold_done
            self.dual_hold_time = torch.where(
                holding, torch.where(low_contact.all(-1), self.dual_hold_time + self.dt, 0.), self.dual_hold_time)
            dual_hold_now = holding & (self.dual_hold_time >= sc["dual_support_hold_s"] - 1e-7)
            self.descent_start_time = torch.where(dual_hold_now, age, self.descent_start_time)
            self.dual_hold_done |= dual_hold_now
        if self.active_suspension:
            self.window = (lane & self.edge_left
                & (~self.dual_hold_done | (age <= self.descent_start_time + c["window_after_landing_s"] - self.support_cfg["dual_support_hold_s"])))
        else:
            self.window = lane & self.edge_left & (~self.landed | (age <= self.land_time+c["window_after_landing_s"]))
        self.interval_window |= self.window
        tilt = torch.maximum(roll.abs(), pitch.abs())
        ratio = speed/cmd.clamp_min(1e-6)
        self.max_tilt_w = torch.maximum(self.max_tilt_w, tilt*self.window)
        self.min_ratio_w = torch.where(self.window, torch.minimum(self.min_ratio_w, ratio), self.min_ratio_w)
        peak = force_z.clamp_min(0.).sum(-1)*self.window
        self.force_peak_interval = torch.maximum(self.force_peak_interval, peak)
        self.force_peak = torch.maximum(self.force_peak, peak)
        stumble = self.window & ((nonwheel > c["stumble"]["nonwheel_force_n"]) | (tilt > c["stumble"]["tilt_deg"]))
        self.stumble_event |= stumble & ~self.stumble
        self.stumble |= stumble
        calm = ((tilt < c["calm"]["tilt_deg"]) & (vz.abs() < c["calm"]["vz_m_s"])
            & ((height-self.s.height).abs() < c["calm"]["height_error_m"])
            & ((speed-cmd).abs() < c["calm"]["speed_error_m_s"])
            & (nonwheel <= c["calm"]["nonwheel_force_n"]) & touching.all(-1))
        calm_gate = self.dual_hold_done if self.active_suspension else self.landed
        self.stable_time = torch.where(lane & calm_gate & calm, self.stable_time+self.dt, 0.)
        success = (lane & calm_gate & (self.stable_time >= c["hold_seconds"]-1e-7)
            & (self.max_tilt_w <= c["success"]["max_window_tilt_deg"])
            & (self.min_ratio_w >= c["success"]["min_speed_ratio"]) & ~self.stumble & ~self.timeout)
        invalid = (self.stumble | (self.max_tilt_w > c["success"]["max_window_tilt_deg"])
            | (self.min_ratio_w < c["success"]["min_speed_ratio"]))
        self.success &= ~invalid
        self.success_event &= ~invalid
        self.success_event |= success & ~self.success
        self.success |= success
        timeout = lane & (age >= c["outcome_seconds"]) & ~self.success
        self.timeout_event |= timeout & ~self.timeout
        self.timeout |= timeout
        if self.support_cfg is not None:
            if leg_reach is None:
                raise ValueError("Step-down support requires measured chassis-frame wheel reach")
            self._observe_support(age, height, vz, bottom, leg_reach, past_edge,
                                  tilt=tilt, acquired=acquired, dual_hold_now=dual_hold_now, lane=lane)

    def _observe_support(self, age, height, vz, bottom, leg_reach, past_edge,
                         *, tilt=None, acquired=None, dual_hold_now=None, lane=None):
        c = self.support_cfg
        hold_height = self.top_height.minimum(self.height_limit)
        if self.active_suspension:
            upper_floor = self.s.terrain.terrain_height + c["upper_leg_min_body_height_m"]
            single_end = torch.maximum(hold_height, upper_floor).minimum(self.top_height)
            start = torch.where(self.dual_hold_done, hold_height,
                torch.where(self.both_departed, self.both_depart_height, self.top_height))
            end = torch.where(self.dual_hold_done, self.s.height,
                torch.where(self.both_departed, hold_height, single_end))
            elapsed = torch.where(self.dual_hold_done, age - self.descent_start_time,
                torch.where(self.both_departed, age - self.both_depart_time, age - self.edge_time))
            duration = torch.where(self.dual_hold_done, c["return_s"], c["reach_limit_descent_s"])
            progress = (elapsed / duration).clamp(0., 1.)
            delta = end - start
            target = start + delta * progress.square() * (3. - 2. * progress)
            target_vz = delta * 6. * progress * (1. - progress) / duration

            reach_needed = target[:, None] - self.wheel_radius
            reach_target = reach_needed.clamp_min(0.).minimum(self.reach_limit)
            unavoidable_gap = (reach_needed - self.reach_limit).clamp_min(0.)
            floor_gap = (bottom - unavoidable_gap - self.s.spec["jump"]["landing_clearance_m"]).clamp_min(0.)
            leg_error = (leg_reach - reach_target).abs().maximum(floor_gap)
            track_leg = self.wheel_departed & past_edge
            departed_count = track_leg.float().sum(-1)

            h_err = height - target
            premature = (~self.dual_hold_done) & (h_err < 0.)
            h_err_eff = torch.where(premature, h_err * c["premature_drop_multiplier"], h_err)
            height_cost = (1. + (h_err_eff / c["height_error_scale_m"]).square()).sqrt() - 1.
            leg_cost = (1. + (leg_error / c["leg_reach_error_scale_m"]).square()).sqrt() - 1.
            leg_cost_mean = torch.where(departed_count > 0.,
                (leg_cost * track_leg).sum(-1) / departed_count.clamp_min(1.), 0.)
            velocity_cost = (1. + ((vz - target_vz) / c["vertical_speed_error_scale_m_s"]).square()).sqrt() - 1.
            costs = torch.stack((height_cost, leg_cost_mean, velocity_cost), dim=-1)
            self.support_cost += costs * (self.window & ~self.timeout)[:, None] * self.dt

            pre_desc = self.window & ~self.dual_hold_done & ~self.timeout
            drop = (-h_err).clamp_min(0.)
            self.pre_land_drop_max = torch.where(pre_desc, torch.maximum(self.pre_land_drop_max, drop), self.pre_land_drop_max)
            self.max_tilt_pre_desc = torch.where(pre_desc, torch.maximum(self.max_tilt_pre_desc, tilt), self.max_tilt_pre_desc)
            touch_w = (torch.exp(-(tilt / c["touch_tilt_sigma_deg"]).square())
                       * torch.exp(-(drop / c["touch_drop_sigma_m"]).square())
                       * torch.exp(-(vz.abs() / c["touch_vz_sigma_m_s"]).square()))
            self.milestone_bonus += c["first_touch_bonus"] * acquired.float().sum(-1) * touch_w * (lane & ~self.stumble & ~self.timeout)
            hold_w = (torch.exp(-(self.max_tilt_pre_desc / c["touch_tilt_sigma_deg"]).square())
                      * torch.exp(-(self.pre_land_drop_max / c["touch_drop_sigma_m"]).square()))
            self.milestone_bonus += c["dual_hold_bonus"] * dual_hold_now.float() * hold_w * (~self.stumble & ~self.timeout)
            return

        start = torch.where(self.landed, hold_height, self.top_height)
        end = torch.where(self.landed, self.s.height, hold_height)
        elapsed = torch.where(self.landed, age-self.land_time-c["dual_support_hold_s"], age-self.edge_time)
        duration = torch.where(self.landed, c["return_s"], c["reach_limit_descent_s"])
        progress = (elapsed/duration).clamp(0., 1.)
        delta = end-start
        target = start+delta*progress.square()*(3.-2.*progress)
        target_vz = delta*6.*progress*(1.-progress)/duration

        # Use chassis-frame downward axle reach so rolling the chassis cannot
        # substitute for extension. Account for floor clearance still required
        # when the interpolated world height temporarily exceeds full reach.
        reach_needed = target[:, None]-self.wheel_radius
        reach_target = reach_needed.clamp_min(0.).minimum(self.reach_limit)
        unavoidable_gap = (reach_needed-self.reach_limit).clamp_min(0.)
        floor_gap = (bottom-unavoidable_gap-self.s.spec["jump"]["landing_clearance_m"]).clamp_min(0.)
        leg_error = (leg_reach-reach_target).abs().maximum(floor_gap)
        track_leg = self.wheel_departed & past_edge

        height_cost = (1.+((height-target)/c["height_error_scale_m"]).square()).sqrt()-1.
        leg_cost = (1.+(leg_error/c["leg_reach_error_scale_m"]).square()).sqrt()-1.
        velocity_cost = (1.+((vz-target_vz)/c["vertical_speed_error_scale_m_s"]).square()).sqrt()-1.
        costs = torch.stack((height_cost, (leg_cost*track_leg).mean(-1), velocity_cost), dim=-1)
        self.support_cost += costs*(self.window & ~self.timeout)[:, None]*self.dt

    def reward_terms(self, roll, pitch, speed, cmd, com_vz, policy_dt):
        win, c = self.interval_window, self.cfg
        approach = self.s.mask("step_down") & self.s.terrain.active & ~self.edge_left
        b = c["event_bonuses"]
        lvl_db = self.support_cfg["level_deadband_deg"] if self.active_suspension else 3.
        lvl_sc = self.support_cfg["level_scale_deg"] if self.active_suspension else 3.
        events = b["success"]*self.success_event+b["stumble"]*self.stumble_event+b["timeout"]*self.timeout_event
        if self.active_suspension:
            events = events + self.milestone_bonus
        terms = dict(step_down_level=win*(deadband_square(roll, lvl_db, lvl_sc, 25.)+deadband_square(pitch, lvl_db, lvl_sc, 25.)),
            step_down_speed=win*torch.exp(-((speed-cmd)/.3).square()),
            step_down_impact=-self.s.spec["jump"]["dense_scale"]*((self.force_peak_interval/self.weight-2.5)/2).clamp(0., 5.),
            step_down_events=events/policy_dt,
            step_down_hop=approach*(com_vz-c["hop_vz_threshold_m_s"]).clamp_min(0.).square())
        if self.support_cfg is not None:
            terms.update(zip(STEP_DOWN_SUPPORT_TERMS, (self.support_cost/policy_dt).unbind(1)))
        return terms


class BumpObserver:
    def __init__(self, schedule, dt):
        self.s, self.dt, self.cfg = schedule, dt, schedule.spec["bump"]
        shape = (len(schedule.role), 4)
        for name in ("entered_at", "max_tilt", "max_hdev", "entry_along"):
            setattr(self, name, torch.zeros(shape, device=schedule.device))
        self.unilateral = "side_offset_m" in self.cfg
        self.reflex = self.cfg.get("reflex_reward") if self.unilateral else None
        self.suspension = bool(self.reflex is not None and self.reflex.get("mode") == "active_suspension")
        if self.unilateral:
            for name in ("entry_reach", "prev_reach", "work", "peak_tuck", "quality", "approach"):
                setattr(self, name, torch.zeros(shape, device=schedule.device))
            for name in ("contacted", "done_now", "passed_now"):
                setattr(self, name, torch.zeros(shape, device=schedule.device, dtype=torch.bool))
            self.tuck_credit = torch.zeros_like(schedule.height)
            if self.reflex is not None:
                for name in ("best_lift", "best_mount", "best_top"):
                    setattr(self, name, torch.zeros(shape, device=schedule.device))
                for name in ("impacted", "impacted_now"):
                    setattr(self, name, torch.zeros(shape, device=schedule.device, dtype=torch.bool))
                if self.suspension:
                    for name in ("climb_start_at", "peak_fork_x", "lift_time"):
                        setattr(self, name, torch.zeros(shape, device=schedule.device))
                    for name in ("climb_started", "lift_done"):
                        setattr(self, name, torch.zeros(shape, device=schedule.device, dtype=torch.bool))
                self.best_x = schedule.terrain.start_x.clone()
                self.progress_credit = torch.zeros_like(schedule.height)
                self.ever_entered = torch.zeros_like(schedule.role, dtype=torch.bool)
                self.pre_stalled = torch.zeros_like(schedule.role, dtype=torch.bool)
                self.pre_stall_count = torch.zeros_like(schedule.height)
        self.min_ratio = torch.ones(shape, device=schedule.device)
        for name in ("in_window", "nonwheel_seen", "settled", "strip_succeeded"):
            setattr(self, name, torch.zeros(shape, device=schedule.device, dtype=torch.bool))
        self.success_count = torch.zeros_like(schedule.height)
        self.failure_count = torch.zeros_like(schedule.height)
        self.interval_window = torch.zeros_like(schedule.role, dtype=torch.bool)

    def reset(self, ids):
        for name, value in vars(self).items():
            if isinstance(value, torch.Tensor):
                value[ids] = 1. if name == "min_ratio" else 0.
        if self.reflex is not None:
            self.best_x[ids] = self.s.terrain.start_x[ids]

    def begin_interval(self):
        self.success_count.zero_(); self.failure_count.zero_(); self.interval_window.zero_()

        if self.unilateral:
            self.passed_now.zero_()
            self.done_now.zero_()
            self.tuck_credit.zero_()
            if self.reflex is not None:
                self.impacted_now.zero_()
                self.progress_credit.zero_()
                self.pre_stall_count.zero_()

    def observe(self, age, xy, roll, pitch, speed, cmd, height_error, nonwheel,
                *, leg_reach=None, force_z=None, leg_power=None,
                wheel_bottom=None, wheel_body_x=None, pitch_rate=None, force_along=None):
        c = self.cfg
        if self.unilateral:
            # Score against longitudinal gates even when the robot dodges a strip.
            t = self.s.terrain
            x = xy[..., 0].mean(-1, keepdim=True)
            start, end = t.strip_starts, t.strip_starts+t.strip_widths
            window = ((x >= start-c["window_margin_m"]) & (x <= end+c["window_margin_m"])
                      & (self.s.mask("bump") & t.active)[:, None])
        else:
            window = self.s.terrain.bump_windows(xy, c["window_margin_m"]).any(1)
        active = window & ~self.settled
        entered = active & ~self.in_window
        self.entered_at = torch.where(entered, age[:, None], self.entered_at)
        yaw = self.s.terrain.bump_yaw
        along = (xy[...,0]*yaw.cos()[:,None]+xy[...,1]*yaw.sin()[:,None]).mean(-1)[:,None]
        self.entry_along = torch.where(entered,along,self.entry_along)
        tilt = torch.maximum(roll.abs(), pitch.abs())[:, None]
        ratio = (speed/cmd.sign().mul(cmd.abs().clamp_min(1e-6)).where(cmd != 0., torch.ones_like(cmd)))[:, None]
        self.max_tilt = torch.where(active, torch.maximum(self.max_tilt, tilt), self.max_tilt)
        self.min_ratio = torch.where(active, torch.minimum(self.min_ratio, ratio), self.min_ratio)
        self.max_hdev = torch.where(active, torch.maximum(self.max_hdev, height_error.abs()[:, None]), self.max_hdev)
        self.nonwheel_seen |= active & (nonwheel[:, None] > 2.)
        elapsed = age[:, None]-self.entered_at
        deadline = (self.s.terrain.strip_widths+2*c["window_margin_m"])/cmd.abs().clamp_min(.01)[:, None]+c["stall_extra_s"]
        stalled = active & (elapsed > deadline)
        exited = self.in_window & ~window & ~self.settled
        settle = exited | stalled
        center = self.s.terrain.strip_starts+self.s.terrain.strip_widths/2
        crossed = ((self.entry_along < center) & (along > self.s.terrain.strip_starts+self.s.terrain.strip_widths+c["window_margin_m"])) | (
            (self.entry_along >= center) & (along < self.s.terrain.strip_starts-c["window_margin_m"]))
        passed = (settle & crossed & ~stalled & (self.max_tilt <= c["success"]["max_tilt_deg"])
            & (self.min_ratio >= c["success"]["min_speed_ratio"])
            & (self.max_hdev <= c["success"]["max_height_dev_m"]) & ~self.nonwheel_seen)
        if self.unilateral:
            side = (t.strip_offsets < 0.).long()
            reach = leg_reach.gather(1, side)
            other = leg_reach.gather(1, 1-side)
            self.entry_reach = torch.where(entered, reach, self.entry_reach)
            over = t.bump_windows(xy).gather(1, side[:, None]).squeeze(1)
            loaded = force_z.gather(1, 1-side) > 10.
            if self.reflex is not None:
                rc = self.reflex
                h = t.terrain_height[:, None].clamp_min(.02)
                wheel_x_side = xy[..., 0].gather(1, side)
                wb = torch.zeros_like(force_z) if wheel_bottom is None else wheel_bottom
                wbx = torch.zeros_like(force_z) if wheel_body_x is None else wheel_body_x
                fa = torch.zeros_like(force_z) if force_along is None else force_along
                wy = torch.zeros_like(pitch) if pitch_rate is None else pitch_rate
                wheel_bot_side = wb.gather(1, side)
                wheel_bx_side = wbx.gather(1, side)
                force_z_side = force_z.gather(1, side)
                force_along_side = fa.gather(1, side)
                impact_now = (active & (wheel_x_side >= start-.085) & (wheel_x_side <= start+.05)
                              & (force_along_side < -rc["impact_force_n"]))
                self.impacted_now |= impact_now & ~self.impacted
                self.impacted |= impact_now
                climb_zone = active & loaded & (self.impacted | over
                                                | ((wheel_x_side >= start-.075) & (wheel_x_side <= start+.16)))
                shortening = climb_zone & ~entered & (reach < self.prev_reach)
                self.work += self.dt*shortening*leg_power.gather(1, side).clamp_min(0.)
                self.prev_reach.copy_(reach)
                tuck = torch.minimum(self.entry_reach-reach, other-reach).clamp_min(0.)
                self.peak_tuck = torch.maximum(self.peak_tuck, tuck*active)
                work_factor = .25+.75*(self.work/rc["work_norm_j"]).clamp_max(1.)
                fwd_w = (ratio > 0.).float()*(.3+.7*(ratio/.5).clamp(0., 1.))
                tuck_prog = (tuck/(.9*h)).clamp(0., 1.)
                clear_prog = (wheel_bot_side/(.85*h)).clamp(0., 1.)
                if self.suspension:
                    other_bx_side = wbx.gather(1, 1-side)
                    fork_x_side = (wheel_bx_side-other_bx_side).abs()
                    self.peak_fork_x = torch.maximum(self.peak_fork_x, fork_x_side*active)
                    climb_trigger = climb_zone & (self.impacted | over | (wheel_x_side >= start-.065))
                    first_climb = climb_trigger & ~self.climb_started
                    self.climb_start_at = torch.where(first_climb, age[:, None], self.climb_start_at)
                    self.climb_started |= climb_trigger
                    climb_dt = torch.where(self.climb_started, (age[:, None]-self.climb_start_at).clamp_min(0.), 0.)
                    fast_w = .55+.45*torch.exp(-((climb_dt-rc["response_window_s"]).clamp_min(0.)/rc["response_decay_s"]).square())
                    upright_w = torch.exp(-(tilt/rc["upright_sigma_deg"]).square())*(tilt < 20.)
                    x_sig = rc["neutral_x_sigma_m"]
                    align_w = torch.exp(-.5*((wheel_bx_side/x_sig).square()+(fork_x_side/x_sig).square()))
                    lifted_now = self.climb_started & ~self.lift_done & (wheel_bot_side >= .85*h)
                    self.lift_time = torch.where(lifted_now, climb_dt, self.lift_time)
                    self.lift_done |= lifted_now
                    # Stage 1: crisp vertical active-suspension retract after curb contact.
                    lift_score = climb_zone*(.55*tuck_prog+.45*clear_prog)*work_factor*upright_w*fwd_w*fast_w
                    self.tuck_credit += rc["lift_bonus"]*(lift_score-self.best_lift).clamp_min(0.).sum(-1)
                    self.best_lift = torch.maximum(self.best_lift, lift_score)
                    # Stage 2a: climb onto curb lip while staying near the neutral suspension axis (no forward swing).
                    mount_clear = ((wheel_bot_side/(.85*h)).clamp(0., 1.)
                                   *(wheel_x_side >= start-.015)*(wheel_x_side <= start+.12))
                    mount_score = active*mount_clear*(.25+.75*align_w)*upright_w*fwd_w*(loaded | (force_z_side > 5.))
                    self.tuck_credit += rc["mount_bonus"]*(mount_score-self.best_mount).clamp_min(0.).sum(-1)
                    self.best_mount = torch.maximum(self.best_mount, mount_score)
                    # Stage 2b: flat-chassis load support on top of the curb with symmetric pitch-rate damping.
                    on_top = active & over & (wheel_bot_side >= .65*h) & (force_z_side > 5.) & loaded
                    self.contacted |= on_top
                    top_sig = rc["top_tilt_sigma_deg"]
                    wy_sig = rc["top_wy_sigma_rad_s"]
                    pitch_arrest = (torch.exp(-(pitch[:, None]/top_sig).square())
                                    *torch.exp(-(roll[:, None]/top_sig).square())
                                    *torch.exp(-(wy.abs()[:, None]/wy_sig).square()))
                    speed_keep = (ratio/.65).clamp(0., 1.)
                    tuck_hold = torch.exp(-((tuck/h-.9)/.55).square())
                    top_score = on_top*pitch_arrest*speed_keep*(.4+.4*tuck_hold+.2*align_w)
                    self.tuck_credit += rc["top_bonus"]*(top_score-self.best_top).clamp_min(0.).sum(-1)
                    self.best_top = torch.maximum(self.best_top, top_score)
                else:
                    upright_w = torch.exp(-(tilt/12.).square())*(tilt < 20.)
                    # Stage 1: active unilateral retract & wheel lift after curb contact.
                    lift_score = climb_zone*(.55*tuck_prog+.45*clear_prog)*work_factor*upright_w*fwd_w
                    self.tuck_credit += rc["lift_bonus"]*(lift_score-self.best_lift).clamp_min(0.).sum(-1)
                    self.best_lift = torch.maximum(self.best_lift, lift_score)
                    # Stage 2a: swing the lifted wheel rapidly forward to catch nose-down pitch onto the lip.
                    pitch_down = (-pitch).clamp_min(0.)[:, None]
                    wy_down = wy.clamp_min(0.)[:, None]
                    x_target = (.02+.005*pitch_down+.015*wy_down).clamp(.02, .09)
                    swing_prog = ((wheel_bx_side+.06)/(x_target+.06)).clamp(0., 1.)
                    mount_clear = ((wheel_bot_side/(.85*h)).clamp(0., 1.)
                                   *(wheel_x_side >= start-.015)*(wheel_x_side <= start+.12))
                    mount_score = active*mount_clear*(.35+.65*swing_prog)*upright_w*(loaded | (force_z_side > 5.))
                    self.tuck_credit += rc["mount_bonus"]*(mount_score-self.best_mount).clamp_min(0.).sum(-1)
                    self.best_mount = torch.maximum(self.best_mount, mount_score)
                    # Stage 2b: load top of curb while arresting pitch/roll and keeping speed.
                    on_top = active & over & (wheel_bot_side >= .65*h) & (force_z_side > 5.) & loaded
                    self.contacted |= on_top
                    pitch_arrest = (torch.exp(-(pitch[:, None]/6.).square())
                                    *torch.exp(-(roll[:, None]/6.).square())
                                    *torch.exp(-(wy_down/1.).square()))
                    speed_keep = (ratio/.55).clamp(0., 1.)
                    tuck_hold = torch.exp(-((tuck/h-.9)/.55).square())
                    top_score = on_top*pitch_arrest*speed_keep*(.5+.5*tuck_hold)
                    self.tuck_credit += rc["top_bonus"]*(top_score-self.best_top).clamp_min(0.).sum(-1)
                    self.best_top = torch.maximum(self.best_top, top_score)
                self.approach = self.best_lift
                self.quality = self.best_top
                # Stage 3: cross & restore bilateral leg alignment.
                restored = (other-reach).abs() < .025
                crossed = (self.entry_along < center) & (x > end+c["window_margin_m"])
                work_ok = self.work >= rc["min_pass_work_j"]
                passed &= (crossed & self.contacted & restored & work_ok
                           & (self.best_lift > .2) & (self.best_top > .25) & (self.peak_tuck < 1.7*h))
                self.done_now |= settle
                self.passed_now |= passed
                if self.suspension:
                    flat_peak_w = torch.exp(-((self.max_tilt-2.).clamp_min(0.)/5.).square())
                    credit = (self.best_top*flat_peak_w*settle*crossed*self.contacted*~stalled
                              *(self.max_tilt < rc["max_cross_tilt_deg"])
                              *(self.peak_tuck < 1.7*h)*restored*~self.nonwheel_seen*work_ok)
                else:
                    credit = (self.best_top*settle*crossed*self.contacted*~stalled*(self.max_tilt < 12.)
                              *(self.peak_tuck < 1.7*h)*restored*~self.nonwheel_seen*work_ok)
                self.tuck_credit += (rc["cross_bonus"]*credit).sum(-1)
                # Anti-stall monotone forward progress & pre-strip stall penalty.
                bump_lane = self.s.mask("bump") & t.active
                course_end = end[:, -1]+c["window_margin_m"]
                along_cur = along[:, 0].clamp_max(course_end)
                upright_lane = (tilt[:, 0] < 20.) & (nonwheel <= 2.)
                dx = (along_cur-self.best_x).clamp_min(0.)*bump_lane*upright_lane
                self.progress_credit += dx
                self.best_x = torch.where(bump_lane & upright_lane, torch.maximum(self.best_x, along_cur), self.best_x)
                self.ever_entered |= window.any(-1) & bump_lane
                pre_dist = (start[:, 0]-c["window_margin_m"]-t.start_x).clamp_min(.1)
                pre_deadline = pre_dist/cmd.abs().clamp_min(.2)+rc["pre_stall_extra_s"]
                pre_stall_now = bump_lane & ~self.ever_entered & ~self.pre_stalled & (age > pre_deadline)
                self.pre_stall_count += pre_stall_now.float()
                self.pre_stalled |= pre_stall_now
            else:
                h = t.terrain_height[:, None].clamp_min(.03)
                self.contacted |= active & over & (force_z.gather(1, side) > 5.) & loaded
                near = t.bump_windows(xy, .09).gather(1, side[:, None]).squeeze(1)
                shortening = active & near & ~entered & loaded & (reach < self.prev_reach) & (x < start+.15)
                self.work += self.dt*shortening*leg_power.gather(1, side).clamp_min(0.)
                self.prev_reach.copy_(reach)
                tuck = torch.minimum(self.entry_reach-reach, other-reach).clamp_min(0.)
                self.peak_tuck = torch.maximum(self.peak_tuck, tuck*active)
                quality = torch.exp(-((tuck/h-.85)/.4).square())*(self.work/.25).clamp_max(1.)
                # Only pay improvements on the approach, not dwell time or oscillations.
                approach = quality*near*shortening*(ratio > .25)*(tilt < 8.)*(x > self.entry_along+.02)
                self.tuck_credit += .25*(approach-self.approach).clamp_min(0.).sum(-1)
                self.approach = torch.maximum(self.approach, approach)
                self.quality = torch.maximum(self.quality, quality*over*active*loaded*(ratio > .5))
                restored = (other-reach).abs() < .025
                crossed = (self.entry_along < center) & (x > end+c["window_margin_m"])
                passed &= crossed & self.contacted & restored & (self.quality > .25) & (self.approach > .05) & (self.peak_tuck < 1.6*h)
                self.done_now |= settle
                self.passed_now |= passed
                # One bounded credit per strip. No standing or repeated pumping payout.
                credit = (self.quality*settle*crossed*self.contacted*~stalled*(self.max_tilt < 8.)
                          *(self.peak_tuck < 1.6*h)*restored*~self.nonwheel_seen*(self.approach > .05))
                self.tuck_credit += (.45*credit).sum(-1)
        self.success_count += passed.sum(-1)
        self.failure_count += (settle & ~passed).sum(-1)
        self.strip_succeeded |= passed
        self.settled |= settle
        self.interval_window |= (active if self.unilateral else window).any(-1) | exited.any(-1)
        self.in_window = window

    def reward_terms(self, roll, pitch, speed, cmd, vz, policy_dt):
        win, b = self.interval_window, self.cfg["event_bonuses"]
        deadband = self.reflex["level_deadband_deg"] if self.reflex is not None else 1.5
        scale = self.reflex["level_scale_deg"] if self.reflex is not None else 2.
        events = b["success"]*self.success_count+b["failure"]*self.failure_count
        if self.reflex is not None:
            events = events+b.get("pre_stall", 0.)*self.pre_stall_count
        terms = dict(bump_level=win*(deadband_square(roll, deadband, scale, 25.)+deadband_square(pitch, deadband, scale, 25.)),
            bump_speed=win*torch.exp(-((speed-cmd)/.2).square()), bump_body_vz=win*vz.square(),
            bump_events=events/policy_dt)
        if self.unilateral:
            terms["bump_tuck"] = self.tuck_credit/policy_dt
        if self.reflex is not None:
            terms["bump_progress"] = self.progress_credit/policy_dt
        return terms


class BallsObserver:
    def __init__(self, schedule):
        self.s, self.cfg = schedule, schedule.spec["balls"]
        z = schedule.height
        for name in ("max_tilt", "max_radius", "slip_sum", "samples"):
            setattr(self, name, torch.zeros_like(z))
        self.anchor = torch.zeros(len(z), 2, device=z.device)
        self.anchor_valid = torch.zeros_like(z, dtype=torch.bool)
        self.success_event = torch.zeros_like(self.anchor_valid)

    def reset(self, ids):
        for value in vars(self).values():
            if isinstance(value, torch.Tensor):
                value[ids] = 0

    def begin_interval(self):
        self.success_event.zero_()

    def observe(self, xy, roll, pitch, slip, *, hold_radius=None):
        lane = self.s.mask("balls") & self.s.terrain.active
        first = lane & ~self.anchor_valid
        self.anchor.copy_(torch.where(first[:, None], xy, self.anchor))
        self.anchor_valid |= lane
        self.max_tilt = torch.maximum(self.max_tilt, torch.maximum(roll.abs(), pitch.abs())*lane)
        radius = (xy-self.anchor).norm(dim=-1) if hold_radius is None else hold_radius
        self.max_radius = torch.maximum(self.max_radius,radius*lane)
        self.slip_sum += slip*lane
        self.samples += lane

    def finish(self, timeout, terminated):
        from .terrain_curriculum import STAND, SPIN
        lane, c = self.s.mask("balls") & self.s.terrain.active, self.cfg["success"]
        radius = torch.where(self.s.terrain.mode == STAND, c["stand_radius_m"],
                            torch.where(self.s.terrain.mode == SPIN, c["spin_radius_m"], float("inf")))
        self.success_event = lane & timeout & ~terminated & (self.max_tilt <= c["max_tilt_deg"]) & (self.max_radius <= radius)

    def reward_terms(self, roll, pitch, policy_dt):
        lane = self.s.mask("balls") & self.s.terrain.active
        return dict(balls_level=lane*(deadband_square(roll, 1.5, 2., 25.)+deadband_square(pitch, 1.5, 2., 25.)),
            balls_events=self.success_event*self.cfg["success"]["bonus"]/policy_dt)


class LowCrouchStandupObserver:
    """Episode-level diagnostics for low-crouch in-place stand-up resets."""
    def __init__(self, schedule):
        self.s = schedule
        z = schedule.height
        self.anchor = torch.zeros(len(z), 2, device=z.device)
        self.anchor_valid = torch.zeros(len(z), dtype=torch.bool, device=z.device)
        self.max_drift = torch.zeros_like(z)
        self.max_pitch = torch.zeros_like(z)
        self.settled_height_err = torch.full_like(z, float("inf"))
        self.totals = {
            key: torch.zeros((), device=z.device, dtype=torch.float64)
            for key in ("completed", "success", "terminated", "drift_max_sum", "pitch_max_sum")
        }

    def reset(self, ids):
        self.anchor[ids] = 0.
        self.anchor_valid[ids] = False
        self.max_drift[ids] = 0.
        self.max_pitch[ids] = 0.
        self.settled_height_err[ids] = float("inf")

    def observe(self, age, root_xy, height_err, pitch_deg):
        active = self.s.standup_active
        first = active & ~self.anchor_valid
        self.anchor.copy_(torch.where(first[:, None], root_xy, self.anchor))
        self.anchor_valid |= active
        drift = (root_xy - self.anchor).norm(dim=-1)
        self.max_drift = torch.maximum(self.max_drift, torch.where(active, drift, 0.))
        self.max_pitch = torch.maximum(self.max_pitch, torch.where(active, pitch_deg.abs(), 0.))
        late = active & (age >= 1.0)
        self.settled_height_err = torch.where(late, height_err.abs(), self.settled_height_err)

    def finish(self, timeout, terminated):
        done = (timeout | terminated) & self.s.standup_active
        passed = (done & ~terminated & (self.max_drift <= 0.08)
                  & (self.settled_height_err <= 0.03))
        self.totals["completed"] += done.sum()
        self.totals["success"] += passed.sum()
        self.totals["terminated"] += (done & terminated).sum()
        self.totals["drift_max_sum"] += (self.max_drift * done).sum()
        self.totals["pitch_max_sum"] += (self.max_pitch * done).sum()

    def metrics(self):
        t = self.totals
        denom = t["completed"].clamp_min(1.)
        return {
            "StandupReset/completed_episodes_total": t["completed"],
            "StandupReset/success_fraction": t["success"] / denom,
            "StandupReset/terminated_episodes_total": t["terminated"],
            "StandupReset/drift_max_mean_m": t["drift_max_sum"] / denom,
            "StandupReset/pitch_max_mean_deg": t["pitch_max_sum"] / denom,
        }


class TerrainObjectives:
    """Physical measurements, never passed back to the command scheduler."""
    def __init__(self, schedule, dt, mass, *, max_leg_reach=None):
        self.s, self.dt = schedule, dt
        self.hold = PositionHold(schedule)
        self.standup = LowCrouchStandupObserver(schedule) if schedule.standup_active is not None else None
        self.step_down = StepDownObserver(schedule, dt, mass, max_leg_reach=max_leg_reach)
        if "bump" in schedule.tasks and schedule.terrain.bump_course:
            from .bump_observer import MasteryObserver
            self.bump = MasteryObserver(schedule, dt)
        else:
            self.bump = BumpObserver(schedule, dt) if "bump" in schedule.tasks else None
        self.balls = BallsObserver(schedule) if "balls" in schedule.tasks else None
        z = schedule.height
        for name in ("air_land_time", "slope_land_time", "jump_land_time", "slope_jump_tilt", "slope_jump_offset",
                     "slope_spin_radius", "slope_spin_tilt", "episode_max_tilt", "speed", "com_vz",
                     "roll", "pitch", "body_vz", "slope_event"):
            setattr(self,name,torch.zeros_like(z))
        self.spin_anchor = torch.zeros(len(z),2,device=z.device)
        for name in ("air_landed", "slope_landed", "jump_landed", "spin_started", "spin_finished", "spin_success",
                     "slope_jump_window", "slope_interval_window", "slope_requested", "flight_landing_window"):
            setattr(self,name,torch.zeros_like(z,dtype=torch.bool))
        outcomes = tuple(task for task in ("slope", "slope_jump", "step_down", "bump")
                         if ("slope" if task == "slope_jump" else task) in schedule.tasks)
        if self.balls is not None:
            outcomes += ("balls",)
        self.totals = {task: {key: torch.zeros((),device=z.device,dtype=torch.float64)
            for key in ("completed", "success", "terminated", "tilt_sum", "radius_sum")}
            for task in outcomes}

    def reset(self, ids):
        for observer in (self.hold,self.standup,self.step_down,self.bump):
            if observer is not None:
                observer.reset(ids)
        if self.balls is not None:
            self.balls.reset(ids)
        for value in vars(self).values():
            if isinstance(value,torch.Tensor):
                value[ids] = 0

    def begin_interval(self, age, xy, command, jump_observer, policy_dt):
        from .terrain_curriculum import JUMP
        for observer in (self.step_down,self.bump):
            if observer is not None:
                observer.begin_interval()
        if self.balls is not None:
            self.balls.begin_interval()
        self.slope_event.zero_()
        self.slope_interval_window.zero_()
        slope_jump = self.s.mask("slope") & (self.s.terrain.mode == JUMP)
        request = slope_jump & (age >= self.s.delay)
        hold_s = self.s.spec.get("slope", {}).get("jump", {}).get("hold_after_landing_s", 0.)
        blocked = request & (~self.slope_landed | (age < self.slope_land_time+hold_s))
        jump_return = request & ~blocked & (self.s.terrain.speed.abs() < 1e-6)
        self.hold.update(xy,command,policy_dt,blocked=blocked,request=request,jump_return=jump_return,
                         immediate=self.s.standup_immediate)
        self.slope_requested = request

    def observe(self, age, root_xy, wheel_xy, bottom, support, force_z, height, velocity_z,
                gravity, speed, cmd, nonwheel, com_vz, slip, jump_observer, *, leg_reach=None, leg_power=None,
                wheel_body_x=None, pitch_rate=None, force_along=None):
        from .terrain_curriculum import SPIN,JUMP
        s,t = self.s,self.s.terrain
        self.roll,self.pitch = roll_pitch_deg(gravity)
        self.speed,self.com_vz,self.body_vz = speed,com_vz,velocity_z.clone()
        tilt = torch.maximum(self.roll.abs(),self.pitch.abs())
        self.episode_max_tilt = torch.maximum(self.episode_max_tilt,tilt)
        contact = ((force_z > s.spec["jump"]["force_threshold_n"]) & ((bottom-support) < s.spec["jump"]["landing_clearance_m"])).all(-1)
        first_jump_land = jump_observer.flown & ~self.jump_landed & contact
        self.jump_land_time = torch.where(first_jump_land,age,self.jump_land_time)
        self.jump_landed |= first_jump_land
        self.flight_landing_window = jump_observer.flown & (~self.jump_landed | (age <= self.jump_land_time+.5))
        first_air_land = s.mask("airborne") & ~self.air_landed & contact
        self.air_land_time = torch.where(first_air_land,age,self.air_land_time)
        self.air_landed |= first_air_land
        if self.standup is not None:
            self.standup.observe(age, root_xy, height - s.height, self.pitch)
        if "slope" not in s.tasks:
            if self.bump is not None:
                self.bump.observe(age, wheel_xy, self.roll, self.pitch, speed, cmd, height-s.height,
                                  nonwheel, leg_reach=leg_reach, force_z=force_z, leg_power=leg_power,
                                  wheel_bottom=bottom, wheel_body_x=wheel_body_x, pitch_rate=pitch_rate,
                                  force_along=force_along)
            self.step_down.observe(age,wheel_xy,bottom,support,force_z,height,velocity_z,
                self.roll,self.pitch,speed,cmd,nonwheel,leg_reach=leg_reach)
            return
        jump_lane = s.mask("slope") & (t.mode == JUMP)
        first_land = jump_lane & jump_observer.flown & ~self.slope_landed & contact
        self.slope_land_time = torch.where(first_land,age,self.slope_land_time)
        self.slope_landed |= first_land
        self.slope_jump_offset = torch.where(first_land,(root_xy-self.hold.jump_anchor).norm(dim=-1),self.slope_jump_offset)
        ref = s.reference(age)
        window = jump_lane & (ref["push"] | ref["after_push"]) & (age >= s.delay) & (~self.slope_landed
            | (age < self.slope_land_time+s.spec["slope"]["jump"]["level_window_after_landing_s"]))
        self.slope_jump_window = window
        self.slope_interval_window |= window
        self.slope_jump_tilt = torch.maximum(self.slope_jump_tilt,tilt*window)
        spin_cfg = s.spec["slope"]["spin"]
        spin = s.mask("slope") & t.active & (t.mode == SPIN)
        in_segment = spin & (age >= spin_cfg["pre_hold_s"]) & (age < spin_cfg["pre_hold_s"]+spin_cfg["spin_s"])
        start = in_segment & ~self.spin_started
        self.spin_anchor.copy_(torch.where(start[:, None], root_xy, self.spin_anchor))
        self.spin_started |= in_segment
        radius = (root_xy-self.spin_anchor).norm(dim=-1)
        self.slope_spin_radius = torch.maximum(self.slope_spin_radius,radius*in_segment)
        self.slope_spin_tilt = torch.maximum(self.slope_spin_tilt,tilt*in_segment)
        end = spin & self.spin_started & ~self.spin_finished & (age >= spin_cfg["pre_hold_s"]+spin_cfg["spin_s"])
        c = s.spec["slope"]["spin_success"]
        passed = end & (self.slope_spin_radius <= c["max_radius_m"]) & (self.slope_spin_tilt <= c["max_tilt_deg"])
        self.slope_event += passed*c["bonus"]
        self.spin_success |= passed
        self.spin_finished |= end
        self.step_down.observe(age,wheel_xy,bottom,support,force_z,height,velocity_z,self.roll,self.pitch,speed,cmd,nonwheel,
                               leg_reach=leg_reach)
        if self.bump is not None:
            self.bump.observe(age,wheel_xy,self.roll,self.pitch,speed,cmd,
                              height-s.height,nonwheel)
        if self.balls is not None:
            hold_radius = torch.where(self.hold.valid,(root_xy-self.hold.anchor).norm(dim=-1),0.)
            self.balls.observe(root_xy,self.roll,self.pitch,slip,hold_radius=hold_radius)

    def finish(self, timeout, terminated, jump_observer):
        from .terrain_curriculum import JUMP
        if self.standup is not None:
            self.standup.finish(timeout, terminated)
        if self.balls is not None:
            self.balls.finish(timeout,terminated)
        self.step_down.success_event &= ~terminated
        self.step_down.success &= ~terminated
        self.spin_success &= ~terminated
        self.slope_event *= ~terminated
        done = timeout | terminated
        slope_jump = self.s.mask("slope") & (self.s.terrain.mode == JUMP)
        jump_observer.succeeded[slope_jump & terminated] = False
        jump_observer.success_event[slope_jump & terminated] = False
        for task,row in self.totals.items():
            if task == "slope_jump":
                mask,passed,tilt,radius = slope_jump,jump_observer.succeeded,self.slope_jump_tilt,self.slope_jump_offset
            elif task == "slope":
                mask = self.s.mask(task) & self.s.terrain.active & ~slope_jump
                passed,tilt,radius = self.spin_success,self.episode_max_tilt,self.slope_spin_radius
            elif task == "step_down":
                mask,passed,tilt,radius = self.s.mask(task) & self.s.terrain.active,self.step_down.success,self.step_down.max_tilt_w,self.hold.radius_max
            elif task == "balls":
                mask,passed,tilt,radius = self.s.mask(task) & self.s.terrain.active,self.balls.success_event,self.balls.max_tilt,self.balls.max_radius
            else:
                mask = self.s.mask(task) & self.s.terrain.active
                passed = self.bump.strip_succeeded.any(-1) & (~self.bump.settled | self.bump.strip_succeeded).all(-1)
                if self.bump.unilateral:
                    course = self.s.terrain.bump_course
                    if course:
                        course.finish(self.bump, done, terminated)
                        passed = (self.bump.strip_succeeded | ~course.required).all(-1)
                    else:
                        passed = self.bump.strip_succeeded.all(-1)
                tilt,radius = self.bump.max_tilt.amax(-1),self.hold.radius_max
            selected = mask & done
            row["completed"] += selected.sum()
            row["success"] += (selected & passed & ~terminated).sum()
            row["terminated"] += (selected & terminated).sum()
            row["tilt_sum"] += (tilt*selected).sum()
            row["radius_sum"] += (radius*selected).sum()

    def reward_terms(self, age, policy_dt):
        c,s,t = self.s.spec["level"],self.s,self.s.terrain
        valid = (age >= c["reset_grace_s"]) & ~(s.mask("airborne") & self.air_landed
            & (age < self.air_land_time+c["airborne_grace_after_landing_s"]))
        r,p = self.roll,self.pitch
        slope = s.mask("slope") & t.active & ~self.slope_interval_window
        terms = level_costs(r, p, c, valid)
        terms.update(slope_level=slope*(deadband_square(r,1.5,2.,25.)+.5*deadband_square(p,1.5,2.,25.)),
            slope_jump_level=self.slope_interval_window*(deadband_square(r,3.,3.,25.)+deadband_square(p,3.,3.,25.)),
            slope_events=self.slope_event/policy_dt)
        terms.update(self.hold.reward_terms())
        terms.update(self.step_down.reward_terms(r,p,self.speed,s.commands[:,0],self.com_vz,policy_dt))
        if self.bump is not None:
            terms.update(self.bump.reward_terms(r,p,self.speed,s.commands[:,0],self.body_vz,policy_dt))
        if self.balls is not None:
            terms.update(self.balls.reward_terms(r,p,policy_dt))
        return terms

    def metrics(self):
        result = {}
        if self.bump is not None and self.s.terrain.bump_course:
            self.s.terrain.bump_course.logs(result)
        if self.standup is not None:
            result.update(self.standup.metrics())
        for task,row in self.totals.items():
            prefix = "Mixed/"+task+"/"
            result[prefix+"completed_episodes_total"] = row["completed"]
            result[prefix+"success_fraction"] = row["success"]/row["completed"].clamp_min(1.)
            result[prefix+"terminated_episodes_total"] = row["terminated"]
            if task == "slope_jump":
                result[prefix+"landing_tilt_max_deg_mean"] = row["tilt_sum"]/row["completed"].clamp_min(1.)
                result[prefix+"landing_offset_m_mean"] = row["radius_sum"]/row["completed"].clamp_min(1.)
        return result
