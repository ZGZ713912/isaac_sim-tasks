"""Step-down contact transfer, landing shock, and active-suspension observer."""
from __future__ import annotations

import math
import torch

from .terrain_geometry import STEP_DOWN_SUPPORT_TERMS, deadband_square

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


