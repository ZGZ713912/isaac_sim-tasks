"""Unilateral and reflex bump-crossing observer."""
from __future__ import annotations

import math
import torch

from .terrain_geometry import deadband_square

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


